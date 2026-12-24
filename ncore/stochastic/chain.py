"""The board of the refined field as a chain of pairs at their exact places (design.md §65.45).

감자 (12-24 17:12, 17:15): how topologies combine is a topological operation, and in that algebraic form the best combination is found and learned.

A cell of the coarse grid is as wide as the way that a pair makes in six hours. Read cell by cell, a pair that crosses an edge has died in one cell
and another one has been born in the next, and the wind smears the board a little more at every step. So the board is kept as what it is, a 0-chain
Σ [v_a]: every pair with the place it has within its cell. One step of six hours is then

    φ_#         every pair goes with the wind of its level, from where it is (``Chain.carried``); no class changes;
    the cells   what of them is to be expected in every cell, for the networks that infer the next board (``Chain.onto``);
    ∂m + b − d  the next board is combined with the carried pairs in the best way (``manifold.combination``): which pair goes on as which, which
                are born, which have died. A pair that goes on keeps its place, one that is born gets one (``Chain.combined``).

What a combination costs is learned from the analyses' own chains (``Costs``, ``scripts/topo/pair_chains.py``) so that nature's combinations are the
best ones."""
from __future__ import annotations

import math

import numpy as np
import torch

from ncore.manifold.combination import best

EARTH = 6.371e6
LEAST = math.log(1.3)  # ln(1 + depth) from which on a pair is followed: three tenths of the departure's rms at the latitude
HOUR = 3600.0


def _below(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


class Costs:
    """What the combinations of the pairs cost, minus the logarithm of how likely they are, by the kind of a pair (``kinds``: a cyclone is a high of the
    vorticity in the north and a low in the south), the belt of its latitude (``BELTS``) and the class of its depth (``DEPTHS``):

        goes [G, Q]      how likely a pair is still there after the step
        grows [G, Q, Q]  its depth then, given that before
        birth [G, Q]     how many are born in 10⁶ km² in one step
        wide [G, 2], near [G]   what the wind leaves unsaid of its way: two normal laws (km), and the share of the first"""

    BELTS = (15.0, 30.0, 60.0)
    DEPTHS = np.log1p(np.array([0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.6, 2.0, 2.6, 3.5, 5.0]))  # the least of every class, as ln(1 + depth)

    def __init__(self, goes, grows, birth, wide, near):
        self.goes, self.grows, self.birth, self.wide, self.near = (np.asarray(v, float) for v in (goes, grows, birth, wide, near))

    @classmethod
    def first(cls, K: int = 12):
        """What to begin the learning with."""
        G, Q = K * (len(cls.BELTS) + 1), len(cls.DEPTHS)
        c = np.arange(Q)
        g = np.exp(-0.5 * ((c[:, None] - c) / 1.5) ** 2)
        return cls(np.full((G, Q), 0.6), np.tile(g / g.sum(1, keepdims=True), (G, 1, 1)), np.full((G, Q), 0.05), np.tile((90.0, 220.0), (G, 1)), np.full(G, 0.8))

    @classmethod
    def group(cls, k, lat, K: int = 12):
        """[n]: the group of pairs of the kinds ``k`` (highs and lows of the rows in turn) at the latitudes ``lat``."""
        k = np.where((k < K // 2) & (lat < 0), k ^ 1, k)
        return k * (len(cls.BELTS) + 1) + np.digitize(np.abs(lat), cls.BELTS)

    @classmethod
    def depth(cls, z):
        return (np.digitize(z, cls.DEPTHS) - 1).clip(0)

    def gain(self, g, d, e, born, way):
        """What it is worth that a pair of the group g and the depth class d is the new one of the class e rather than that it has died and the new one, of the
        group ``born``, was born. ``way`` [n, 2]: how likely the two laws of the way take it there, per 10⁶ km²."""
        there = self.near[g] * way[:, 0] + (1 - self.near[g]) * way[:, 1]
        return np.log(self.goes[g, d] / (1 - self.goes[g, d])) + np.log(self.grows[g, d, e] / self.birth[born, e]) + np.log(np.maximum(there, 1e-300))

    def state(self):
        return {k: getattr(self, k) for k in ("goes", "grows", "birth", "wide", "near")}


class Chain:
    """Pairs at their places on a regular latitude–longitude grid of cells whose centres are ``lat`` (from the south) and ``lon`` (from 0° E).

    A board with its places is one tensor [B, 3 K, H, W]: ln(1 + depth) of the deepest pair of every kind in every cell, then where it lies in it, to the
    north and to the east of the centre in cells (−½ … ½), kind by kind. ``share``: of the wind of its level that a pair goes with; ``spread``: km, how far
    from where the wind has taken it a pair is looked for (one normal law for all, for the networks). ``costs``: ``Costs.state``."""

    def __init__(self, lat, lon, share, spread: float = 90.0, costs: dict | None = None, hours: float = 6.0):
        self.H, self.W, self.spread = len(lat), len(lon), float(spread)
        self.lat0, self.dlat, self.dlon = float(lat[0]), float(lat[1] - lat[0]), float(lon[1] - lon[0])
        if self.dlat <= 0 or abs(self.dlon * self.W - 360) > 1e-6 or abs(float(lon[0])) > 1e-6:
            raise ValueError("cells from the south to the north and around the whole circle from 0° E are wanted")
        self.high = self.dlat * math.pi / 180 * EARTH / 1e3  # km, a cell's height
        self.by = torch.as_tensor(np.asarray(share, np.float32)) * hours * HOUR / EARTH * 180 / math.pi  # degrees of a great circle per m/s
        self.costs = None if costs is None else Costs(**costs)
        j = torch.arange(self.H)
        top = torch.sin(torch.deg2rad((self.lat0 + self.dlat * (j + 0.5)).clamp(-90, 90)))
        low = torch.sin(torch.deg2rad((self.lat0 + self.dlat * (j - 0.5)).clamp(-90, 90)))
        self.area = ((top - low) * math.radians(self.dlon) * (EARTH / 1e6) ** 2).numpy()  # 10⁶ km², of a cell

    def _lat(self, y):
        return (self.lat0 + self.dlat * y).clamp(-90, 90)

    def _cos(self, y):
        return torch.cos(torch.deg2rad(self._lat(y))).clamp_min(0.05)

    def _wind(self, wind, b, level, y, x):
        """The wind (m/s, to the east and to the north) at the places y, x (in cells) of the boards b."""
        H, W = self.H, self.W
        y = y.clamp(0, H - 1.001)
        j, i = y.floor().long(), x.floor().long()
        p, q = y - j, x - i
        flat, at = wind.reshape(-1), (b * 6 + 2 * level) * H * W
        out = []
        for c in (0, H * W):
            v = 0
            for dj, a in ((0, 1 - p), (1, p)):
                for di, s in ((0, 1 - q), (1, q)):
                    v = v + flat[at + c + (j + dj) * W + (i + di) % W] * a * s
            out.append(v)
        return out

    def carried(self, board, wind):
        """The pairs (b, k, z, y, x) of the ``board`` [B, 3 K, H, W] after the step in the ``wind`` [B, 6, H, W] (u, v of the three levels in turn): the board and
        the kind each belongs to, its ln(1 + depth), and its place in cells from the centre of the first one; by the midpoint rule."""
        K = board.shape[1] // 3
        b, k, j, i = torch.nonzero(board[:, :K] > LEAST, as_tuple=True)
        z, y, x = board[b, k, j, i], j + board[b, K + 2 * k, j, i], i + board[b, K + 2 * k + 1, j, i]
        level = k // 2 % 3
        s, half = self.by[level], 0.5
        u, v = self._wind(wind, b, level, y, x)
        cos = self._cos(y)
        u, v = self._wind(wind, b, level, y + half * v * s / self.dlat, x + half * u * s / (self.dlon * cos))
        y = (y + v * s / self.dlat).clamp(-0.5, self.H - 0.5 - 1e-4)
        return b, k, z, y, (x + u * s / (self.dlon * cos)) % self.W

    def _cells(self, y, x):
        """For pairs at the places y, x in groups with the same number of cells around them: (which, rows [n, c], columns [n, c]), the cells to look at."""
        wide = self._cos(y) < 0.35
        j, i = y.round().long(), x.round().long()
        for which, r in ((torch.nonzero(~wide)[:, 0], 1), (torch.nonzero(wide)[:, 0], 5)):
            if len(which):
                dj, di = (v.flatten() for v in torch.meshgrid(torch.arange(-1, 2), torch.arange(-r, r + 1), indexing="ij"))
                yield which, j[which, None] + dj, i[which, None] + di

    def _likely(self, y, x, rows, cols, km):
        """[n, c]: how likely a pair that is looked for ``km`` [n, 1] around y, x lies in the cells; nothing lies beyond the poles."""
        sy, sx = km / self.high, km / (self.high * self.dlon / self.dlat * self._cos(y)[:, None])
        p = _below((rows + 0.5 - y[:, None]) / sy) - _below((rows - 0.5 - y[:, None]) / sy)
        q = _below((cols + 0.5 - x[:, None]) / sx) - _below((cols - 0.5 - x[:, None]) / sx)
        w = p * q * ((rows >= 0) & (rows < self.H))
        return w

    def onto(self, pairs, B: int, K: int):
        """[B, K, H, W]: what the cells are to expect of the ``pairs`` (``carried``): the sum of their ln(1 + depth), each times how likely it lies there."""
        b, k, z, y, x = pairs
        out = torch.zeros(B * K * self.H * self.W, dtype=z.dtype)
        for n, rows, cols in self._cells(y, x):
            w = self._likely(y[n], x[n], rows, cols, torch.full((len(n), 1), self.spread))
            w = w / w.sum(1, keepdim=True).clamp_min(1e-6) * z[n, None]
            out.index_add_(0, (((b[n] * K + k[n]) * self.H)[:, None] + rows.clamp(0, self.H - 1)).mul(self.W).add(cols % self.W).flatten(), w.flatten())
        return out.view(B, K, self.H, self.W)

    def edges(self, pairs, z, place=None):
        """The moves that are possible from the carried ``pairs`` to those of the boards z [B, K, H, W]: (a, c, way [n, 2], y, x): the pair, the cell (counted
        through all boards and kinds), how likely the two laws of ``costs`` take the pair there (per 10⁶ km²), where it is seen from the cell's centre.
        With the new pairs' ``place`` [B, 2 K, H, W] the laws are asked at the place, else in the mean of the cell."""
        (b, k, _, y, x), (B, K, H, W) = pairs, z.shape
        flat, group = z.reshape(-1), torch.as_tensor(self.costs.group(k.numpy(), self._lat(y).numpy(), K))
        wide, got = torch.as_tensor(self.costs.wide).float()[group], []
        at = None if place is None else place.view(B, K, 2, H, W).transpose(1, 2).reshape(B * 2, -1).view(B, 2, -1)
        for n, rows, cols in self._cells(y, x):
            c = ((b[n] * K + k[n])[:, None] * H + rows.clamp(0, H - 1)) * W + cols % W
            m, s = torch.nonzero((flat[c] > LEAST) & (rows >= 0) & (rows < H), as_tuple=True)
            a, c, dy, dx = n[m], c[m, s], y[n[m]] - rows[m, s], x[n[m]] - cols[m, s]
            if at is None:
                area = torch.as_tensor(self.area).float()[c // W % H]
                way = torch.stack([self._likely(y[a], x[a], rows[m, s][:, None], cols[m, s][:, None], wide[a, l: l + 1])[:, 0] / area for l in range(2)], 1)
            else:
                e = c % (K * H * W)
                north, east = (dy - at[b[a], 0, e]) * self.high, (dx - at[b[a], 1, e]) * self.high * self.dlon / self.dlat * self._cos(y[a])
                r2 = north**2 + east**2
                way = torch.stack([torch.exp(-0.5 * r2 / wide[a, l] ** 2) / (2 * math.pi * (wide[a, l] / 1e3) ** 2) for l in range(2)], 1)
            got.append((a, c, way, dy, dx))
        return tuple(torch.cat(v) for v in zip(*got)) if got else (torch.zeros(0, dtype=torch.long),) * 2 + (torch.zeros(0, 2),) + (torch.zeros(0),) * 2

    def match(self, pairs, z, place=None):
        """(edges, gain, mate): the best combination of the carried ``pairs`` with those of z; ``mate`` [n]: the cell in which each goes on, −1: it has died."""
        b, k, depth, y, x = pairs
        a, c, way, dy, dx = e = self.edges(pairs, z, place)
        K, H, W = z.shape[1:]
        lat = self._lat(torch.arange(H).float()).numpy()
        i, j, q = a.numpy(), c.numpy(), self.costs
        here, there = q.group(k.numpy(), self._lat(y).numpy(), K)[i], q.group(j // (H * W) % K, lat[j // W % H], K)
        gain = q.gain(here, q.depth(depth.numpy())[i], q.depth(z.reshape(-1).numpy()[j]), there, way.numpy().astype(float))
        cells, j = np.unique(j, return_inverse=True)
        mate = best(i, j, gain, len(b), len(cells)) if len(i) else np.full(len(b), -1)
        return e, gain, np.where(mate >= 0, cells[mate] if len(cells) else -1, -1)

    def combined(self, pairs, z, generator=None):
        """The new boards z [B, K, H, W] with the places of their pairs, [B, 3 K, H, W]. A pair that goes on lies where the wind has taken it, but for what the
        wind leaves unsaid, in the cell where the board has it; one that is born lies anywhere in its cell. ``pairs`` None: all are new."""
        B, K, H, W = z.shape
        u = torch.rand(B * K * H * W, 3, generator=generator, device="cpu")
        place = u[:, :2] - 0.5
        if pairs is not None and len(pairs[0]):
            (a, c, way, dy, dx), _, mate = self.match(pairs, z)
            on = torch.nonzero(torch.as_tensor(mate)[a] == c)[:, 0]
            a, c, way, y, x = a[on], c[on], way[on], dy[on], dx[on]
            g = self.costs.group(pairs[1][a].numpy(), self._lat(pairs[3][a]).numpy(), K)
            near = torch.as_tensor(self.costs.near[g]).float() * way[:, 0]
            first = u[c, 2] * (near + (1 - torch.as_tensor(self.costs.near[g]).float()) * way[:, 1]) < near
            km = torch.where(first, *torch.as_tensor(self.costs.wide[g]).float().T)
            for n, (at, s) in enumerate(((y, km / self.high), (x, km / (self.high * self.dlon / self.dlat * self._cos(pairs[3][a]))))):  # a normal law within the cell
                lo, hi = _below((-0.5 - at) / s), _below((0.5 - at) / s)
                v = at + s * math.sqrt(2) * torch.erfinv((2 * (lo + (hi - lo) * u[c, n]) - 1).clamp(-1 + 1e-6, 1 - 1e-6))
                place[c, n] = v.clamp(-0.5, 0.5)
        place = place.view(B, K, H, W, 2).permute(0, 1, 4, 2, 3).reshape(B, 2 * K, H, W)
        return torch.cat([z, place * (z > LEAST).repeat_interleave(2, 1)], 1)
