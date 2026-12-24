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
best ones.

Pairs of different kinds belong together, too: the warm air at 250 hPa lies within 130 km of the cold air at 500 hPa, over a trough. A cell is wider than
that, so where in their cells they lie is settled between them (``Bonds``): the places are drawn from the law of all pairs together."""
from __future__ import annotations

import math

import numpy as np
import torch

from ncore.manifold.combination import best

EARTH = 6.371e6
LEAST = math.log(1.3)  # ln(1 + depth) from which on a pair is followed: three tenths of the departure's rms at the latitude
HOUR = 3600.0


def cells(lat, lon, clat, clon):
    """For every point of the fine grid: its coarse cell, its offset from the cell's centre (in half widths) to the
    east and north, its area."""
    j = np.clip(np.round((lat - clat[0]) / (clat[1] - clat[0])).astype(int), 0, len(clat) - 1)
    i = np.round((lon - clon[0]) / (clon[1] - clon[0])).astype(int) % len(clon)
    dy = (lat - clat[j]) / (clat[1] - clat[0]) * 2
    dx = ((lon - clon[i] + 180) % 360 - 180) / (clon[1] - clon[0]) * 2
    area = np.cos(np.deg2rad(lat)).clip(0.005)
    J, I = np.meshgrid(j, i, indexing="ij")
    return (J * len(clon) + I).ravel(), np.broadcast_to(dx, J.shape).ravel(), np.broadcast_to(dy[:, None], J.shape).ravel(), np.broadcast_to(area[:, None], J.shape).ravel()


def _below(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


class Costs:
    """What the combinations of the pairs cost, minus the logarithm of how likely they are, by the kind of a pair (``kinds``: a cyclone is a high of the
    vorticity in the north and a low in the south), the belt of its latitude (``BELTS``) and the class of its depth (``DEPTHS``):

        goes [G, Q]      how likely a pair is still there after the step
        grows [G, Q, Q]  its depth then, given that before
        birth [G, Q]     how many are born in 10⁶ km² in one step
        wide [G, 2], near [G]   what the wind leaves unsaid of its way: two normal laws (km), and the share of the first
        sure [G, 2]      a, b: ln q / (1 − q) = a · gain + b, how likely it is that a pair of a new board which the best combination takes for one of
                         the old ones is that one, where only the cells of the new pairs are known (else it was born, and lies anywhere in its cell)"""

    BELTS = (15.0, 30.0, 60.0)
    DEPTHS = np.log1p(np.array([0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.6, 2.0, 2.6, 3.5, 5.0]))  # the least of every class, as ln(1 + depth)

    def __init__(self, goes, grows, birth, wide, near, sure=None):
        self.goes, self.grows, self.birth, self.wide, self.near = (np.asarray(v, float) for v in (goes, grows, birth, wide, near))
        self.sure = np.tile((1.0, 0.0), (len(self.near), 1)) if sure is None else np.asarray(sure, float)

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
        return {k: getattr(self, k) for k in ("goes", "grows", "birth", "wide", "near", "sure")}


class Bonds:
    """How pairs that are near each other hold or shun each other at their exact places: what a combination of the pairs gains by every couple, φ, a table over
    where the one lies as seen from the other (rows of the refined field toward the pole of the hemisphere, up to ``ROWS``; km to the east, hats ``STEP`` apart
    up to ``REACH``), for every two kinds, nearer to the equator than ``TROPICS`` or not, and by how many of the two are deeper than ``DEEP``: ``SHAPE``, the
    first of the two kinds not after the second. It is learned from the analyses: at every offset the law of all pairs together is to give as many couples as
    they have (``pair_chains.py bonds``)."""

    ROWS, STEP, REACH, TROPICS, DEEP = 5, 100.0, 800.0, 20.0, math.log(1.8)
    HALF = int(REACH / STEP)
    SHAPE = lambda K: (2, 3, K, K, 2 * Bonds.ROWS + 1, 2 * Bonds.HALF + 1)  # noqa: E731

    def __init__(self, table):
        t = torch.nn.functional.pad(torch.as_tensor(table, dtype=torch.float32)[..., 1:-1, 1:-1], (1, 1, 1, 1))  # nothing at the edge of the reach
        t = torch.where(torch.eye(t.shape[2], dtype=torch.bool)[:, :, None, None], 0.5 * (t + t.flip(-1, -2)), t)  # what a pair gains by one of its kind that one gains by it
        self.table, self.used = t.reshape(-1), t.flatten(4).abs().amax(-1).reshape(-1) > 0  # by how many laws there is anything to gain

    @classmethod
    def gain(cls, table, law, rows, east):
        """[E, P, Q]: φ of the couples whose laws are the ``law``-th [E] of the flat ``table`` at the offsets of ``rows`` [E, P] and ``east`` [E, Q] km."""
        u = (east / cls.STEP + cls.HALF).clamp(0, 2 * cls.HALF - 1e-3)
        i = u.long()
        at = ((law[:, None] * (2 * cls.ROWS + 1) + rows.clamp(-cls.ROWS, cls.ROWS) + cls.ROWS) * (2 * cls.HALF + 1))[:, :, None] + i[:, None]
        p = (u - i)[:, None]
        return (1 - p) * table[at] + p * table[at + 1]


class Chain:
    """Pairs at their places on a regular latitude–longitude grid of cells whose centres are ``lat`` (from the south) and ``lon`` (from 0° E).

    A board with its places is one tensor [B, 3 K, H, W]: ln(1 + depth) of the deepest pair of every kind in every cell, then where it lies in it, to the
    north and to the east of the centre in cells (−½ … ½), kind by kind. ``share``: of the wind of its level that a pair goes with; ``spread``: km, how far
    from where the wind has taken it a pair is looked for (one normal law for all, for the networks). ``costs``: ``Costs.state``; ``bonds``: the table of
    ``Bonds``, by which the places in a new board are settled in ``sweeps`` rounds; ``fine``: the latitudes and longitudes of the refined field, on whose
    points the pairs lie.

    The analyses say where a pair lies; of one that is drawn nobody knows more than its cell. ``open``: such a pair is given no place. It is a chain with real
    coefficients, Σ_v p_v [v] over the points of its cell, ε = Σ_v p_v = 1, of which the board keeps the mean and the variances ([B, 5 K, H, W]: to the north
    and to the east, in cells²). φ_# is linear, so it takes such a chain along like any other, and what the cells are to expect of it is as wide as what is
    known of it is vague."""

    def __init__(self, lat, lon, share, spread: float = 90.0, costs: dict | None = None, hours: float = 6.0, bonds=None, sweeps: int = 2, fine=None, open: bool = False):
        self.H, self.W, self.spread, self.open = len(lat), len(lon), float(spread), bool(open)
        self.lat0, self.dlat, self.dlon = float(lat[0]), float(lat[1] - lat[0]), float(lon[1] - lon[0])
        if self.dlat <= 0 or abs(self.dlon * self.W - 360) > 1e-6 or abs(float(lon[0])) > 1e-6:
            raise ValueError("cells from the south to the north and around the whole circle from 0° E are wanted")
        self.high = self.dlat * math.pi / 180 * EARTH / 1e3  # km, a cell's height
        self.by = torch.as_tensor(np.asarray(share, np.float32)) * hours * HOUR / EARTH * 180 / math.pi  # degrees of a great circle per m/s
        self.costs = None if costs is None else Costs(**costs)
        self.bonds, self.sweeps = None if bonds is None else Bonds(bonds), int(sweeps)
        j = torch.arange(self.H)
        top = torch.sin(torch.deg2rad((self.lat0 + self.dlat * (j + 0.5)).clamp(-90, 90)))
        low = torch.sin(torch.deg2rad((self.lat0 + self.dlat * (j - 0.5)).clamp(-90, 90)))
        self.area = ((top - low) * math.radians(self.dlon) * (EARTH / 1e6) ** 2).numpy()  # 10⁶ km², of a cell
        points = (np.linspace(-90, 90, 121), 1.5 * np.arange(240)) if fine is None else tuple(np.asarray(v, float) for v in fine)
        self.lines, own = [len(v) for v in points], cells(*points, np.asarray(lat, float), np.asarray(lon, float))
        self.first, self.at = [], []  # of the rows, then of the columns of the refined field: the first one in every cell, and where they lie in it, inf: no such
        for n, own_n, off in ((self.H, own[0].reshape(self.lines)[:, 0] // self.W, own[2].reshape(self.lines)[:, 0]), (self.W, own[0].reshape(self.lines)[0] % self.W, own[1].reshape(self.lines)[0])):
            in_, at = [np.where(own_n == c)[0] for c in range(n)], torch.full((n, max(np.bincount(own_n))), math.inf)
            for c, v in enumerate(in_):
                v = v[np.argsort(off[v])]
                at[c, : len(v)] = torch.as_tensor(0.5 * off[v]).float()
                in_[c] = v[0] - (len(own_n) if v[0] > v[-1] else 0)  # the first longitudes' cell begins before 0° E
            self.first.append(torch.as_tensor(np.array(in_)))
            self.at.append(at)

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

    def _wide(self, y):
        """km, how wide a cell is at the places y."""
        return self.high * self.dlon / self.dlat * self._cos(y)

    def carried(self, board, wind, K: int | None = None):
        """The pairs (b, k, z, y, x, v) of the ``board`` after the step in the ``wind`` [B, 6, H, W] (u, v of the three levels in turn): the board and the kind
        each belongs to, its ln(1 + depth), its place in cells from the centre of the first one, by the midpoint rule, and the variances [n, 2] of what is
        known of it. ``K``: the number of kinds (None: the board has nothing but its pairs' places)."""
        K = K or board.shape[1] // 3
        b, k, j, i = torch.nonzero(board[:, :K] > LEAST, as_tuple=True)
        z, y, x = board[b, k, j, i], j + board[b, K + 2 * k, j, i], i + board[b, K + 2 * k + 1, j, i]
        level = k // 2 % 3
        s, half = self.by[level], 0.5
        u, v = self._wind(wind, b, level, y, x)
        cos = self._cos(y)
        u, v = self._wind(wind, b, level, y + half * v * s / self.dlat, x + half * u * s / (self.dlon * cos))
        y = (y + v * s / self.dlat).clamp(-0.5, self.H - 0.5 - 1e-4)
        vague = torch.zeros(len(b), 2) if board.shape[1] == 3 * K else torch.stack([board[b, 3 * K + 2 * k + d, j, i] for d in (0, 1)], 1)
        return b, k, z, y, (x + u * s / (self.dlon * cos)) % self.W, vague

    def _cells(self, y, x):
        """For pairs at the places y, x in groups with the same number of cells around them: (which, rows [n, c], columns [n, c]), the cells to look at."""
        wide = self._cos(y) < 0.35
        j, i = y.round().long(), x.round().long()
        for which, r in ((torch.nonzero(~wide)[:, 0], 1), (torch.nonzero(wide)[:, 0], 5)):
            if len(which):
                dj, di = (v.flatten() for v in torch.meshgrid(torch.arange(-1, 2), torch.arange(-r, r + 1), indexing="ij"))
                yield which, j[which, None] + dj, i[which, None] + di

    def _likely(self, y, x, vague, rows, cols, km):
        """[n, c]: how likely a pair that is looked for ``km`` [n, 1] around y, x, more where its place is ``vague`` [n, 2], lies in the cells; nothing lies
        beyond the poles."""
        sy, sx = (((km / wide) ** 2 + vague[:, d, None]).sqrt() for d, wide in enumerate((self.high, self._wide(y)[:, None])))
        p = _below((rows + 0.5 - y[:, None]) / sy) - _below((rows - 0.5 - y[:, None]) / sy)
        q = _below((cols + 0.5 - x[:, None]) / sx) - _below((cols - 0.5 - x[:, None]) / sx)
        w = p * q * ((rows >= 0) & (rows < self.H))
        return w

    def onto(self, pairs, B: int, K: int):
        """[B, K, H, W]: what the cells are to expect of the ``pairs`` (``carried``): the sum of their ln(1 + depth), each times how likely it lies there."""
        b, k, z, y, x, vague = pairs
        out = torch.zeros(B * K * self.H * self.W, dtype=z.dtype)
        for n, rows, cols in self._cells(y, x):
            w = self._likely(y[n], x[n], vague[n], rows, cols, torch.full((len(n), 1), self.spread))
            w = w / w.sum(1, keepdim=True).clamp_min(1e-6) * z[n, None]
            out.index_add_(0, (((b[n] * K + k[n]) * self.H)[:, None] + rows.clamp(0, self.H - 1)).mul(self.W).add(cols % self.W).flatten(), w.flatten())
        return out.view(B, K, self.H, self.W)

    def edges(self, pairs, z, place=None):
        """The moves that are possible from the carried ``pairs`` to those of the boards z [B, K, H, W]: (a, c, way [n, 2], y, x): the pair, the cell (counted
        through all boards and kinds), how likely the two laws of ``costs`` take the pair there (per 10⁶ km²), where it is seen from the cell's centre.
        With the new pairs' ``place`` [B, 2 K, H, W] the laws are asked at the place, else in the mean of the cell."""
        (b, k, _, y, x, vague), (B, K, H, W) = pairs, z.shape
        flat, group = z.reshape(-1), torch.as_tensor(self.costs.group(k.numpy(), self._lat(y).numpy(), K))
        wide, got = torch.as_tensor(self.costs.wide).float()[group], []
        at = None if place is None else place.view(B, K, 2, H, W).transpose(1, 2).reshape(B * 2, -1).view(B, 2, -1)
        for n, rows, cols in self._cells(y, x):
            c = ((b[n] * K + k[n])[:, None] * H + rows.clamp(0, H - 1)) * W + cols % W
            m, s = torch.nonzero((flat[c] > LEAST) & (rows >= 0) & (rows < H), as_tuple=True)
            a, c, dy, dx = n[m], c[m, s], y[n[m]] - rows[m, s], x[n[m]] - cols[m, s]
            if at is None:
                area = torch.as_tensor(self.area).float()[c // W % H]
                way = torch.stack([self._likely(y[a], x[a], vague[a], rows[m, s][:, None], cols[m, s][:, None], wide[a, l: l + 1])[:, 0] / area for l in range(2)], 1)
            else:
                e = c % (K * H * W)
                north, east = (dy - at[b[a], 0, e]) * self.high, (dx - at[b[a], 1, e]) * self.high * self.dlon / self.dlat * self._cos(y[a])
                r2 = north**2 + east**2
                way = torch.stack([torch.exp(-0.5 * r2 / wide[a, l] ** 2) / (2 * math.pi * (wide[a, l] / 1e3) ** 2) for l in range(2)], 1)
            got.append((a, c, way, dy, dx))
        return tuple(torch.cat(v) for v in zip(*got)) if got else (torch.zeros(0, dtype=torch.long),) * 2 + (torch.zeros(0, 2),) + (torch.zeros(0),) * 2

    def match(self, pairs, z, place=None):
        """(edges, gain, mate): the best combination of the carried ``pairs`` with those of z; ``mate`` [n]: the cell in which each goes on, −1: it has died."""
        b, k, depth, y, x, _ = pairs
        a, c, way, dy, dx = e = self.edges(pairs, z, place)
        K, H, W = z.shape[1:]
        lat = self._lat(torch.arange(H).float()).numpy()
        i, j, q = a.numpy(), c.numpy(), self.costs
        here, there = q.group(k.numpy(), self._lat(y).numpy(), K)[i], q.group(j // (H * W) % K, lat[j // W % H], K)
        gain = q.gain(here, q.depth(depth.numpy())[i], q.depth(z.reshape(-1).numpy()[j]), there, way.numpy().astype(float))
        cells, j = np.unique(j, return_inverse=True)
        mate = best(i, j, gain, len(b), len(cells)) if len(i) else np.full(len(b), -1)
        return e, gain, np.where(mate >= 0, cells[mate] if len(cells) else -1, -1)

    def _free(self, cell):
        """[n, P Q]: 0 at the points of the refined field that are in the ``cell`` s, −∞ where a cell has fewer."""
        north, east = self.at[0][cell // self.W % self.H], self.at[1][cell % self.W]
        return torch.where(torch.isfinite(north[:, :, None] + east[:, None]), 0.0, -math.inf).flatten(1)

    def near_by(self, pairs, a, c, g):
        """[n, P Q]: ln of how likely the a-th [n] of the carried ``pairs``, of the group g, lies at each of the points of the refined field in the cell c [n], by the
        two normal laws around the place where the wind has taken it."""
        W, y = self.W, pairs[3][a]
        dy, dx = y - c // W % self.H, (pairs[4][a] - c % W + W // 2) % W - W // 2
        north, east = self.at[0][c // W % self.H].nan_to_num(posinf=0.0), self.at[1][c % W].nan_to_num(posinf=0.0)
        near, km = torch.as_tensor(self.costs.near[g]).float(), torch.as_tensor(self.costs.wide[g]).float()
        wide, two = self._wide(y), []
        for share, s in ((near, km[:, 0]), (1 - near, km[:, 1])):
            sy, sx = (s**2 / w**2 + pairs[5][a, d] for d, w in enumerate((torch.full_like(wide, self.high), wide)))  # cells²
            r2 = ((north - dy[:, None]) ** 2 / sy[:, None])[:, :, None] + ((east - dx[:, None]) ** 2 / sx[:, None])[:, None]
            two.append(torch.log(share / (sy * sx).sqrt())[:, None, None] - 0.5 * r2)
        return torch.logaddexp(*two).flatten(1)

    def going(self, pairs, z):
        """Of the pairs that go on in the best combination of the carried ``pairs`` with the new boards z: (c [n], goes [n, P Q], gain [n], g [n]): the cell, ln
        of how likely such a pair lies at each of the points in it, by the two normal laws around the place where the wind has taken it, what the
        combination gains by it, and its group."""
        (a, c, *_), gain, mate = self.match(pairs, z)
        on = torch.nonzero(torch.as_tensor(mate)[a] == c)[:, 0]
        a, c = a[on], c[on]
        g = self.costs.group(pairs[1][a].numpy(), self._lat(pairs[3][a]).numpy(), z.shape[1])
        return c, (self.near_by(pairs, a, c, g) + self._free(c)).log_softmax(1), torch.as_tensor(gain[on.numpy()]).float(), g

    def laws(self, pairs, z):
        """Where in its cell every pair of the new boards z may lie: (cell [n], p [n, P Q]), the cell, counted through all boards and kinds, and ln of how likely
        the pair lies at each of the points of the refined field that are in it: all alike for one that was born, by its way for one that goes on (``going``).
        The best combination is not the only one: as far as it is not ``sure`` that a pair goes on, it is another one, that was born. ``pairs`` None:
        all are born."""
        cell = torch.nonzero(z.reshape(-1) > LEAST)[:, 0]
        p = self._free(cell).log_softmax(1)
        if pairs is not None and len(pairs[0]):
            c, goes, gain, g = self.going(pairs, z)
            n, (one, two) = torch.searchsorted(cell, c), torch.as_tensor(self.costs.sure[g]).float().T
            odds = (one * gain + two)[:, None]
            p[n] = torch.logaddexp(goes + torch.nn.functional.logsigmoid(odds), p[n] + torch.nn.functional.logsigmoid(-odds))
        return cell, p

    def points(self, cell, place):
        """[n]: which of the points of ``laws`` the ``place`` [n, 2] (north, east, in cells) in each ``cell`` is."""
        r, q = ((self.at[d][n] - place[:, d, None]).abs().argmin(1) for d, n in enumerate((cell // self.W % self.H, cell % self.W)))
        return r * self.at[1].shape[1] + q

    def _places(self, cell, point):
        """[n, 2]: the place of the ``point`` in each cell."""
        Q = self.at[1].shape[1]
        return torch.stack([self.at[0][cell // self.W % self.H, point // Q], self.at[1][cell % self.W, point % Q]], 1)

    def couples(self, cell, z, used=None):
        """Every pair of the boards z (``cell``: all that have one) with each other one that lies near it: (a, c, law, up, km): the first and the second by
        their numbers among the ``cell`` s, the law of ``Bonds`` that holds for them, and what makes of the rows and of the columns of the refined field
        between them the offset that it asks for; only of the laws that are ``used``."""
        B, K, H, W = z.shape
        flat, b, k, j, i = z.reshape(-1), cell // (K * H * W), cell // (H * W) % K, cell // W % H, cell % W
        nth = torch.full((len(flat),), -1)
        nth[cell] = torch.arange(len(cell))
        dj, di, l = (v.flatten() for v in torch.meshgrid(torch.arange(-1, 2), torch.arange(-2, 3), torch.arange(K), indexing="ij"))
        jj = j[:, None] + dj
        c = nth[((b[:, None] * K + l) * H + jj.clamp(0, H - 1)) * W + (i[:, None] + di) % W]
        a, s = torch.nonzero((c >= 0) & (jj >= 0) & (jj < H) & (c != torch.arange(len(cell))[:, None]), as_tuple=True)
        c, mean = c[a, s], 0.5 * (self._lat(j[a].float()) + self._lat(jj[a, s].float()))
        south = mean < -1e-6
        one, two = (torch.where(south & (v < K // 2), v ^ 1, v) for v in (k[a], l[s]))
        turn = 1 - 2 * (one > two).long()
        deep = (flat[cell[a]] > Bonds.DEEP).long() + (flat[cell[c]] > Bonds.DEEP)
        law = (((mean.abs() >= Bonds.TROPICS) * 3 + deep) * K + torch.minimum(one, two)) * K + torch.maximum(one, two)
        up, km = torch.where(south, -turn, turn), turn * EARTH / 1e3 * 2 * math.pi / self.lines[1] * torch.cos(torch.deg2rad(mean))
        return (a, c, law, up, km) if used is None else tuple(v[used[law]] for v in (a, c, law, up, km))

    def offsets(self, cell, point, a, c, up, km):
        """([E, P], [E, Q]): from each point of the cell of the a-th pair to where the c-th one lies, in rows toward the pole and in km to the east; the other
        way round where the law asks for the second pair's side."""
        (P, Q), (j, i) = (v.shape[1] for v in self.at), (cell // self.W % self.H, cell % self.W)
        row, column = self.first[0][j] + point // Q, self.first[1][i] + point % Q
        north = row[c, None] - self.first[0][j[a], None] - torch.arange(P)
        east = (column[c, None] - self.first[1][i[a], None] - torch.arange(Q) + self.lines[1] // 2) % self.lines[1] - self.lines[1] // 2
        return north * up[:, None], east * km[:, None]

    def settled(self, cell, p, point, z, generator=None):
        """The ``point`` s [n] of the pairs of z after ``sweeps`` rounds in which each, given where all others are, takes one of the points of its cell, as likely
        as its own law p (``laws``) and its ``Bonds`` make it: a Gibbs sampler of the law of all pairs together, kind by kind and, within one, by turns of
        cells whose pairs do not reach each other (every second row, every fourth column)."""
        K, H, W = z.shape[1:]
        a, c, law, up, km = self.couples(cell, z, self.bonds.used)
        turn = (cell // (H * W) % K * 2 + cell // W % H % 2) * 4 + cell % W % 4
        order = torch.argsort(turn[a], stable=True)
        a, c, law, up, km = (v[order] for v in (a, c, law, up, km))
        ends = torch.searchsorted(turn[a], torch.arange(8 * K + 1)).tolist()
        for _ in range(self.sweeps):
            u = torch.rand(len(cell), generator=generator)
            for t in range(8 * K):
                e = slice(ends[t], ends[t + 1])
                g = Bonds.gain(self.bonds.table, law[e], *self.offsets(cell, point, a[e], c[e], up[e], km[e])).flatten(1)
                n = torch.nonzero(turn == t)[:, 0]
                to = torch.full((len(cell),), -1)
                to[n] = torch.arange(len(n))
                point[n] = self._drawn(p[n].index_add(0, to[a[e]], g), u[n])
        return point

    @staticmethod
    def _drawn(p, u):
        """[n]: one of the points of each row, as likely as exp p, by the random numbers u [n]."""
        w = p.softmax(1).cumsum(1)
        return (w <= u[:, None] * w[:, -1:]).sum(1).clamp_max(p.shape[1] - 1)

    def _known(self, cell, p, shape):
        """[B, 4 K, H, W]: the mean and the variances of the places of the pairs in the ``cell`` s after their laws p."""
        w, known = p.softmax(1).view(len(p), len(self.at[0][0]), -1), torch.zeros(shape[0], shape[1], shape[2] * shape[3], 4)
        for d, at in enumerate((self.at[0][cell // self.W % self.H], self.at[1][cell % self.W])):
            q, at = w.sum(2 - d), torch.where(torch.isfinite(at), at, 0)
            mean = (q * at).sum(1)
            known.view(-1, 4)[cell, d], known.view(-1, 4)[cell, 2 + d] = mean, (q * (at - mean[:, None]) ** 2).sum(1)
        known = known.view(*shape, 4).permute(0, 1, 4, 2, 3)
        return torch.cat([known[:, :, :2].flatten(1, 2), known[:, :, 2:].flatten(1, 2)], 1)

    def combined(self, pairs, z, generator=None):
        """The new boards z [B, K, H, W] with the places of their pairs, [B, 3 K, H, W]: points of the refined field. A pair that goes on lies where the wind has
        taken it, but for what the wind leaves unsaid, in the cell where the board has it; one that is born lies anywhere in its cell; with ``bonds`` they
        settle it between them. An ``open`` chain draws no places and keeps what is known of them, [B, 5 K, H, W]. ``pairs`` None: all are new."""
        B, K, H, W = z.shape
        cell, p = self.laws(pairs, z)
        if self.open:
            return torch.cat([z, self._known(cell, p, z.shape)], 1)
        point = self._drawn(p, torch.rand(len(cell), generator=generator))
        if self.bonds is not None and len(cell):
            point = self.settled(cell, p, point, z, generator)
        place = torch.zeros(B * K * H * W, 2)
        place[cell] = self._places(cell, point)
        return torch.cat([z, place.view(B, K, H, W, 2).permute(0, 1, 4, 2, 3).reshape(B, 2 * K, H, W)], 1)
