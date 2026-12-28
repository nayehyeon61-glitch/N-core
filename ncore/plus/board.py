"""The second panel of the + version: the topology of the 1.5° field, as a combination of pairs that goes through the day (design.md §65.75).

A board is what the persistent highs and lows of a state look like from the cells of the 5.625° grid (``ncore.stochastic.refined.Board``): for
the vorticity and the temperature at 250, 500 and 850 hPa, departures from the season in units of their rms at the latitude, the deepest high and
the deepest low of every cell, ln(1 + depth), and the point of the grid where it lies: [36, 32, 64], 12 kinds, then their places.

    ``Pairs``   a state → its board, on the GPU (the merge forest of all fields at once)
    ``Word``    x(t) and what panel 1 says of x(t + 24 h) → how likely every cell holds a pair of each kind and class of depth after 6, 12, 18
                and 24 h: a chain with real coefficients
    ``Ride``    the combination: from the board that a member has, pair by pair with the wind, the way through those four chains that is the
                nearest to nature's law of the pairs, births and deaths included (``ncore.stochastic.bridge``: optimal transport between chains
                of different mass, the couples that hold a storm together, §65.46–48); on the CPU
    ``paint``   a board on the 1.5° grid again, each pair at its place: what the operator is told

The laws of the pairs (how they ride, grow, die, are born and hold each other) are those learnt from ERA5's boards of 2009–2016 for world w17
(``assets/plus_topology/pairs.npz``). There the vorticity was the archive's own field; here it is that of the 1.5° winds, the only one a forecast has,
with an eighth to a quarter fewer deep pairs. How often nature has which depth is therefore measured anew, and the way between two chains is solved
for the chains as they are, so the difference does not stay in the boards."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from ncore.manifold.persistence import MergeForest, grid_edges
from ncore.plus.net import Net
from ncore.plus.sphere import Harmonics, rows_of, unshift_rows
from ncore.plus.store import H, W, Climate, at
from ncore.stochastic.bridge import Bridge, Classes, Couples, at_least
from ncore.stochastic.chain import LEAST, Chain, cells

K, HOURS, LEVELS = 12, 4, (250, 500, 850)
LAT, LON = np.linspace(-90.0, 90.0, H + 1), 360 / W * np.arange(W)
CLAT, CLON = -87.1875 + 5.625 * np.arange(32), 5.625 * np.arange(64)
ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "plus_topology", "pairs.npz")
WINDS = [at(f"{v}{p}") for p in LEVELS for v in "uv"]


def shares(fine_lat: np.ndarray, fine_lon: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """([32, h], [64, w]): the means over the cells of the 5.625° grid of fields on a finer one whose points stand for the boxes around them."""
    def over(edges, points):
        a, b = np.maximum(edges[:-1, None], points[None, :-1]), np.minimum(edges[1:, None], points[None, 1:])
        return a, b

    h, w = len(fine_lat), len(fine_lon)
    a, b = over(np.linspace(-90, 90, len(CLAT) + 1), np.linspace(-90, 90, h + 1))
    north = (np.sin(np.deg2rad(b)) - np.sin(np.deg2rad(a))) * (b > a)
    east = np.zeros((len(CLON), w))
    for turn in (-360, 0, 360):
        a, b = over(5.625 * (np.arange(len(CLON) + 1) - 0.5), 360 / w * (np.arange(w + 1) - 0.5) + turn)
        east += (b - a).clip(0)
    return tuple(torch.as_tensor(v / v.sum(1, keepdims=True), dtype=torch.float32) for v in (north, east))


class Pairs(nn.Module):
    """``forward(k, x)``: the boards [B, 3 K, 32, 64] of the states x [B, C, H, W] (physical units) at the times k. ``unit`` [6, 121]: the rms of
    each row's departure at every latitude (``measure``)."""

    def __init__(self, sphere: Harmonics, climate: Climate, unit: np.ndarray | None = None):
        super().__init__()
        self.sphere, self.climate = sphere, climate
        self.forest = MergeForest(grid_edges(len(LAT), len(LON)), len(LAT) * len(LON))
        c, dx, dy, _ = cells(LAT, LON, CLAT, CLON)
        put = lambda n, a, t: self.register_buffer(n, torch.as_tensor(np.ascontiguousarray(a), dtype=t), persistent=False)  # noqa: E731
        put("cell", c, torch.long)
        put("off", 0.5 * np.stack([dy, dx], 1), torch.float32)
        put("unit", np.ones((6, len(LAT))) if unit is None else unit, torch.float32)
        put("use", WINDS + [at(f"t{p}") for p in LEVELS], torch.long)

    def rows(self, k: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """[B, 6, 121, 240]: the departures of the vorticity (1e-5/s) and the temperature (K) from the season."""
        d = x[:, self.use] - self.climate(k, self.use)
        zeta, _ = self.sphere.vortdiv(d[:, 0:6:2], d[:, 1:6:2])
        y = unshift_rows(torch.cat([1e5 * self.sphere.grid(zeta), d[:, 6:]], 1))
        for j in (0, -1):  # a pole is one point
            y[:, :, j] = y[:, :, j].mean(-1, keepdim=True)
        return y

    @torch.no_grad()
    def forward(self, k, x) -> torch.Tensor:
        y = self.rows(k, x) / self.unit[None, :, :, None]
        B, n = len(y), len(CLAT) * len(CLON)
        g, F = y.reshape(B * 6, -1), B * 6
        depth, place = y.new_zeros(F, 2, n), y.new_zeros(F, 2, n, 2)
        for s, sign in enumerate((-1.0, 1.0)):  # highs are the lows of −f
            t = self.forest.lows(sign * g)
            d = t.death - t.birth
            d = torch.where(torch.isfinite(d), d, (-t.birth).clamp_min(0))  # the deepest of the globe never dies: it ends at the season's value
            slot = t.field * n + self.cell[t.vertex]
            best = y.new_zeros(F * n).scatter_reduce(0, slot, d, "amax")
            m = torch.nonzero((d > 0) & (d == best[slot]))[:, 0]
            where = y.new_zeros(F * n, 2)
            where[slot[m]] = self.off[t.vertex[m]]
            depth[:, s], place[:, s] = best.view(F, n), where.view(F, n, 2)
        shape = (len(CLAT), len(CLON))
        place = place.view(B, K, n, 2).permute(0, 1, 3, 2).reshape(B, 2 * K, *shape)
        return torch.cat([depth.view(B, K, *shape).log1p(), place], 1)

    def measure(self, batches) -> np.ndarray:
        """The units from (k, x) of many times."""
        total, n = 0.0, 0
        for k, x in batches:
            y = self.rows(k, x).double()
            total, n = total + y.square().mean(-1).sum(0), n + len(y)
        sd = (total / n).sqrt().cpu().numpy()
        sd[:, [0, -1]] = sd[:, [1, -2]]
        sd = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9.0, mode="valid"), 1, sd)
        self.unit.copy_(torch.as_tensor(sd, dtype=torch.float32))
        return sd.astype(np.float32)


def depths_of(boards: np.ndarray, ranks: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """[K, 32, len(ranks)]: the quantiles of nature's ln(1 + depth) at every latitude; a latitude has the pairs of the other half too, where the
    ``kinds`` take each other's places."""
    z = np.asarray(boards[:, :K], np.float32)
    both = lambda k, y: np.concatenate([z[:, k, y].ravel(), z[:, kinds[k], -1 - y].ravel()])  # noqa: E731
    return np.stack([[np.quantile(both(k, y), ranks) for y in range(z.shape[2])] for k in range(K)]).astype(np.float32)


class Word(nn.Module):
    """``forward(maps, numbers)`` → ln p [B, HOURS, K, classes, 32, 64]. Without any knowledge it says how often nature has each class there."""

    def __init__(self, inputs: int, numbers: int, size: str, width: torch.Tensor, save: bool = False):
        """``width`` [K, 32, classes]: ``Classes.width``."""
        super().__init__()
        self.net, self.classes = Net(inputs, numbers, size, save=save), width.shape[-1]
        d = self.net.width
        self.mid = nn.Sequential(nn.LayerNorm(d, eps=1e-6), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, HOURS * K * self.classes))
        nn.init.zeros_(self.mid[-1].weight)
        nn.init.zeros_(self.mid[-1].bias)
        north, east = shares(rows_of(H), LON)
        self.register_buffer("north", north, persistent=False)
        self.register_buffer("east", east, persistent=False)
        self.register_buffer("had", torch.as_tensor(width).float().log().permute(0, 2, 1)[None, None, ..., None].contiguous())

    def forward(self, maps, numbers):
        f = self.net(maps, numbers)
        f = self.north @ f.float() @ self.east.T
        y = self.mid(f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return (y.reshape(len(f), HOURS, K, self.classes, *f.shape[-2:]) + self.had).log_softmax(3)


def nats(lnp: torch.Tensor, cell: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The mean over the globe of −ln p of the classes ``cell`` [B, HOURS, K, 32, 64] that nature's cells hold; ``weight`` [32, 1] with the mean 1."""
    return -(lnp.gather(3, cell[:, :, :, None].long())[:, :, :, 0] * weight).mean()


class Ride:
    """The boards of a batch of members through one day; everything on the CPU. ``depths``, ``ranks``: nature's law of the depths (``depths_of``)."""

    def __init__(self, depths=None, ranks=None, asset: str = ASSET):
        z = np.load(asset)
        self.kinds = z["kinds"]
        self.classes = Classes(z["depths"] if depths is None else depths, z["ranks"] if ranks is None else ranks)
        chain = Chain(CLAT, CLON, z["share"], float(z["spread"]), {k: z[k] for k in ("goes", "grows", "birth", "wide", "near", "sure")}, open=True)
        self.bridge = Bridge(chain, K, Couples(CLAT, z["kinds"], z["phi"], z["theta"], z["levels"]))

    def _split(self, p):
        """The chances of the shallow parts and of the classes of depth, [B, K, 32, 64, n] each."""
        n = self.classes.PARTS
        q = p.permute(0, 1, 3, 4, 2).contiguous()
        return q[..., :n], q[..., n:]

    def step(self, board, old, new, wind, generator=None):
        """The boards six hours later: ``old``, ``new`` [B, K, classes, 32, 64] the chances before and after, ``wind`` [B, 6, 32, 64] at the step's
        start (u, v at 250, 500 and 850 hPa in turn)."""
        (low, deep), (_, had) = self._split(new), self._split(old)
        b = self.bridge
        return b.step(b.chain.carried(board, wind, K), b.solve(had, deep, wind), self.classes, low, generator, b.deep(deep))

    @torch.no_grad()
    def day(self, board, before, word, winds, generator=None):
        """``board`` [B, 3 K, 32, 64] now, ``before`` the chances of now (None: as the first ones to come), ``word`` [B, HOURS, K, classes, 32, 64],
        ``winds`` [B, HOURS, 6, 32, 64] at 0, 6, 12, 18 h → the boards at 6, 12, 18, 24 h [B, HOURS, 3 K, 32, 64]."""
        out, old = [], word[:, 0] if before is None else before
        for h in range(HOURS):
            board = self.step(board, old, word[:, h], winds[:, h], generator)
            old = word[:, h]
            out.append(board)
        return torch.stack(out, 1)


class Paint(nn.Module):
    """Boards [B, 3 K, 32, 64] → [B, K, H, W]: ln(1 + depth) of every pair that is followed, shared by the points of the 1.5° grid around it."""

    def __init__(self):
        super().__init__()
        self.register_buffer("lat", torch.as_tensor(CLAT, dtype=torch.float32)[:, None], persistent=False)
        self.register_buffer("lon", torch.as_tensor(CLON, dtype=torch.float32), persistent=False)

    def forward(self, board: torch.Tensor) -> torch.Tensor:
        board = board.float()
        B, (h, w) = len(board), board.shape[-2:]
        z, place = board[:, :K], board[:, K:].view(B, K, 2, h, w)
        z = torch.where(z > LEAST, z, 0)
        r = ((self.lat + 5.625 * place[:, :, 0] + 90) * H / 180 - 0.5).clamp(0, H - 1.001)
        c = (self.lon + 5.625 * place[:, :, 1]) * W / 360
        i, j = r.floor(), c.floor()
        out = z.new_zeros(B * K, H * W)
        for di, a in ((0, 1 - (r - i)), (1, r - i)):
            for dj, b in ((0, 1 - (c - j)), (1, c - j)):
                n = ((i.long() + di) * W + (j.long() + dj) % W).view(B * K, -1)
                out.scatter_add_(1, n, (z * a * b).reshape(B * K, -1))
        return out.view(B, K, H, W)


def shown(asked: torch.Tensor, own: torch.Tensor, deep: float = float(np.log1p(0.8))) -> tuple[torch.Tensor, torch.Tensor]:
    """How far a field shows the board it was made for: [K] of the deep pairs that ``asked`` [B, 3 K, 32, 64] has, the share that the field's
    ``own`` board has too, in the cell or beside it and at least half as deep; and how many deep ones ``own`` has for each that was asked for."""
    a, b = asked[:, :K] > deep, own[:, :K]
    around = nn.functional.max_pool2d(nn.functional.pad(torch.cat([b[..., -1:], b, b[..., :1]], -1), (0, 0, 1, 1), value=-1.0), 3, 1)
    there = around >= torch.log1p(0.5 * torch.expm1(asked[:, :K]))
    n = a.sum((0, 2, 3)).clamp_min(1)
    return (a & there).sum((0, 2, 3)) / n, (b > deep).sum((0, 2, 3)) / n


__all__ = ["ASSET", "CLAT", "CLON", "HOURS", "K", "WINDS", "Classes", "Pairs", "Paint", "Ride", "Word", "at_least", "depths_of", "nats", "shares", "shown"]
