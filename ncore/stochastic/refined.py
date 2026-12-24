"""The topology of a refined field, seen from the cells of the coarse grid, and as a variable of the forecast (design.md §65.31, §65.37).

``Board``: the persistent highs and lows of fields on a 1.5° grid, per 5.625° cell and row. ``Finer``: a coarse field as the
smooth field on the finer grid that it is the sampling of. ``CoarsePairs`` puts the two together: the pairs that the coarse
state itself already has once it is read as a smooth field, with their depths and basins. They are what the board of the truly
refined field is to be inferred from: how deep a high is depends on the saddle on the way to the next higher one, which can
lie far outside of what a convolution of the coarse fields sees.

``RefinedBoard``: the board as a member of the ensemble carries it (감자 12-24 01:22–01:27: p(z | (y|x)): x the coarse state, y the field it
is refined to, z the combination of that field's topology; and how the combination changes in time). At the end of every day the member's state
x is settled: the core, the annihilation, panel 1's probability and what has been created. Only then the board of its refined field is inferred
from it, with the board of the day before,

    z = m(x, z₋₁) + σ(x, z₋₁) ⊙ ẑ,        ẑ drawn by flow matching given x, z₋₁, m and σ;

the networks are told x and the pairs that x has itself as a smooth field: the topology before the refinement tells that after it.

First the mean and the size, by a network that is asked for nothing else: what can be known of the place of a pair is little, and a flow that has
to learn the shape of the board too finds only part of it. Then the operator, for the shape and for what belongs together. It is learned from
true states and true boards of the same hour, so nothing in it depends on a forecast's error, and what a forecast knows of the refined topology
fades with what it knows of the coarse state.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ncore.manifold.persistence import MergeForest, grid_edges
from ncore.stochastic.panel import UNet, fixed_channels, within

LEVELS = (250, 500, 850)
ROWS = tuple(f"{v}{p}" for v in ("vo", "t") for p in LEVELS)
KEPT = ("high", "low", "owner", "east", "north", "variance")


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


class Board:
    """The fields of a batch of times [F, R, lat, lon] → what every coarse cell shows of their pairs and moments, [F, R, 6
    (``KEPT``), H, W]. ``sd`` [R, lat]: the unit of every row at every latitude. ``moments`` False: only the pairs' three."""

    def __init__(self, lat, lon, clat, clon, sd, moments: bool = True):
        self.shape, self.C, self.moments = (len(clat), len(clon)), len(clat) * len(clon), moments
        self.forest = MergeForest(grid_edges(len(lat), len(lon)), len(lat) * len(lon))
        c, dx, dy, w = cells(lat, lon, clat, clon)
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x))  # noqa: E731
        self.c, self.dx, self.dy, self.w = t(c), t(dx).float(), t(dy).float(), t(w).float()
        self.sd = t(np.repeat(np.asarray(sd)[:, :, None], len(lon), 2).reshape(len(sd), -1)).float()  # [R, V]
        self.mass = torch.zeros(self.C).index_add_(0, self.c, self.w)

    def __call__(self, x):
        F, R = x.shape[:2]
        f = torch.as_tensor(x).reshape(F, R, -1) / self.sd[None]
        V = f.shape[-1]
        g = f.reshape(F * R, V)
        out = torch.zeros(F * R, len(KEPT) if self.moments else 3, self.C)
        owner = []
        for k, sign in enumerate((-1.0, 1.0)):  # highs are the lows of −f
            t = self.forest.lows(sign * g)
            d = t.death - t.birth
            d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))  # the oldest component never dies: no depth
            v = t.vertex
            slot = t.field * self.C + self.c[v]
            best = torch.zeros(F * R * self.C).scatter_reduce(0, slot, d.float(), "amax")
            out[:, k] = best.view(F * R, self.C)
            owner.append(d[t.node].view(F * R, V).float())  # the depth of the pair whose basin a point lies in
        own = torch.where(owner[0] >= owner[1], owner[0], -owner[1])
        mean = lambda y: torch.zeros(F * R, self.C).index_add_(1, self.c, y * self.w) / self.mass  # noqa: E731
        out[:, 2] = mean(own)
        if self.moments:
            m = mean(g)
            r = g - m[:, self.c]
            out[:, 3], out[:, 4], out[:, 5] = mean(r * self.dx), mean(r * self.dy), mean(r * r)
        return out.view(F, R, -1, *self.shape)


def _circle(at, n: int):
    """[len(at), n]: trigonometric interpolation from ``n`` equally spaced points of a circle to the places ``at``, in units of their
    spacing from the first."""
    x = torch.as_tensor(at, dtype=torch.float64)[:, None] - torch.arange(n, dtype=torch.float64)[None]
    k = torch.arange(1, (n + 1) // 2, dtype=torch.float64)
    w = 1 + 2 * torch.cos(2 * math.pi * x[..., None] * k / n).sum(-1)
    return ((w + torch.cos(math.pi * x)) if n % 2 == 0 else w).float() / n


class Finer:
    """Scalar fields […, H, W] on the centres of the cells of a regular latitude–longitude grid → […, h, w] on a finer one, by
    trigonometric interpolation along the circles of latitude and along the great circles that go on over the poles."""

    def __init__(self, clat, clon, lat, lon):
        H, W = len(clat), len(clon)
        self.east = _circle((np.asarray(lon) - clon[0]) / (clon[1] - clon[0]), W)  # [w, W]
        north = _circle((np.asarray(lat) - clat[0]) / (clat[1] - clat[0]), 2 * H)
        self.here, self.beyond = north[:, :H], north[:, H:].flip(1)  # the second half of a great circle lies on the other side
        self.poles = np.where(np.abs(np.asarray(lat)) > 90 - 1e-6)[0].tolist()

    def __call__(self, f):
        f = f.float()
        y = self.here @ (f @ self.east.T) + self.beyond @ (f.roll(f.shape[-1] // 2, -1) @ self.east.T)
        for j in self.poles:  # one point, one value: or rounding would choose the longitude at which a high of the pole lies
            y[..., j, :] = y[..., j, :].mean(-1, keepdim=True)
        return y


class CoarsePairs:
    """Anomalies of the board's rows on the coarse grid [B, 6, H, W] (1e-5/s, K) → the highs, lows and basins of the smooth field
    they are the sampling of: [B, 18, H, W], the depths as ± ln(1 + |d|). ``unit`` [6, lat]: the board's."""

    def __init__(self, clat, clon, lat, lon, unit):
        self.finer = Finer(clat, clon, lat, lon)
        self.board = Board(np.asarray(lat, float), np.asarray(lon, float), np.asarray(clat, float), np.asarray(clon, float), unit, moments=False)

    def __call__(self, x):
        y = self.board(self.finer(x)).flatten(1, 2)
        return y.sign() * y.abs().log1p()


def path(x0, x1, t):
    """(x_t, dx_t/dt) of the trigonometric path from the noise x₀ to the data x₁; t [B]."""
    th = 0.5 * math.pi * t.view(-1, *[1] * (x0.dim() - 1))
    return th.cos() * x0 + th.sin() * x1, 0.5 * math.pi * (th.cos() * x1 - th.sin() * x0)


class BoardNets(nn.Module):
    """The two networks of the board: ``guess(c)`` → its mean and ln σ² [B, K, H, W] each, in units of every kind of pair's size;
    ``velocity(z_t, t, c, guess)`` of the flow that draws (z − m) / σ. ``reach`` [2, 2K]: how far the guesses went in the fit."""

    def __init__(self, n_c: int, K: int, width: int = 64, blocks: int = 1, drop: float = 0.0, reach=None):
        super().__init__()
        self.panel, self.flow = UNet(n_c, 2 * K, width, blocks, drop), UNet(n_c + 3 * K + 4, K, width, blocks, drop)
        self.reach = None if reach is None else torch.as_tensor(np.asarray(reach), dtype=torch.float32)[:, None, :, None, None]

    def guess(self, c):
        y = self.panel(c)
        return (y if self.reach is None else torch.maximum(torch.minimum(y, self.reach[1]), self.reach[0])).chunk(2, 1)

    def velocity(self, z, t, c, guess):
        th = 0.5 * math.pi * t
        tf = torch.stack([th.sin(), th.cos(), (2 * th).sin(), (2 * th).cos()], 1)[:, :, None, None].expand(-1, -1, *z.shape[2:])
        return self.flow(torch.cat([z, c, *guess, tf], 1))

    @torch.no_grad()
    def draw(self, z, c, guess, steps: int = 4):
        """The noise z [B, K, H, W] along the flow (Heun's method), and put back on m and σ."""
        h = 1.0 / steps
        for i in range(steps):
            t = torch.full((len(z),), i * h)
            a = self.velocity(z, t, c, guess)
            z = z + 0.5 * h * (a + self.velocity(z + h * a, t + h, c, guess))
        return guess[0] + (0.5 * guess[1]).exp() * z


class RefinedBoard(nn.Module):
    """``forward(x, before, S, generator)``: the boards of the refined fields of the states x [B, P, M] (the rows of the Π field as
    departures from their yearly cycles, in the modes of ``inv``) → [B, K, H, W] as ln(1 + depth). ``before``: those of the day before
    (None: the season's), S [B, 3]: ``panel.season``. ``file``: what ``scripts/topo/day_board.py fit`` keeps."""

    def __init__(self, file: str, steps: int | None = None):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False)
        self.inv, self.K, self.steps = np.asarray(ck["inv"]), int(ck["K"]), int(steps or ck["steps"])
        lat, lon = np.asarray(ck["lat"], float), np.asarray(ck["lon"], float)
        self.shape, self.limit = (len(lat), len(lon)), ck["limit"]
        t = lambda v: torch.as_tensor(np.asarray(v)).float()  # noqa: E731
        self.register_buffer("to_grid", t(ck["to_grid"]), persistent=False)
        self.register_buffer("fixed", t(fixed_channels(ck["land"], ck["height"], lat, len(lon)))[None], persistent=False)
        self.size, self.unit, self.clim = t(ck["size"])[None, :, None], t(ck["unit"])[None, :, None, None], np.asarray(ck["clim"], np.float32)
        k = ck["own"]
        self.own, self.own_rows, self.scale = CoarsePairs(lat, lon, k["lat"], k["lon"], k["unit"]), list(k["rows"]), t(k["scale"])[None, :, None]
        self.own_mean, self.own_sd = (t(k[v])[None, :, None, None] for v in ("mean", "sd"))
        self.nets = BoardNets(ck["n_c"], self.K, ck["width"], ck["blocks"], reach=ck["reach"])
        self.nets.load_state_dict(ck["state"])
        self.nets.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x, before, S, generator=None, centred=lambda v: v):
        x, B = x @ self.to_grid, len(x)
        own = self.own((x[:, self.own_rows] * self.scale).view(B, -1, *self.shape))
        rows = within((x / self.size).view(B, -1, *self.shape), self.limit)
        return self.told(torch.cat([rows, (own - self.own_mean) / self.own_sd], 1), before, S, generator, centred)

    @torch.no_grad()
    def told(self, x, before, S, generator=None, centred=lambda v: v):
        """The same from what the networks are told of the states: their rows on the grid in units of their size, and the pairs they have themselves."""
        B, (H, W) = len(x), self.shape
        clim = torch.tensor(np.tensordot(S, self.clim, 1))
        was = torch.zeros(B, self.K, H, W) if before is None else (before - clim) / self.unit
        c = torch.cat([x, was, self.fixed.expand(B, -1, -1, -1), torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, H, W)], 1)
        z = self.nets.draw(centred(torch.randn(B, self.K, H, W, generator=generator)), c, self.nets.guess(c), self.steps)
        return (z * self.unit + clim).clamp_min(0)
