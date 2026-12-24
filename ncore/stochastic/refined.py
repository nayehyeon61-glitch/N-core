"""The topology of a refined field, seen from the cells of the coarse grid (design.md §65.31, §65.37).

``Board``: the persistent highs and lows of fields on a 1.5° grid, per 5.625° cell and row. ``Finer``: a coarse field as the
smooth field on the finer grid that it is the sampling of. ``CoarsePairs`` puts the two together: the pairs that the coarse
state itself already has once it is read as a smooth field, with their depths and basins. They are what the board of the truly
refined field is to be inferred from: how deep a high is depends on the saddle on the way to the next higher one, which can
lie far outside of what a convolution of the coarse fields sees.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ncore.manifold.persistence import MergeForest, grid_edges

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
