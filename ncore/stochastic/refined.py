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
EARTH = 6.371e6
MOVES = (0.55, 0.8, 0.9)  # the share of its level's wind that a pair moves with (design.md §65.42)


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


class Carrier:
    """Boards taken along by the wind (design.md §65.42): what a cell shows after ``hours`` is what was where its air comes from. What of a board is
    not that has been born, has died or has changed.

    The pairs of a level move with a share of its wind (``MOVES``, measured): those of 850 hPa nearly with it, those of the jet's level with half
    of it, because a storm goes as a whole at the speed of the air in its middle. The wind is the rotational one, from the vorticity at ``LEVELS``
    in the modes whose maps are ``to_grid`` [M, H · W], of the degrees ``deg``."""

    def __init__(self, lat, lon, deg, to_grid, share=MOVES, hours: float = 6.0, reach: int = 8):
        deg, self.shape, self.reach = np.asarray(deg, float), (len(lat), len(lon)), reach
        lap = np.where(deg > 0, -(EARTH**2) / np.maximum(deg * (deg + 1), 1), 0.0)
        self.psi = torch.as_tensor(lap[:, None] * np.asarray(to_grid, float)).float()
        H, W = self.shape
        self.cos = torch.as_tensor(np.cos(np.deg2rad(np.asarray(lat, float)))).float()[:, None]
        self.kx, self.ky = torch.arange(W // 2 + 1).float() * (torch.arange(W // 2 + 1) < W // 2), torch.arange(H + 1).float() * (torch.arange(H + 1) < H)
        s = torch.as_tensor(share).float()[:, None, None] * hours * 3600 / EARTH
        self.by = (s / (2 * math.pi / W), s / (math.pi / H))  # cells to the east and to the north per m/s

    def wind(self, zeta):
        """[B, 6, H, W]: u, v at 250, 500, 850 hPa (m/s) of the vorticity zeta [B, 3, M] (1/s)."""
        H, W = self.shape
        psi = (zeta.float() @ self.psi).view(-1, H, W)
        v = torch.fft.irfft(torch.fft.rfft(psi) * 1j * self.kx, W) / (EARTH * self.cos)
        circle = torch.cat([psi, psi.flip(-2).roll(W // 2, -1)], -2)  # a meridian goes on over the pole on the other side
        u = -torch.fft.irfft(torch.fft.rfft(circle, dim=-2) * 1j * self.ky[:, None], 2 * H, -2)[:, :H] / EARTH
        return torch.stack([u, v], 1).view(-1, 6, H, W)

    def __call__(self, z, wind):
        """z [B, 12, H, W] (the kinds of ``ROWS``, highs and lows) as it is once the wind [B, 6, H, W] has moved it."""
        (H, W), B, r = self.shape, len(z), self.reach + 1
        dx = (-wind[:, 0::2] * self.by[0] / self.cos).clamp(-self.reach, self.reach)
        dy = -wind[:, 1::2] * self.by[1]
        x = (torch.arange(W).float() + dx + r) * 2 / (W + 2 * r - 1) - 1
        y = (torch.arange(H).float()[:, None] + dy).clamp(0, H - 1) * 2 / (H - 1) - 1
        k = z.view(B, 2, 3, 2, H, W).transpose(1, 2).reshape(3 * B, 4, H, W)  # all kinds of a level go the same way
        k = torch.cat([k[..., -r:], k, k[..., :r]], -1)
        k = nn.functional.grid_sample(k, torch.stack([x, y], -1).view(3 * B, H, W, 2), align_corners=True, padding_mode="border")
        return k.view(B, 3, 2, 2, H, W).transpose(1, 2).reshape(B, 12, H, W)


def path(x0, x1, t):
    """(x_t, dx_t/dt) of the trigonometric path from the noise x₀ to the data x₁; t [B]."""
    th = 0.5 * math.pi * t.view(-1, *[1] * (x0.dim() - 1))
    return th.cos() * x0 + th.sin() * x1, 0.5 * math.pi * (th.cos() * x1 - th.sin() * x0)


def sown(seeds, e):
    """White noise e [B, K, H, W] in which the pairs are bound to each other, those that share a cell and those that lie beside each other:
    ``seeds`` [W // 2 + 1, K H, K H], a factor of the covariance of all kinds and latitudes for every zonal wavenumber."""
    y = torch.einsum("mij,bjm->bim", seeds, torch.fft.rfft(e, norm="ortho").flatten(1, 2))
    return torch.fft.irfft(y, n=e.shape[-1], norm="ortho").reshape(e.shape)


def graded(z, drawn, nature):
    """The boards z [B, K, H, W] of the flow on nature's scale of depths. ``drawn``, ``nature`` [K, H, Q]: the quantiles, at every latitude, of what the
    flow draws and of the boards of the analyses. A flow is smooth and its tails have no end, but many a cell has no pair at all (0) and
    none is deeper than the deepest; what is only cut at 0 is too much on the whole, and a board that goes on from the one before heaps this up."""
    (B, K, H, W), x, y = z.shape, drawn.flatten(0, 1), nature.flatten(0, 1)
    v = z.permute(1, 2, 0, 3).reshape(K * H, B * W)
    k = torch.searchsorted(x, v).clamp(1, x.shape[1] - 1)
    (x0, x1), (y0, y1) = ((q.gather(1, k - 1), q.gather(1, k)) for q in (x, y))
    return (y0 + (y1 - y0) * ((v - x0) / (x1 - x0).clamp_min(1e-9)).clamp(0, 1)).view(K, H, B, W).permute(2, 0, 1, 3)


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


class Motion:
    """What a board that goes on in steps of six hours is told beside the state of its hour (design.md §65.42): the board before as it was
    and as the wind has moved it, the wind, and the time of the day. ``clim`` [4, 3, K, H, W]: the season's boards at 0, 6, 12, 18 UTC;
    ``mean_wind`` [4, 3, 6, H, W]: the wind's yearly cycles; ``wind_unit`` [6], ``unit`` [K]."""

    def __init__(self, carrier, zeta, clim, mean_wind, wind_unit, unit, lon):
        t = lambda v: torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
        self.carrier, self.zeta, self.clim, self.mean_wind = carrier, list(zeta), np.asarray(clim, np.float32), np.asarray(mean_wind, np.float32)
        self.wind_unit, self.unit, self.lon = t(wind_unit)[None, :, None, None], t(unit)[None, :, None, None], np.deg2rad(np.asarray(lon, float))

    def season(self, S, h):
        return torch.as_tensor(np.tensordot(S, self.clim[h % 4], 1)).float()

    def wind(self, x, S, h):
        """The wind [B, 6, H, W] (m/s) of the states x [B, P, M] at the hour ``h`` (0 … 3)."""
        return self.carrier.wind(x[:, self.zeta]) + torch.as_tensor(np.tensordot(S, self.mean_wind[h], 1)).float()

    def __call__(self, wind, before, S, h):
        """[B, 2K + 8, H, W] from the wind of the hour ``h`` and the board six hours ago (None: the season's)."""
        was = self.season(S, h - 1)
        before = was if before is None else before
        sun = self.lon + 0.5 * math.pi * h
        sun = torch.as_tensor(np.stack([np.cos(sun), np.sin(sun)])).float()[None, :, None].expand(len(wind), 2, *wind.shape[-2:])
        return torch.cat([(before - was) / self.unit, (self.carrier(before, wind) - self.season(S, h)) / self.unit, wind / self.wind_unit, sun], 1)


class RefinedBoard(nn.Module):
    """``forward(x, before, S, generator)``: the boards of the refined fields of the states x [B, P, M] (the rows of the Π field as
    departures from their yearly cycles, in the modes of ``inv``) → [B, K, H, W] as ln(1 + depth). ``before``: those of the day before
    (None: the season's), S [B, 3]: ``panel.season``. ``file``: what ``scripts/topo/day_board.py fit`` keeps. One that was fitted with
    ``--step 6`` goes on in steps of six hours: x is the state of the ``hour`` 0 … 3 of the day (0, 6, 12, 18 UTC), ``before`` the board six hours ago."""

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
        self.step, self.motion = int(ck.get("step", 24)), None
        if self.step == 6:
            k = ck["motion"]
            self.motion = Motion(Carrier(lat, lon, ck["deg"], ck["to_grid"], k["share"]), k["zeta"], self.clim, k["wind"], k["wind_unit"], ck["unit"], lon)
        k = ck["own"]
        self.own, self.own_rows, self.scale = CoarsePairs(lat, lon, k["lat"], k["lon"], k["unit"]), list(k["rows"]), t(k["scale"])[None, :, None]
        self.own_mean, self.own_sd = (t(k[v])[None, :, None, None] for v in ("mean", "sd"))
        self.nets = BoardNets(ck["n_c"], self.K, ck["width"], ck["blocks"], reach=ck["reach"])
        self.nets.load_state_dict(ck["state"])
        self.nets.eval().requires_grad_(False)
        self.seeds = ck.get("seeds")  # ``sown``: how the pairs are bound to each other in the noise
        self.depths = None if ck.get("depths") is None else t(ck["depths"])  # [2, K, H, Q]: ``graded``

    @torch.no_grad()
    def forward(self, x, before, S, generator=None, centred=lambda v: v, hour: int = 3):
        maps, B = x @ self.to_grid, len(x)
        own = self.own((maps[:, self.own_rows] * self.scale).view(B, -1, *self.shape))
        rows = within((maps / self.size).view(B, -1, *self.shape), self.limit)
        was = None if self.motion is None else self.motion(self.motion.wind(x, S, hour), before, S, hour)
        return self.told(torch.cat([rows, (own - self.own_mean) / self.own_sd], 1), before, S, generator, centred, was, hour)

    @torch.no_grad()
    def told(self, x, before, S, generator=None, centred=lambda v: v, was=None, hour: int = 3):
        """The same from what the networks are told of the states: their rows on the grid in units of their size, and the pairs they have themselves.
        ``was``: what they are told of the board before (``Motion``, for steps of six hours)."""
        B, (H, W) = len(x), self.shape
        clim = torch.tensor(np.tensordot(S, self.clim if self.motion is None else self.clim[hour], 1))
        if was is None:
            was = torch.zeros(B, self.K, H, W) if before is None else (before - clim) / self.unit
        c = torch.cat([x, was, self.fixed.expand(B, -1, -1, -1), torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, H, W)], 1)
        e = centred(torch.randn(B, self.K, H, W, generator=generator))
        z = self.nets.draw(e if self.seeds is None else sown(self.seeds, e), c, self.nets.guess(c), self.steps)
        z = z * self.unit + clim
        return z.clamp_min(0) if self.depths is None else graded(z, *self.depths)
