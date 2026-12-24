"""The refined field itself, drawn on the board: p(y | x, z) (design.md §65.49).

감자 (12-23 14:20–14:31): what a coarse grid smears out is to be filled by a noise that is divided from what the grid holds, and the flow-matching operator
gives that noise its shape; the first layer is the channel of inference from the low resolution to the high one, the topology on that probability the second.
(12-23 13:55): the topology is the board, and flow matching works it.

y is the refined field, x what the core carries of it: its harmonics up to the degree N, x = P y. z is the board, the pairs of y. P is an orthogonal projection, so

    y = x + (1 − P) w

is a field that the coarse state cannot tell from the true one, whatever w is: 1 − P leaves of w what the core does not hold. The operator starts from

    y₀ = x + (1 − P) ε,        ε a normal field with nature's strength at every degree,

which is right at every scale and has no structure of its own, and shapes it along

    dy/dt = (1 − P) v(y, t | x, z),        v learned by flow matching on y_t = cos(πt/2) y₀ + sin(πt/2) y₁ (``refined.path``),

so the coarse state stays what it is to the last digit on the whole way. Were nature's small scales normal and unrelated to x and z, v would be 0: all that the network
learns is structure. It is also taught without the board: then the same network tells what the board adds, and the difference of its two answers says in which
direction the board pulls (``guide``)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ncore.stochastic.chain import cells
from ncore.stochastic.panel import UNet

EARTH = 6.371e6


def legendre(top: int, lat) -> np.ndarray:
    """[m, n, lat], 0 … top: the associated Legendre functions with which every harmonic P cos mλ, P sin mλ has the mean square 1 over the sphere."""
    x, s = np.sin(np.deg2rad(np.asarray(lat, float))), np.cos(np.deg2rad(np.asarray(lat, float))).clip(0)
    P = np.zeros((top + 1, top + 1, len(x)))
    P[0, 0] = 1
    for m in range(1, top + 1):
        P[m, m] = s * P[m - 1, m - 1] * math.sqrt(3 if m == 1 else (2 * m + 1) / (2 * m))
    for m in range(top + 1):
        for n in range(m + 1, top + 1):
            a = math.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
            P[m, n] = a * x * P[m, n - 1]
            if n > m + 1:
                P[m, n] -= math.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) / ((n - m) * (n + m) * (2 * n - 3))) * P[m, n - 2]
    return P


class Sphere:
    """The harmonics up to the degree ``top`` on a grid of ``w`` longitudes whose first and last row are the poles."""

    def __init__(self, lat, w: int, top: int = 119):
        P, h = legendre(top, lat), len(lat)
        k, th = np.arange(0, h - 1, 2), np.pi * np.arange(h) / (h - 1)  # Clenshaw–Curtis: exact for polynomials of the degree h − 1 in sin φ
        b = np.where((k == 0) | (k == h - 1), 0.5, 1.0) * 2 / (1.0 - k * k)
        area = np.cos(np.outer(th, k)) @ b / (h - 1) * np.where((np.arange(h) == 0) | (np.arange(h) == h - 1), 0.5, 1.0)
        area /= area.sum()  # the share of the sphere of every row
        Q = np.zeros_like(P)  # least squares: products of two harmonics above the degree h − 1 are no longer summed up exactly by the areas
        for m in range(top + 1):
            p = P[m, m:] * area
            Q[m, m:] = np.linalg.solve(p @ P[m, m:].T + 1e-7 * np.eye(len(p)), p) * (1 if m == 0 else 2)
        self.area, self.w, self.top = torch.as_tensor(area).float(), w, top
        self.P, self.Q = torch.as_tensor(P).float(), torch.as_tensor(Q).float()
        self.n = torch.arange(top + 1).float()

    def coef(self, f):
        """Fields […, h, w] → their coefficients […, m, n], complex: a − i b of P (a cos mλ + b sin mλ)."""
        F = torch.fft.rfft(f, norm="forward")[..., : self.top + 1]
        return torch.einsum("...lm,mnl->...mn", F, self.Q.to(F.dtype))

    def grid(self, a):
        F = torch.einsum("...mn,mnl->...lm", a * torch.where(torch.arange(self.top + 1) == 0, 1.0, 0.5)[:, None], self.P.to(a.dtype))
        return torch.fft.irfft(F, n=self.w, norm="forward")

    def low(self, f, top: int):
        """P f: the harmonics up to ``top`` of the fields […, h, w]."""
        k = slice(0, top + 1)
        a = torch.einsum("...lm,mnl->...mn", torch.fft.rfft(f, norm="forward")[..., k], self.Q[k, k].to(torch.complex64))
        F = torch.einsum("...mn,mnl->...lm", a * torch.where(torch.arange(top + 1) == 0, 1.0, 0.5)[:, None], self.P[k, k].to(a.dtype))
        return torch.fft.irfft(F, n=self.w, norm="forward")

    def power(self, a, b=None):
        """[…, n]: the part of every degree in the mean product of two fields over the sphere, from their coefficients."""
        return (a * (a if b is None else b).conj()).real.sum(-2)

    def wind(self, zeta, top: int = 40):
        """The rotational wind u, v [B, L, h, w] (m/s) of vorticities [B, L, h, w] (1/s)."""
        n = self.n
        psi = self.grid(self.coef(zeta) * torch.where((n > 0) & (n <= top), -(EARTH**2) / (n * (n + 1)).clamp_min(1), torch.zeros(())))
        h, w = psi.shape[-2:]
        F = torch.fft.rfft(psi)
        k = torch.arange(F.shape[-1]).float() * (torch.arange(F.shape[-1]) < w // 2)
        cos = torch.sin(math.pi * torch.arange(h) / (h - 1))[:, None]
        v = torch.fft.irfft(F * 1j * k, n=w) / (EARTH * cos.clamp_min(0.5 * float(cos[1])))
        ring = torch.cat([psi, psi[..., 1:-1, :].flip(-2).roll(w // 2, -1)], -2)
        G, r = torch.fft.rfft(ring, dim=-2), 2 * (h - 1)
        k = torch.arange(G.shape[-2]).float() * (torch.arange(G.shape[-2]) < r // 2)
        u = -torch.fft.irfft(G * 1j * k[:, None], n=r, dim=-2)[..., :h, :] / EARTH
        return u, v


class Normal:
    """Normal fields [B, R, h, w] whose degree n adds ``power`` [n, R, R] to the covariance of the rows at a point: noise that is divided by scales."""

    def __init__(self, sphere: Sphere, power):
        p = torch.as_tensor(np.asarray(power)).double()
        size = p.diagonal(dim1=1, dim2=2).clamp_min(1e-12).sqrt()
        cor = p / (size[:, :, None] * size[:, None]) + 1e-5 * torch.eye(p.shape[-1], dtype=torch.float64)
        self.sphere = sphere
        self.root = (size[:, :, None] * torch.linalg.cholesky(cor) / (2 * torch.arange(len(p)).double() + 1).sqrt()[:, None, None]).float()

    def __call__(self, B: int, generator=None):
        N, R = self.root.shape[:2]
        e = torch.view_as_complex(torch.randn(B, R, N, N, 2, generator=generator))
        e[:, :, 0] = e[:, :, 0].real + 0j
        return self.sphere.grid(torch.einsum("nrs,bsmn->brmn", self.root.to(e.dtype), e))


def patches(x):
    """[B, C, 121, 240] → [B, 4 C, 64, 120]: the grid goes on over the poles by four rows and three, then four neighbours share a cell."""
    h, half = x.shape[-2], x.shape[-1] // 2
    x = torch.cat([x[..., 1:5, :].flip(-2).roll(half, -1), x, x[..., h - 4 : h - 1, :].flip(-2).roll(half, -1)], -2)
    return nn.functional.pixel_unshuffle(x, 2)


class FieldFlow(nn.Module):
    """v(y_t, t | c, z) of the refined field in units of what is free of every row. ``n_c`` channels of what is known (``Refiner.known``)."""

    def __init__(self, R: int, n_c: int, width: int = 64, blocks: int = 1, drop: float = 0.0):
        super().__init__()
        self.net = UNet(4 * (R + n_c + 4), 4 * R, width, blocks, drop)

    def forward(self, w, t, c):
        th = 0.5 * math.pi * t
        tf = torch.stack([th.sin(), th.cos(), (2 * th).sin(), (2 * th).cos()], 1)[:, :, None, None].expand(-1, -1, *w.shape[2:])
        return nn.functional.pixel_shuffle(self.net(patches(torch.cat([w, c, tf], 1))), 2)[..., 4:-3, :]


class Refiner(nn.Module):
    """The refined field of a coarse state and its board. ``file``: what ``scripts/topo/downscale.py fit`` keeps."""

    def __init__(self, file):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False) if isinstance(file, str) else file
        t = lambda v: torch.as_tensor(np.asarray(v)).float()  # noqa: E731
        self.rows, R, self.top = ck["rows"], len(ck["rows"]), int(ck["top"])
        self.sphere = Sphere(ck["lat"], len(ck["lon"]))
        self.noise = Normal(self.sphere, np.where(np.arange(len(ck["power"]))[:, None, None] > self.top, ck["power"], 0.0))
        self.clim, self.sd, self.free = t(ck["clim"]), t(ck["sd"])[:, :, None], t(ck["free"])[:, None, None]  # [4, 3, R, h, w], [R, h, 1], [R, 1, 1]
        self.full, self.static, self.lon = t(ck["full"])[:, :, None, None], t(ck["static"]), t(ck["lon"])  # the whole fields' mean and size [2, R, 1, 1]; [S, h, w]
        cell, _, _, _ = cells(*(np.asarray(ck[k], float) for k in ("lat", "lon", "clat", "clon")))
        self.cell, self.coarse = torch.as_tensor(cell), (len(ck["clat"]), len(ck["clon"]))
        spin = torch.tensor([-1.0 if r.startswith("vo") else 1.0 for r in self.rows])  # the world mirrored at the equator: what turns, turns the other way,
        kinds = [k + (1 - 2 * (k % 2) if spin[k // 2] < 0 else 0) for k in range(2 * R)]  # its highs are lows,
        north = [-1.0 if float((s + s.flip(0)).abs().max()) < 1e-4 * float(s.abs().max()) else 1.0 for s in self.static]  # and north is where north was
        self.spin, n = spin[:, None, None], 2 * R + 6 + len(self.static) + 4
        self.order = torch.tensor([*range(n), *(n + k for k in kinds), n + 2 * R])
        self.sign = torch.tensor([*spin, *spin, 1, 1, 1, -1, -1, -1, *north, -1, -1, 1, 1, *[1] * (2 * R + 1)]).float()[:, None, None]
        self.flow = FieldFlow(R, len(self.order), **ck["net"])
        if "state" in ck:
            self.flow.load_state_dict(ck["state"])

    def climate(self, S, hour):
        """[B, R, h, w] of the seasons S [B, 3] and the hours 0 … 3 (00, 06, 12, 18 UTC)."""
        return torch.stack([torch.tensordot(s, self.clim[int(h)], 1) for s, h in zip(S.float(), hour)])

    def low(self, y):
        """P y: what the core carries of the fields y."""
        return self.sphere.low(y, self.top)

    def inside(self, y):
        """(1 − P) y in units of its size: what the core does not hold of the fields y, with one value at a pole."""
        y = y - self.low(y)
        y = torch.cat([y[..., :1, :].mean(-1, keepdim=True).expand_as(y[..., :1, :]), y[..., 1:-1, :], y[..., -1:, :].mean(-1, keepdim=True).expand_as(y[..., :1, :])], -2)
        return y / (self.sd * self.free)

    def known(self, x, S, hour, z=None, told=None):
        """What the flow is told: the coarse state x [B, R, h, w] (departures from the climate) and the whole of it, the wind it turns with, the place, the season and the
        hour of the day there, and the board z [B, 2 R, H, W] (ln(1 + depth), highs and lows of every row) with a channel that says whether there is one (``told``)."""
        B, whole = len(x), x + self.climate(S, hour)
        u, v = self.sphere.wind(whole[:, :3] * 1e-5)
        at = 2 * math.pi * (torch.as_tensor(hour).float()[:, None] / 4 + self.lon[None] / 360)
        when = torch.stack([S[:, 1:2].float().expand(-1, len(self.lon)), S[:, 2:3].float().expand(-1, len(self.lon)), at.cos(), at.sin()], 1)
        board = torch.zeros(B, 2 * len(self.rows) + 1, *self.coarse) if z is None else torch.cat([z, torch.ones_like(z[:, :1])], 1)
        board = board if told is None else board * told.float()[:, None, None, None]
        return torch.cat([x / self.sd, (whole - self.full[0]) / self.full[1], u / 20, v / 20, self.static[None].expand(B, -1, -1, -1), when[:, :, None].expand(-1, -1, x.shape[-2], -1),
                          board.flatten(2)[:, :, self.cell].view(B, -1, *x.shape[-2:])], 1)

    def start(self, B: int, generator=None):
        """(1 − P) y₀ in units of its size."""
        return self.inside(self.noise(B, generator) * self.sd)

    def way(self, w, t, c, turn=None):
        """dw/dt: the network's answer without what the core holds of it. ``turn`` [B]: it is asked in the mirrored world."""
        if turn is not None:
            at = turn[:, None, None, None]
            w, c = torch.where(at, w.flip(-2) * self.spin, w), torch.where(at, c[:, self.order].flip(-2) * self.sign, c)
        v = self.flow(w, t, c)
        return self.inside((v if turn is None else torch.where(at, v.flip(-2) * self.spin, v)) * self.sd * self.free)

    @torch.no_grad()
    def draw(self, x, S, hour, z=None, steps: int = 6, generator=None, guide: float = 1.0, start=None):
        """Refined fields [B, R, h, w] (departures from the climate) of the coarse states x [B, R, h, w]; ``guide`` above 1: farther in the direction in which the
        board pulls; Heun's method."""
        known = self.known(x, S, hour, z)
        none = None if z is None or guide == 1.0 else self.known(x, S, hour)

        def at(w, t):
            v = self.way(w, t, known)
            return v if none is None else (1 - guide) * self.way(w, t, none) + guide * v

        w, h = self.start(len(x), generator) if start is None else start, 1.0 / steps
        for k in range(steps):
            t = torch.full((len(x),), k * h)
            a = at(w, t)
            w = w + 0.5 * h * (a + at(w + h * a, t + h))
        return x + w * self.sd * self.free
