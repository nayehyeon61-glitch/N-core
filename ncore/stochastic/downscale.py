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
direction the board pulls (``guide``).

The way can be gone backwards: ``noise_of`` says which noise ε a known field was made of. That noise has a life of its own (``live``): it rides the wind as the board's
pairs do and forgets a part of itself on the way, the wind makes small scales out of the larger ones, and the rest is created anew,

    ε(t + 6 h) = G (φ_# ε(t), (1 − P) φ_# x(t)) + η,        cov η = C − G D Gᵀ,        D the covariance of what the wind has brought, C nature's,

degree by degree: what is lost and what is created keep nature's strength, the noise's own balance of creation and annihilation. So a forecast begins with the small
scales that were there, and they go on in time. (Without a flow, and without what comes from the larger scales, this is the autoregression of scales in Lagrangian
coordinates of STEPS, Bowler, Pierce & Seed 2006, doi 10.1256/qj.04.100.)"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ncore.stochastic.chain import LEAST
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


def mixed(M, a):
    """Σ_s M[n, r, s] a[b, s, m, n] of complex a and real M: the rows of every degree put together."""
    return torch.view_as_complex(torch.einsum("nrs,bsmnc->brmnc", M, torch.view_as_real(a)).contiguous())


class Sphere:
    """The harmonics up to the degree ``top`` on a grid of ``w`` longitudes whose first and last row are the poles, or lie half a row from them."""

    def __init__(self, lat, w: int, top: int = 119):
        P, h = legendre(top, lat), len(lat)
        ends = abs(abs(float(lat[0])) - 90) < 1e-6
        k, th = np.arange(0, h, 2), np.pi * (np.arange(h) + 0.5 * (not ends)) / (h - ends)  # Clenshaw–Curtis, Fejér: exact for polynomials of the degree h − 1 in sin φ
        b = np.where((k == 0) | (ends & (k == h - 1)), 0.5, 1.0) * 2 / (1.0 - k * k)
        area = np.cos(np.outer(th, k)) @ b * np.where(ends & ((np.arange(h) == 0) | (np.arange(h) == h - 1)), 0.5, 1.0)
        area /= area.sum()  # the share of the sphere of every row
        Q = np.zeros_like(P)  # least squares: products of two harmonics above the degree h − 1 are no longer summed up exactly by the areas
        for m in range(top + 1):
            p = P[m, m:] * area
            Q[m, m:] = np.linalg.solve(p @ P[m, m:].T + 1e-7 * np.eye(len(p)), p) * (1 if m == 0 else 2)
        self.area, self.w, self.top, self.lat = torch.as_tensor(area).float(), w, top, torch.as_tensor(np.asarray(lat, float)).float()
        P *= np.where(np.arange(top + 1) == 0, 1.0, 0.5)[:, None, None]  # as a real Fourier sum counts them: every m but 0 twice
        self.P, self.Q = (torch.as_tensor(np.where(np.abs(q) > 1e-20, q, 0.0)).float() for q in (P, Q))  # near the poles they fall below what a processor multiplies fast
        self.n = torch.arange(top + 1).float()

    def coef(self, f, top: int | None = None):
        """Fields […, h, w] → their coefficients […, m, n] up to ``top``, complex: a − i b of P (a cos mλ + b sin mλ)."""
        k = slice(0, min(self.top if top is None else top, self.top) + 1)
        F = torch.view_as_real(torch.fft.rfft(f.reshape(-1, *f.shape[-2:]), norm="forward")[..., k])  # [K, l, m, 2]; the two parts are summed side by side
        K, h, m = F.shape[:3]
        a = torch.bmm(F.permute(2, 0, 3, 1).reshape(m, 2 * K, h), self.Q[k, k].mT).view(m, K, 2, m)
        return torch.view_as_complex(a.permute(1, 0, 3, 2).contiguous()).view(*f.shape[:-2], m, m)

    def grid(self, a):
        """Coefficients […, m, n], up to any degree that the sphere has, → the fields […, h, w]."""
        m = a.shape[-1]
        A = torch.view_as_real(a.reshape(-1, m, m))
        F = torch.bmm(A.permute(1, 0, 3, 2).reshape(m, 2 * len(A), m), self.P[:m, :m]).view(m, len(A), 2, -1)
        return torch.fft.irfft(torch.view_as_complex(F.permute(1, 3, 0, 2).contiguous()), n=self.w, norm="forward").view(*a.shape[:-2], -1, self.w)

    def low(self, f, top: int):
        """P f: the harmonics up to ``top`` of the fields […, h, w]."""
        return self.grid(self.coef(f, top))

    def power(self, a, b=None):
        """[…, n]: the part of every degree in the mean product of two fields over the sphere, from their coefficients."""
        return (a * (a if b is None else b).conj()).real.sum(-2)

    def wind(self, zeta, top: int = 40):
        """The rotational wind u, v [B, L, h, w] (m/s) of vorticities [B, L, h, w] (1/s)."""
        n = self.n[: top + 1]
        return self.across(self.grid(self.coef(zeta, top) * torch.where(n > 0, -(EARTH**2) / (n * (n + 1)).clamp_min(1), 0.0)))

    def across(self, psi):
        """The flow along the lines of ψ […, h, w] on a grid with poles: u = −∂ψ/∂φ, v = ∂ψ/∂λ / cos φ, both by the earth's radius."""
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


def transport(sphere: Sphere, f):
    """−V · ∇q of the rows f [B, 2 L, h, w]: the vorticities of L levels in 1e-5/s without the earth's own, then what else is carried there. V is the rotational
    wind of the level; the vorticity is carried with the earth's. In units of the rows a second."""
    L = f.shape[1] // 2
    turn = 2 * 7.292 * torch.sin(torch.deg2rad(sphere.lat))[:, None]
    u, v = sphere.wind(f[:, :L] * 1e-5, sphere.top)
    south, east = sphere.across(torch.cat([f[:, :L] + turn, f[:, L:]], 1))  # −∂q/∂y, ∂q/∂x
    return v.repeat(1, 2, 1, 1) * south - u.repeat(1, 2, 1, 1) * east


def missing(sphere: Sphere, f, top: int):
    """What the harmonics up to ``top`` of the rows f gain from everything smaller: P(−V · ∇q) of the whole fields less that of their harmonics up to ``top``. This is
    the term that a core which carries only P f lacks."""
    return sphere.low(transport(sphere, f) - transport(sphere, sphere.low(f, top)), top)


def over(x, k: int = 3):
    """[…, h, w] with poles → the grid gone on over them by ``k`` rows and around by ``k`` columns."""
    h, half = x.shape[-2], x.shape[-1] // 2
    x = torch.cat([x[..., 1 : k + 1, :].flip(-2).roll(half, -1), x, x[..., h - 1 - k : h - 1, :].flip(-2).roll(half, -1)], -2)
    return torch.cat([x[..., -k:], x, x[..., :k]], -1)


def carried(lat, f, u, v, seconds: float = 21600.0, sub: int = 3):
    """φ_# f: the fields f [B, R, h, w] after ``seconds`` in the winds u, v [B, R, h, w] (m/s), read where the air comes from. A grid with poles."""
    (B, R, h, w), k = f.shape, 3
    la, lo = torch.deg2rad(lat)[:, None].expand(h, w), (2 * math.pi / w * torch.arange(w))[None].expand(h, w)
    out = torch.stack([la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()])
    east, north = torch.stack([-lo.sin(), lo.cos(), torch.zeros(h, w)]), torch.stack([-la.sin() * lo.cos(), -la.sin() * lo.sin(), la.cos()])
    V = over(((u[:, :, None] * east + v[:, :, None] * north) / EARTH).flatten(0, 1), k)  # as vectors in space they go on over the poles

    def read(x, q, mode):
        row = (torch.asin(q[:, 2].clamp(-1, 1)) - torch.deg2rad(lat[0])) / torch.deg2rad(lat[1] - lat[0]) + k
        col = torch.atan2(q[:, 1], q[:, 0]).remainder(2 * math.pi) * w / (2 * math.pi) + k
        return nn.functional.grid_sample(x, torch.stack([2 * col / (w + 2 * k - 1) - 1, 2 * row / (h + 2 * k - 1) - 1], -1), mode=mode, align_corners=True)

    q, dt = out[None].expand(B * R, -1, -1, -1), seconds / sub
    for _ in range(sub):
        half = nn.functional.normalize(q - 0.5 * dt * read(V, q, "bilinear"), dim=1)
        q = nn.functional.normalize(q - dt * read(V, half, "bilinear"), dim=1)
    return read(over(f, k).flatten(0, 1)[:, None], q, "bicubic").view(B, R, h, w)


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
        return self.sphere.grid(mixed(self.root, e))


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
        self.covariance = torch.as_tensor(np.where(np.arange(len(ck["power"]))[:, None, None] > self.top, ck["power"], 0.0)).double()
        self.noise = Normal(self.sphere, self.covariance)
        self.clim, self.sd, self.free = t(ck["clim"]), t(ck["sd"])[:, :, None], t(ck["free"])[:, None, None]  # [4, 3, R, h, w], [R, h, 1], [R, 1, 1]
        self.full, self.static, self.lon = t(ck["full"])[:, :, None, None], t(ck["static"]), t(ck["lon"])  # the whole fields' mean and size [2, R, 1, 1]; [S, h, w]
        self.cells = tuple(t(ck[k]) for k in ("clat", "clon"))  # of the board
        spin = torch.tensor([-1.0 if r.startswith("vo") else 1.0 for r in self.rows])  # the world mirrored at the equator: what turns, turns the other way,
        kinds = [k + (1 - 2 * (k % 2) if spin[k // 2] < 0 else 0) for k in range(2 * R)]  # its highs are lows,
        north = [-1.0 if float((s + s.flip(0)).abs().max()) < 1e-4 * float(s.abs().max()) else 1.0 for s in self.static]  # and north is where north was
        self.spin, n = spin[:, None, None], 2 * R + 6 + len(self.static) + 4
        self.order = torch.tensor([*range(n), *(n + k for k in kinds), n + 2 * R])
        self.sign = torch.tensor([*spin, *spin, 1, 1, 1, -1, -1, -1, *north, -1, -1, 1, 1, *[1] * (2 * R + 1)]).float()[:, None, None]
        self.flow = FieldFlow(R, len(self.order), **ck["net"])
        if "state" in ck:
            self.flow.load_state_dict(ck["state"])
        self.lives = {n: self.life(**k) for n, k in ck.get("lives", {}).items()}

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

    def pairs(self, z):
        """The board z [B, 3 K, H, W] (``chain.Chain``: ln(1 + depth) of the deepest pair of every kind in every cell, then where in the cell it lies, to the north and
        to the east of the centre in cells) as the chain that it is on the refined grid: [B, K, h, w], ln(1 + depth) at the points of the pairs, 0 elsewhere.
        Only pairs that a chain follows (deeper than ``LEAST``) have a place."""
        (B, n, H, W), (h, w), (la, lo) = z.shape, (len(self.sphere.lat), self.sphere.w), self.cells
        K, lat = n // 3, self.sphere.lat
        at = z[:, K:].view(B, K, 2, H, W)
        j = ((la[:, None] + at[:, :, 0] * (la[1] - la[0]) - lat[0]) / (lat[1] - lat[0])).round().long().clamp(0, h - 1)
        i = ((lo + at[:, :, 1] * (lo[1] - lo[0])) * w / 360).round().long() % w
        depth = torch.where(z[:, :K] > LEAST, z[:, :K], 0.0)
        return torch.zeros(B, K, h * w).scatter_reduce(2, (j * w + i).flatten(2), depth.flatten(2), "amax").view(B, K, h, w)

    def known(self, x, S, hour, z=None, told=None):
        """What the flow is told: the coarse state x [B, R, h, w] (departures from the climate) and the whole of it, the wind it turns with, the place, the season and the
        hour of the day there, and the ``pairs`` of the board z [B, 6 R, H, W] with a channel that says whether there is a board (``told``)."""
        B, whole = len(x), x + self.climate(S, hour)
        u, v = self.sphere.wind(whole[:, :3] * 1e-5)
        at = 2 * math.pi * (torch.as_tensor(hour).float()[:, None] / 4 + self.lon[None] / 360)
        when = torch.stack([S[:, 1:2].float().expand(-1, len(self.lon)), S[:, 2:3].float().expand(-1, len(self.lon)), at.cos(), at.sin()], 1)
        board = torch.zeros(B, 2 * len(self.rows) + 1, *x.shape[-2:]) if z is None else self.pairs(z)
        board = board if z is None else torch.cat([board, torch.ones_like(board[:, :1])], 1)
        board = board if told is None else board * told.float()[:, None, None, None]
        return torch.cat([x / self.sd, (whole - self.full[0]) / self.full[1], u / 20, v / 20, self.static[None].expand(B, -1, -1, -1), when[:, :, None].expand(-1, -1, x.shape[-2], -1),
                          board], 1)

    def start(self, B: int, generator=None):
        """(1 − P) y₀ in units of its size."""
        return self.inside(self.noise(B, generator) * self.sd)

    def sky(self, x, S, hour):
        """What rides and what carries: the whole coarse states x with the earth's own turn [B, R, h, w], and the rotational winds u, v [B, 3, h, w] of the levels."""
        whole = x + self.climate(S, hour)
        turn = 2 * 7.292 * torch.sin(torch.deg2rad(self.sphere.lat))[:, None] * (self.spin < 0)  # 1e-5/s, of the rows of vorticity
        return whole + turn, *self.sphere.wind(whole[:, :3] * 1e-5)

    def life(self, share, S, D):
        """How the noise goes on for six hours, from what was seen: ``share`` [R] of the wind that takes a row along, and by degree the products S [n, R, 2 R] of the later
        noise with what the wind has ``brought``, D [n, 2 R, 2 R] of the latter with itself."""
        S, D, n = torch.as_tensor(np.asarray(S)).double(), torch.as_tensor(np.asarray(D)).double(), (torch.arange(len(S)) > self.top)[:, None, None]
        one = torch.eye(D.shape[-1], dtype=torch.float64)
        G = torch.where(n, torch.linalg.solve(torch.where(n, D + 1e-9 * one, one), S.mT).mT, 0.0)
        e, V = torch.linalg.eigh(self.covariance - G @ D @ G.mT)  # what has to be created anew
        return dict(share=torch.as_tensor(np.asarray(share)).float()[:, None, None], keep=G.float(),
                    root=(V * e.clamp_min(0).sqrt()[:, None] / (2 * torch.arange(len(S)).double() + 1).sqrt()[:, None, None]).float())

    def brought(self, w, was, now, share):
        """The coefficients [B, 2 R, m, n] of what six hours of wind have made of the noise w [B, R, h, w] and of the coarse state; ``was``, ``now``: the ``sky`` before
        and after."""
        R, two = w.shape[1], [k % 3 for k in range(w.shape[1])]
        u, v = (0.5 * (p + q)[:, two] * share for p, q in zip(was[1:], now[1:]))
        f = carried(self.sphere.lat, torch.cat([w * self.sd * self.free, was[0]], 1), torch.cat([u, u], 1), torch.cat([v, v], 1))
        return self.sphere.coef(torch.cat([f[:, :R], f[:, R:] - now[0]], 1) / self.sd.repeat(2, 1, 1))

    def live(self, w, was, now, life: str = "noise", generator=None):
        """The noise w six hours later."""
        k = self.lives[life]
        a, (B, R) = self.brought(w, was, now, k["share"]), w.shape[:2]
        e = torch.view_as_complex(torch.randn(B, R, *a.shape[-2:], 2, generator=generator))
        e[:, :, 0] = e[:, :, 0].real + 0j
        a = mixed(k["keep"], a) + mixed(k["root"], e)
        return self.inside(self.sphere.grid(a) * self.sd)

    def way(self, w, t, c, turn=None):
        """dw/dt: the network's answer without what the core holds of it. ``turn`` [B]: it is asked in the mirrored world."""
        if turn is not None:
            w, c = w.clone(), c.clone()
            for b in turn.nonzero()[:, 0].tolist():
                w[b], c[b] = w[b].flip(-2) * self.spin, c[b][self.order].flip(-2) * self.sign
        v = self.flow(w, t, c)
        return self.inside((v if turn is None else torch.where(turn[:, None, None, None], v.flip(-2) * self.spin, v)) * self.sd * self.free)

    def told(self, x, S, hour, z=None, guide: float = 1.0):
        """v(w, t) with all that is known of the coarse states x and their boards z; ``guide`` above 1: farther in the direction in which the board pulls."""
        known = self.known(x, S, hour, z)
        none = None if z is None or guide == 1.0 else self.known(x, S, hour)

        def at(w, t: float):
            t = torch.full((len(x),), t)
            v = self.way(w, t, known)
            return v if none is None else (1 - guide) * self.way(w, t, none) + guide * v
        return at

    @torch.no_grad()
    def draw(self, x, S, hour, z=None, steps: int = 6, generator=None, guide: float = 1.0, start=None):
        """Refined fields [B, R, h, w] (departures from the climate) of the coarse states x [B, R, h, w] from the noise ``start`` (None: a new one); Heun's method."""
        at, w, h = self.told(x, S, hour, z, guide), self.start(len(x), generator) if start is None else start, 1.0 / steps
        for k in range(steps):
            a = at(w, k * h)
            w = w + 0.5 * h * (a + at(w + h * a, (k + 1) * h))
        return x + w * self.sd * self.free

    @torch.no_grad()
    def noise_of(self, y, S, hour, z=None, steps: int = 6):
        """The noise of which ``draw`` makes the refined fields y, with their own coarse states: the same way backwards."""
        at, w, h = self.told(self.low(y), S, hour, z), self.inside(y), 1.0 / steps
        for k in reversed(range(steps)):
            a = at(w, (k + 1) * h)
            w = w - 0.5 * h * (a + at(w - h * a, k * h))
        return w


class Reading:
    """The coarse state on the refined grid, read from the maps of the core: every degree of a row by a factor of its own (the core's cells are means, and its winds were
    those of a coarse grid), and the difference of the two climates. ``file``: what ``scripts/topo/downscale.py link`` keeps."""

    def __init__(self, file, sphere: Sphere):
        ck = np.load(file) if isinstance(file, str) else file
        self.sphere, self.coarse, self.n = sphere, Sphere(ck["lat"], len(ck["lon"]), 30), ck["gain"].shape[-1]
        self.gain, self.size = torch.as_tensor(ck["gain"]).float(), torch.as_tensor(ck["size"]).float()[:, None, None]
        self.offset = torch.as_tensor(ck["offset"]).to(torch.complex64)  # [4, 3, R, m, n]

    def __call__(self, maps, S, hour):
        """maps [B, R, H, W]: the rows of the Π field in units of their size, as the board's networks are told them → x [B, R, h, w] (1e-5/s, K)."""
        a = self.coarse.coef(maps * self.size)[..., : self.n, : self.n] * self.gain[:, None]
        a = a + torch.stack([torch.tensordot(s.to(a.dtype), self.offset[int(h)], 1) for s, h in zip(S, hour)])
        out = torch.zeros(*a.shape[:-2], self.sphere.top + 1, self.sphere.top + 1, dtype=a.dtype)
        out[..., : self.n, : self.n] = a
        return self.sphere.grid(out)
