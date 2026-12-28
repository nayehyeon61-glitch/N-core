"""What a day of the equations leaves undone, as far as a law in closed form can tell it (design.md §65.75).

    need(k) = truth(k + 24 h) − core(x(k))  =  bias(k)  +  Σ_n A_n [f', x', e'](n)  +  rest

``bias``: what the core lacks at every point for the hour and the time of the year, the standing part. ``A_n``: the annihilation. Two states that
are close part exponentially (Lyapunov); at every scale the arrival f' therefore holds structures that nature does not have there any more, and
how much of them, of the start's x' and of what was lacking the day before (e') has to go is one matrix over all variables and levels for every
degree n, the least-squares law of many years. It knows no place on the sphere, so what is left is panel 1's, and it can be read: ``decay``.

``Seeds``: the counterpart. What panel 1 cannot say is created anew, and the creation begins from a normal law with the covariance that the
rest has between all variables and levels at every degree (a day's rest is no white noise: it is in geostrophic balance, deep in the
vertical, and mostly larger than the grid)."""

from __future__ import annotations


import torch
from torch import nn

from ncore.plus.sphere import Harmonics
from ncore.plus.store import C, H, W, Climate, Feed, Store, Units, at, group, in_turn, year_waves
from ncore.stochastic.downscale import EARTH

DAY = 4  # six-hour steps
U, V = group("u"), group("v")
SCALARS = [c for c in range(C) if not U.start <= c < V.stop]


class Coefficients(nn.Module):
    """67 maps ⇄ their harmonics [..., C, m, n], the winds as the rotational and the divergent wind (their amplitudes, in m/s)."""

    def __init__(self, sphere: Harmonics):
        super().__init__()
        self.sphere = sphere
        n = sphere.degree
        self.register_buffer("per", torch.where(n > 0, EARTH / (n * (n + 1)).clamp_min(1).sqrt(), 0.0), persistent=False)
        self.register_buffer("back", (n * (n + 1)).sqrt() / EARTH, persistent=False)
        self.register_buffer("scalars", torch.as_tensor(SCALARS), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        some = self.sphere.coef(x[..., self.scalars, :, :])
        out = some.new_zeros(*x.shape[:-2], *some.shape[-2:])
        out[..., self.scalars, :, :] = some
        zeta, div = self.sphere.vortdiv(x[..., U, :, :], x[..., V, :, :])
        out[..., U, :, :], out[..., V, :, :] = zeta * self.per, div * self.per
        return out

    def grid(self, c: torch.Tensor) -> torch.Tensor:
        some = self.sphere.grid(c[..., self.scalars, :, :])
        out = some.new_empty(*c.shape[:-2], *some.shape[-2:])
        out[..., self.scalars, :, :] = some
        out[..., U, :, :], out[..., V, :, :] = self.sphere.wind(c[..., U, :, :] * self.back, c[..., V, :, :] * self.back)
        return out


def by_degree(c: torch.Tensor) -> torch.Tensor:
    """[B, P, m, n] complex → [n, P, B · m · 2]: all that the variables show at one degree side by side."""
    r = torch.view_as_real(c)
    return r.permute(3, 1, 0, 2, 4).flatten(2)


def through(A: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Σ_j A[n, i, j] c[b, j, m, n]."""
    B, _, m, n = c.shape
    y = torch.bmm(A, by_degree(c)).view(n, A.shape[1], B, m, 2)
    return torch.view_as_complex(y.permute(2, 1, 3, 0, 4).contiguous())


def same_for_winds(unit: torch.Tensor) -> torch.Tensor:
    """[C]: one unit for u and v of a level, so that their rotation and divergence stay what they are."""
    unit = unit.clone()
    both = ((unit[U] ** 2 + unit[V] ** 2) / 2).sqrt()
    unit[U] = unit[V] = both
    return unit


class Closure(nn.Module):
    """``known(k, x, f, before)``: bias + annihilation, all in physical units. ``rest_unit`` [C, H, 1]: the rms of what it leaves at every
    latitude; ``change`` [C, 1, 1]: that of a day's change."""

    def __init__(self, units: Units, climate: Climate, coefficients: Coefficients, file: str | None = None):
        super().__init__()
        self.climate, self.coefficients = climate, coefficients
        self.register_buffer("unit", same_for_winds(units.unit[:, 0, 0])[:, None, None], persistent=False)
        self.register_buffer("need_unit", same_for_winds(units.need_unit[:, 0, 0])[:, None, None], persistent=False)
        n = coefficients.sphere.top + 1
        for name, shape in (("bias", (4, 5, C, H, W)), ("A", (n, C, 3 * C)), ("rest_unit", (C, H, 1)), ("change", (C, 1, 1))):
            self.register_buffer(name, torch.zeros(shape), persistent=True)
        if file is not None:
            got = torch.load(file, map_location="cpu", weights_only=True)
            self.load_state_dict(got["state"], strict=False)
            self.about = got["about"]

    def bias_of(self, k: torch.Tensor) -> torch.Tensor:
        g = year_waves(k.to(self.bias.device), 2)
        return torch.stack([torch.einsum("w,wchd->chd", g[i], self.bias[int(h)]) for i, h in enumerate((k % 4).tolist())])

    def told(self, k, x, f, before) -> torch.Tensor:
        """[B, 3 C, m, n]: what the annihilation reads."""
        parts = ((f - self.climate(k + DAY)) / self.unit, (x - self.climate(k)) / self.unit, (before - self.bias_of(k - DAY)) / self.need_unit)
        return torch.cat([self.coefficients(p) for p in parts], 1)

    @torch.no_grad()
    def known(self, k, x, f, before) -> torch.Tensor:
        return self.bias_of(k) + self.coefficients.grid(through(self.A, self.told(k, x, f, before))) * self.need_unit

    def decay(self, name: str) -> torch.Tensor:
        """[n]: the share of the arrival's own departure in one variable that is taken away at every degree."""
        c = at(name)
        return -(self.A[:, c, c] * self.need_unit[c, 0, 0] / self.unit[c, 0, 0]).cpu()

    # ------------------------------------------------------------------ the fit
    @torch.no_grad()
    def fit(self, store: Store, units: Units, years, file: str, every_days: int = 2, batch: int = 16, workers: int = 8, ridge: float = 1e-4, doubt: float = 4.0, log=print) -> None:
        dev = self.bias.device
        ks = lessons(store, years)
        ks = ks[(ks // DAY) % every_days == 0]
        parts = [("state", 0), ("state", DAY), ("need", 0), ("need", -DAY)]

        def batches(which, parts):
            for k, raw in Feed(store, parts, in_turn(which, batch), dev, workers):
                yield k, [units.state(r) if kind == "state" else units.need(r) for (kind, _), r in zip(parts, raw)]

        # the standing part
        G, B = torch.zeros(4, 5, 5, dtype=torch.float64, device=dev), torch.zeros_like(self.bias)
        for k, (need,) in batches(ks, [("need", 0)]):
            g = year_waves(k.to(dev), 2)
            for h in range(4):
                sel = (k % 4 == h).to(dev)
                G[h] += (g[sel].T @ g[sel]).double()
                B[h] += torch.einsum("bw,bchd->wchd", g[sel], need[sel])
        hold = 1e-2 * G[:, 0, 0].clamp_min(1)[:, None, None] * torch.eye(5, dtype=torch.float64, device=dev)
        hold[:, 0, 0] = 1e-9
        self.bias.copy_(torch.linalg.solve(G + hold, B.double().flatten(2)).view_as(B))
        log(f"bias from {len(ks)} times")
        # the annihilation: normal equations of every degree
        n, P = self.A.shape[0], 3 * C
        GP, GT = torch.zeros(n, P, P, dtype=torch.float64, device=dev), torch.zeros(n, P, C, dtype=torch.float64, device=dev)
        for k, (x, y, need, before) in batches(ks, parts):
            p = by_degree(self.told(k, x, y - need, before))
            t = by_degree(self.coefficients((need - self.bias_of(k)) / self.need_unit))
            GP += torch.bmm(p, p.transpose(1, 2)).double()
            GT += torch.bmm(p, t.transpose(1, 2)).double()
        free = torch.arange(n, dtype=torch.float64, device=dev) * 2 + 1
        size = GP.diagonal(dim1=1, dim2=2)
        size = size.clamp_min(1e-12 * size.amax(1, keepdim=True).clamp_min(1e-30))
        s = size.rsqrt()  # correlations, so that one ridge serves all variables
        shrink = ridge + doubt * P / (max(len(ks) / DAY, 1) * free)  # the fewer the independent cases the closer to nothing
        K = GP * s[:, :, None] * s[:, None] + shrink[:, None, None] * torch.eye(P, dtype=torch.float64, device=dev)
        self.A.copy_((torch.linalg.solve(K, GT * s[:, :, None]) * s[:, :, None]).transpose(1, 2))
        # what it leaves
        some = ks[torch.linspace(0, len(ks) - 1, min(len(ks), 1024)).round().long().unique().numpy()]
        total = [torch.zeros(C, H, device=dev, dtype=torch.float64) for _ in range(3)]
        for k, (x, y, need, before) in batches(some, parts):
            rest = need - self.known(k, x, y - need, before)
            for s, v in zip(total, (rest, need, y - x)):
                s += v.square().mean(-1).double().sum(0)
        rest, need, change = (s / len(some) for s in total)
        smooth = nn.functional.avg_pool1d(nn.functional.pad(rest[None], (3, 3), mode="replicate"), 7, 1)[0]
        self.rest_unit.copy_(smooth.sqrt()[:, :, None])
        area = self.coefficients.sphere.area.double()
        mean = lambda v: (v * area).sum(1)  # noqa: E731
        self.change.copy_(mean(change).sqrt()[:, None, None])
        share = {name: float(1 - mean(rest)[at(name)] / mean(need)[at(name)]) for name in ("z500", "t850", "u250", "q700", "sp", "t2m")}
        log("share of the need's square that bias and annihilation know: " + ", ".join(f"{a} {b:.2f}" for a, b in share.items()))
        self.about = {"times": int(len(ks)), "known": share}
        torch.save({"state": {q: v.cpu() for q, v in self.state_dict().items() if q in ("bias", "A", "rest_unit", "change")}, "about": self.about}, file)


def lessons(store: Store, years):
    """The times of the years from which a day can be learnt: the core has gone from them (so the day after is there) and from the day before."""
    import numpy as np

    ks = store.have("need", years)
    before = store.have("need", sorted({y - 1 for y in years} | set(years)))
    return ks[np.isin(ks - DAY, before)]


class Seeds(nn.Module):
    """The normal law from which the creation begins: ``draw`` → [B, C, H, W] with the covariance of the rest in its own units between all
    variables and levels at every degree, the same all over the sphere."""

    def __init__(self, coefficients: Coefficients, file: str | None = None):
        super().__init__()
        self.coefficients = coefficients
        n = coefficients.sphere.top + 1
        self.register_buffer("L", torch.zeros(n, C, C))
        if file is not None:
            self.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=False)

    def draw(self, B: int, generator: torch.Generator | None = None) -> torch.Tensor:
        e = self.coefficients.sphere.draw(B, C, generator=generator)
        return self.coefficients.grid(through(self.L, e))

    def begin(self):
        """Gathers: ``add`` every batch of the rest, then ``end``."""
        self.G, self.count = torch.zeros_like(self.L, dtype=torch.float64), 0

    def add(self, r: torch.Tensor):
        c = by_degree(self.coefficients(r))
        self.G += torch.bmm(c, c.transpose(1, 2)).double()
        self.count += len(r)

    def end(self, file: str | None = None, ridge: float = 1e-3, doubt: float = 2.0):
        n = torch.arange(len(self.G), dtype=torch.float64, device=self.G.device)
        S = self.G / self.count / (2 * n + 1)[:, None, None]  # of one coefficient; cosines and sines of every order
        size = S.diagonal(dim1=1, dim2=2).clamp_min(1e-14)
        s = size.sqrt()
        R = S / (s[:, :, None] * s[:, None])
        eye = torch.eye(C, dtype=torch.float64, device=S.device)
        few = doubt * C / (self.count * (2 * n + 1))
        a = (ridge + few / (1 + few))[:, None, None]
        L = torch.linalg.cholesky((1 - a) * R + a * eye) * s[:, :, None]
        self.L.copy_(L)
        del self.G
        if file is not None:
            torch.save({"L": self.L.cpu()}, file)


def rms(d: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
    """[..., H, W] → [...]: the root of the mean square over the sphere."""
    return (d.square().mean(-1) * area).sum(-1).sqrt()


__all__ = ["DAY", "Closure", "Coefficients", "Seeds", "by_degree", "lessons", "rms", "same_for_winds", "through"]
