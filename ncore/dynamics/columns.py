"""Continuous columns: the layer values of a σ column as one continuous function of pressure (design.md §47).

The σ core holds T at L points of every column and uses those numbers in two ways at once: as samples at the full
levels (in the pressure-gradient term R T̄ Δln pₛ and in the ∇⁴ along the σ leaves) and as the integrand of the
hydrostatic integral. Over terrain the two uses do not belong to one continuous atmosphere, and a resting stratified
atmosphere is pushed (design.md §44.2, §46.4). Here every column gets one continuous temperature T̃(ξ), ξ = ln(p/pₛ),
and every number the core needs is an integral or a value of that one function:

- y = ln T̃ is linear in ξ between the full levels (a constant lapse rate Γ is T ∝ p^(RΓ/g), straight in this plane:
  the standard troposphere, an isothermal layer and a dry adiabat are all carried exactly), with the limiter
  "median": in the interval [ξ_m, ξ_m+1] y = median(I, L, R), I = the chord, L = the line through the nodes m−1, m
  continued, R = the line through m+1, m+2 continued. Where the lapse rate changes inside the interval (the
  tropopause, an inversion top) L and R cross there and the median follows them: a profile made of two such pieces is
  reproduced exactly wherever its corner falls between the levels. "linear": the chord alone.
- above the highest full level T̃ = T_1 (an isothermal stratosphere; it is also the line "L" of the top interval, so
  a tropopause between the two highest levels is followed); below the lowest full level (down to the surface and
  under the ground) y continues the lowest interval's line, its slope d ln T/dξ held between 0 (isothermal: an
  inversion is not carried under the ground) and κ (dry adiabatic).
- Φ̃(ξ) = Φₛ + R ∫_ξ^0 T̃ dξ′, integrated exactly: on a straight piece of y, ∫ T̃ dξ = Δξ · logmean(T_a, T_b) (the
  limiter's corner is a breakpoint).

The edge operators of ``SigmaDualCore`` then take the difference of two columns AT THE SAME PRESSURE, the pressure of
the middle of the edge's path on the σ leaf (ξ_k ± ½Δln pₛ in the two columns): the line integral of the
pressure-gradient 1-form dΦ + R T d ln p along the leaf is ∫₀¹ [Φ̃₂ − Φ̃₁](p(s)) ds when T̃ is carried between the columns
along pressure surfaces, and the midpoint of the path gives it to third order (Needham, Visual Differential Geometry
and Forms, §37.1–37.2: path-independence ⇔ vanishing loop integrals; the midpoint rule of a loop's sides).
"""
from __future__ import annotations

import torch

from ncore.dynamics.primitive import KAPPA, R_DRY


def _logmean(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(b − a)/ln(b/a): the mean of T over a piece where ln T is linear. ln(b/a) = log1p(u), u = (b − a)/a, and the
    series a(1 + u/2 − u²/12) for |u| < 1e-3 (ln a − ln b loses its digits on a nearly isothermal piece)."""
    u = (b - a) / a
    small = u.abs() < 1e-3
    us = torch.where(small, torch.full_like(u, 0.5), u)
    return torch.where(small, a * (1 + u * (0.5 - u / 12)), a * us / torch.log1p(us))


def _median3(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    return a + b + c - torch.maximum(torch.maximum(a, b), c) - torch.minimum(torch.minimum(a, b), c)


class ContinuousColumns:
    """T̃ and Φ̃ of N columns. ``tv`` [..., L, N] at the full levels ``sigma`` [L] (top first), ``phis`` [N] or
    [..., N] the surface geopotential (None: the temperature alone). ``xi`` [..., L, N]: the levels' ξ = ln(p/pₛ) per
    column instead (a hybrid σ–p core, design.md §48; ``sigma`` is then ignored)."""

    def __init__(self, sigma: torch.Tensor | None, tv: torch.Tensor, phis: torch.Tensor | None, limiter: str = "median",
                 xi: torch.Tensor | None = None):
        if limiter not in ("median", "linear"):
            raise ValueError(limiter)
        self.limiter = limiter
        self.dtype = tv.dtype  # computed in float64, handed back in the caller's precision
        tv = tv.double()
        phis = None if phis is None else phis.double()
        if xi is None:
            xi = torch.log(sigma.double())[:, None]  # [L, 1], increasing toward the surface, all < 0
        xi = xi.double().expand(tv.shape).contiguous()  # [..., L, N]
        self.xi, self.L, self.tv = xi, tv.shape[-2], tv
        self.xi_t = xi.transpose(-1, -2).contiguous()  # [..., N, L] for the per-column search
        y = torch.log(tv)
        self.y = y
        d = xi[..., 1:, :] - xi[..., :-1, :]
        s = (y[..., 1:, :] - y[..., :-1, :]) / d  # [..., L−1, N] the chords' slopes (d ln T / dξ)
        # below the lowest level: the lowest chord's slope, held between isothermal and dry adiabatic
        self.b = torch.clamp(s[..., -1, :], 0.0, KAPPA)
        if limiter == "median":
            # the line through m−1, m (top interval: the isothermal stratosphere above the highest level) and the line
            # through m+1, m+2 (lowest interval: the continuation under the lowest level)
            sl = torch.cat([torch.zeros_like(s[..., :1, :]), s[..., :-1, :]], -2)
            sr = torch.cat([s[..., 1:, :], self.b.unsqueeze(-2)], -2)
        else:
            sl, sr = s, s
        t0, t1 = y[..., :-1, :], y[..., 1:, :]
        x0, x1 = xi[..., :-1, :], xi[..., 1:, :]
        den = sl - sr
        ok = den.abs() > 1e-6
        xk = torch.where(ok, (t1 - t0 + sl * x0 - sr * x1) / torch.where(ok, den, torch.ones_like(den)), x0)
        self.s, self.sl, self.sr, self.xk = s, sl, sr, xk
        # the interval integrals J_m = ∫ T̃ dξ over [ξ_m, ξ_m+1] and the nodes' Φ̃ (from the surface up)
        m = torch.arange(self.L - 1, device=tv.device).view(-1, 1).expand(s.shape)
        J = self._interval_integral(m, x0.expand(s.shape), x1.expand(s.shape))
        self.phi = None
        if phis is not None:
            h = -xi[..., -1, :]  # ξ from the lowest level down to the surface
            tl = tv[..., -1, :]
            phi_l = phis + R_DRY * h * _logmean(tl, tl * torch.exp(self.b * h))  # the lowest full level
            above = torch.flip(torch.cumsum(torch.flip(J, [-2]), -2), [-2])  # Σ_{j ≥ m} J_j
            self.phi = torch.cat([phi_l.unsqueeze(-2) + R_DRY * above, phi_l.unsqueeze(-2)], -2)  # [..., L, N]

    # --------------------------------------------------------------- one interval
    def _g(self, a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return torch.gather(a, -2, m)

    def _interval_T(self, m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """T̃ at ξ = x inside the interval m (0 … L−2), both [..., K, N]."""
        y0, y1 = self._g(self.y[..., :-1, :], m), self._g(self.y[..., 1:, :], m)
        x0, x1 = self._g(self.xi[..., :-1, :], m), self._g(self.xi[..., 1:, :], m)
        chord = y0 + self._g(self.s, m) * (x - x0)
        if self.limiter == "linear":
            return torch.exp(chord)
        return torch.exp(_median3(chord, y0 + self._g(self.sl, m) * (x - x0), y1 + self._g(self.sr, m) * (x - x1)))

    def _interval_integral(self, m: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """∫_a^b T̃ dξ inside the interval m (a ≤ b), exact: ln T̃ is linear on either side of the corner ξ*."""
        xc = torch.minimum(torch.maximum(self._g(self.xk, m), a), b)
        ta, tc, tb = self._interval_T(m, a), self._interval_T(m, xc), self._interval_T(m, b)
        return _logmean(ta, tc) * (xc - a) + _logmean(tc, tb) * (b - xc)

    # --------------------------------------------------------------- any pressure
    def _locate(self, x: torch.Tensor):
        # ξ_k ≤ x < ξ_k+1 in every column; −1 above, L−1 below the nodes
        xq = x.detach().expand(*self.xi.shape[:-2], *x.shape[-2:]).transpose(-1, -2).contiguous()
        k = torch.searchsorted(self.xi_t, xq, right=True).transpose(-1, -2) - 1
        return k, k.clamp(0, self.L - 2)

    def temperature(self, x: torch.Tensor) -> torch.Tensor:
        """T̃ at ξ = x [..., K, N] (K points per column)."""
        return self._temperature(x.double()).to(self.dtype)

    def geopotential(self, x: torch.Tensor) -> torch.Tensor:
        """Φ̃ at ξ = x [..., K, N]."""
        return self._geopotential(x.double()).to(self.dtype)

    def _temperature(self, x: torch.Tensor) -> torch.Tensor:
        k, m = self._locate(x)
        xi0, xil = self.xi[..., :1, :], self.xi[..., -1:, :]
        inside = self._interval_T(m, torch.minimum(torch.maximum(x, xi0), xil))
        low = self.tv[..., -1:, :] * torch.exp(self.b.unsqueeze(-2) * (x - xil))
        return torch.where(k < 0, self.tv[..., :1, :].expand_as(inside), torch.where(k >= self.L - 1, low, inside))

    def _geopotential(self, x: torch.Tensor) -> torch.Tensor:
        k, m = self._locate(x)
        xi0, xil = self.xi[..., :1, :], self.xi[..., -1:, :]
        xin = torch.minimum(torch.maximum(x, xi0), xil)
        inside = self._g(self.phi[..., 1:, :], m) + R_DRY * self._interval_integral(m, xin, self._g(self.xi[..., 1:, :], m))
        top = self.phi[..., :1, :] + R_DRY * self.tv[..., :1, :] * (xi0 - x)
        dx = x - xil
        tl = self.tv[..., -1:, :]
        low = self.phi[..., -1:, :] - R_DRY * dx * _logmean(tl, tl * torch.exp(self.b.unsqueeze(-2) * dx))
        return torch.where(k < 0, top, torch.where(k >= self.L - 1, low, inside))

    def xi_of_geopotential(self, phi: torch.Tensor, n_newton: int = 3) -> torch.Tensor:
        """ξ = ln(p/pₛ) at which Φ̃ = phi [..., K, N] (above or under the ground), by Newton steps from the
        isothermal guess (Φ̃ is monotone with dΦ̃/dξ = −R T̃)."""
        phi = phi.double()
        x = -(phi - self.phi[..., -1:, :]) / (R_DRY * self.tv[..., -1:, :]) + self.xi[..., -1:, :]
        for _ in range(n_newton):
            x = x + (self._geopotential(x) - phi) / (R_DRY * self._temperature(x))
        return x.to(self.dtype)
