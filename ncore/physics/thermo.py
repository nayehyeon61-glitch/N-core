"""Local available potential energy (Novak & Tailleux 2018) for the hydrostatic primitive equations.

For a parcel (θ, p) and a stable reference profile θ_r(p), the level of neutral buoyancy p_r solves θ_r(p_r) = θ
and the local APE density is the work against buoyancy from p_r to p (their eq. 10):

    E_a(θ, p) = ∫_{p_r}^{p} [α(θ, p') − α_r(p')] dp' = R ∫_{p_r}^{p} (θ − θ_r(p')) (p'/p₀)^κ dp'/p'   ≥ 0,

with thermal efficiency Y = 1 − (p_r/p)^κ = (T − T_r)/T (eq. 13): a diabatic heating rate Q creates local APE at
the rate Y Q. Unlike Lorenz's quadratic A = R/(2 p s) T'², E_a is exact at finite amplitude and positive definite,
and its column/area integral is the energy that a reversible rearrangement could release locally.
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.dynamics.primitive import KAPPA, R_DRY

__all__ = ["local_ape_density", "reference_theta", "sorted_reference_theta"]

P0 = 1.0e5
_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def reference_theta(theta: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Area-mean θ on each level ([..., L, V] → [..., L]), made strictly decreasing with p (stable)."""
    th = (theta * weights).sum(-1) / weights.sum()
    # enforce stability from the bottom up (the reference state of a sorted atmosphere is statically stable)
    th = torch.flip(torch.cummax(torch.flip(th, [-1]), -1).values, [-1])
    eps = 1e-3 * torch.arange(th.shape[-1], 0, -1, dtype=th.dtype)
    return th + eps


def sorted_reference_theta(theta: torch.Tensor, p_pa, area: torch.Tensor) -> torch.Tensor:
    """Lorenz's reference state by adiabatic rearrangement ([B, L, V] → θ_r [B, L] at the level pressures).

    Every parcel keeps its θ (and mass) and the parcels are restacked with θ increasing upward: the pressure of a
    parcel is the weight of all air with larger θ. This is the minimum of the enthalpy over all rearrangements
    that keep the mass distribution of θ — the Casimir level set of the adiabatic dynamics — so it is the bottom
    of the energy on the symplectic leaf (Abraham & Marsden 4.3; design.md §17.1), and E_a measured from it sums
    to Lorenz's APE. Level masses are Δp of the layers between the mid-points of the levels (top at 0 Pa)."""
    p = torch.as_tensor(np.asarray(p_pa, dtype=np.float64), dtype=theta.dtype)
    bnd = torch.cat([p.new_zeros(1), 0.5 * (p[1:] + p[:-1]), (1.5 * p[-1] - 0.5 * p[-2]).reshape(1)])
    dp = bnd[1:] - bnd[:-1]  # [L]
    B, L, V = theta.shape
    a = (area / area.sum()).to(theta.dtype)
    w = (dp[:, None] * a[None, :]).reshape(-1)  # pressure weight of each parcel, Σ = bottom pressure
    th = theta.reshape(B, -1)
    order = torch.argsort(th, dim=-1, descending=True)  # warmest θ on top
    th_s = th.gather(-1, order)
    pc = torch.cumsum(w[order], -1) - 0.5 * w[order]  # pressure at the parcel's centre after restacking
    # θ_r at the level pressures: interpolate θ_s(p) (θ_s decreases as p increases)
    return torch.stack([torch.as_tensor(np.interp(p.numpy(), pc[b].numpy(), th_s[b].numpy()), dtype=theta.dtype)
                        for b in range(B)])


def _interp(x, xp, fp):
    """Piecewise-linear f(x) for each batch row: xp increasing [..., L], fp [..., L], x [..., N]."""
    idx = torch.searchsorted(xp.contiguous(), x.contiguous()).clamp(1, xp.shape[-1] - 1)
    x0, x1 = xp.gather(-1, idx - 1), xp.gather(-1, idx)
    f0, f1 = fp.gather(-1, idx - 1), fp.gather(-1, idx)
    w = ((x - x0) / (x1 - x0)).clamp(0, 1)
    return f0 + w * (f1 - f0)


def local_ape_density(temp: torch.Tensor, p_pa: np.ndarray, theta_r: torch.Tensor):
    """E_a (J/kg) and Y for temperatures [B, L, V] on pressure levels p_pa (ascending, Pa) with θ_r [B, L].

    p_r is found by inverse interpolation of θ_r in ln p and clipped to the reference column; the integral uses
    12-point Gauss–Legendre quadrature in ln p."""
    p = torch.as_tensor(np.asarray(p_pa, dtype=np.float64), dtype=temp.dtype)
    lnp = torch.log(p)
    theta = temp * (P0 / p[:, None]) ** KAPPA
    B, L, V = theta.shape
    # θ_r decreases with ln p: invert on the reversed (increasing θ) arrays
    th_inc = torch.flip(theta_r, [-1])  # [B, L] increasing
    lnp_dec = torch.flip(lnp, [-1]).expand(B, L)
    th_flat = theta.reshape(B, L * V).clamp(th_inc[:, :1], th_inc[:, -1:])
    lnpr = _interp(th_flat, th_inc, lnp_dec).reshape(B, L, V)
    lnp_parcel = lnp[:, None].expand(L, V)
    # ∫_{ln p_r}^{ln p} R (θ − θ_r(p')) (p'/p₀)^κ d ln p'
    a, b = lnpr, lnp_parcel
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    tot = torch.zeros_like(theta)
    for xg, wg in zip(_GL_X, _GL_W):
        s = mid + half * float(xg)  # [B, L, V]
        thr = _interp(s.reshape(B, -1), lnp.expand(B, L), theta_r).reshape(B, L, V)
        tot = tot + float(wg) * (theta - thr) * torch.exp(KAPPA * (s - np.log(P0)))
    ea = R_DRY * half * tot
    y = 1 - torch.exp(KAPPA * (lnpr - lnp_parcel))
    return ea.clamp_min(0), y
