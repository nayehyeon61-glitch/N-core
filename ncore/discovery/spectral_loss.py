"""Spectral losses for training through the core (design.md §62.20).

A squared error rewards a forecast whose decorrelated scales have LESS variance than the truth (the "double
penalty"): for a forecast a·x′ whose coherence with the truth is ρ, the squared error is smallest at a = ρ < 1. A
term, a transfer or a law trained through the core on a 2–3-day squared error can therefore lower its loss by
calming the flow, which is what weakness 10 measured (the error growth rate fell, the model's own error did not).

Subich, Husain, Separovic and Yang (ICML 2025, arXiv:2501.19374, eq. 4–6) split the squared error per total
wavenumber n into an amplitude part and a decorrelation part,

    MSE  = Σ_n (√P_n(x) − √P_n(y))² + 2 √(P_n(x) P_n(y)) (1 − Coh_n(x, y)),
    AMSE = Σ_n (√P_n(x) − √P_n(y))² + 2 max(P_n(x), P_n(y)) (1 − Coh_n(x, y)),

with P_n the power and Coh_n the coherence of the harmonics of degree n. In the adjusted form, lowering the
forecast's power below the truth's no longer lowers the decorrelation part, and the amplitude part asks for the
truth's power: the minimum is at a = 1 for every ρ. It has no free parameter.

The fields must be ANOMALIES from something both share. With a common component c (the climate) in x and y, the
powers are dominated by c, the amplitude part goes flat and the adjusted form falls back to the squared error of
the transients (minimum at a = ρ again): hence the annual-cycle climatology below.
"""
from __future__ import annotations

import math

import torch


def band_power(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, deg: torch.Tensor):
    """P_n(X), P_n(Y) and the cross power per (..., degree): sums of W·X², W·Y² and W·X·Y over the harmonics of
    each degree. X, Y [..., M] (real harmonic coefficients), W [..., M] broadcastable, deg [M] (long)."""
    n = int(deg.max()) + 1
    z = torch.zeros(*torch.broadcast_shapes(X.shape, W.shape)[:-1], n, dtype=X.dtype, device=X.device)
    return (z.index_add(-1, deg, (W * X * X).expand(*z.shape[:-1], -1)),
            z.index_add(-1, deg, (W * Y * Y).expand(*z.shape[:-1], -1)),
            z.index_add(-1, deg, (W * X * Y).expand(*z.shape[:-1], -1)))


def amse(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, deg: torch.Tensor, adjust: bool = True) -> torch.Tensor:
    """The adjusted squared error (sum over samples, rows and degrees) of forecast anomalies X against true
    anomalies Y in the metric W. ``adjust=False`` is the same split with the geometric mean in the decorrelation
    part, i.e. the plain weighted squared error Σ W (X − Y)²."""
    px, py, c = band_power(X, Y, W, deg)
    eps = 1e-12 * float(py.max()) + 1e-300  # keeps √ differentiable where a band is empty (degree 0 has W = 0)
    sx, sy = (px + eps).sqrt(), (py + eps).sqrt()
    coh = (c / (sx * sy)).clamp(-1.0, 1.0)
    cross = torch.maximum(px, py) if adjust else sx * sy
    return ((sx - sy).square() + 2.0 * cross * (1.0 - coh)).sum()


def amplitude_ratio(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, deg: torch.Tensor, bands: dict) -> dict:
    """√(power of X / power of Y) and the coherence by band of degree, summed over everything else: 1 = the
    forecast anomalies are as large as the true ones."""
    px, py, c = band_power(X, Y, W, deg)
    red = tuple(range(px.dim() - 1))
    px, py, c = px.sum(red), py.sum(red), c.sum(red)
    out = {}
    for b, (lo, hi) in bands.items():
        sx, sy = float(px[lo:hi + 1].sum()), float(py[lo:hi + 1].sum())
        out[b] = {"amp": round(math.sqrt(sx / max(sy, 1e-300)), 4),
                  "coh": round(float(c[lo:hi + 1].sum()) / max(math.sqrt(sx * sy), 1e-300), 4)}
    return out


def annual_basis(doy: torch.Tensor, n_harm: int = 2) -> torch.Tensor:
    """[N, 1 + 2 n_harm]: 1 and the first harmonics of the year at the 0-based days ``doy``."""
    t = 2.0 * math.pi * (torch.as_tensor(doy, dtype=torch.float64) + 0.5) / 365.25
    cols = [torch.ones_like(t)]
    for k in range(1, n_harm + 1):
        cols += [torch.cos(k * t), torch.sin(k * t)]
    return torch.stack(cols, -1)


def harmonic_climatology(fields: torch.Tensor, doy: torch.Tensor, n_harm: int = 2) -> torch.Tensor:
    """Least-squares annual cycle (mean + ``n_harm`` harmonics) of ``fields`` [N, ...] sampled on the days ``doy``
    [N]; returns the coefficients [1 + 2 n_harm, ...]."""
    A = annual_basis(doy, n_harm)
    sol = torch.linalg.lstsq(A, fields.double().reshape(fields.shape[0], -1)).solution
    return sol.reshape(A.shape[1], *fields.shape[1:])


def annual_cycle(coef: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
    """The climatology [N, ...] of the coefficients of ``harmonic_climatology`` on the days ``doy``."""
    A = annual_basis(doy, (coef.shape[0] - 1) // 2).to(coef.dtype)
    return torch.einsum("nk,k...->n...", A, coef)
