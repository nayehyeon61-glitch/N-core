"""The US standard atmosphere (1976, to 32 km) as a reference state of the σ cores (design.md §46).

A resting atmosphere whose temperature is a function of pressure alone has no horizontal pressure-gradient force, but
in σ coordinates over steep terrain that zero is the difference of two large terms, −∇_σΦ and −RT∇ln pₛ, and the
discrete forms of the two do not cancel. Subtracting the discrete force of a reference state T_r(p) and adding its
exact value leaves the discretisation error of the departure T − T_r only:

    −∇_σΦ − RT∇ln pₛ  =  −∇[Φₛ − Φ_r(pₛ) + R H(T − T_r)] − R(T − T_r)∇ln pₛ,

with Φ_r(p) the reference geopotential of the pressure p and H the core's hydrostatic integral. Φₛ − Φ_r(pₛ) is the
height of the ground above the reference height of its own surface pressure: smooth, zero for the reference state.
The same departures are what the ∇⁴ diffusion should see: T − T_r(σpₛ) (diffusion along pressure surfaces for the
reference part) and ln pₛ − ln p_r(Φₛ) (the surface pressure above the reference pressure of the ground's height).
"""
from __future__ import annotations

import math

import torch

from ncore.dynamics.primitive import GRAVITY, R_DRY

# layers: base pressure (Pa), base height (m), base temperature (K), lapse rate (K/m, positive = cooling upwards)
_P0, _T0 = 101325.0, 288.15
_LAYERS = ((0.0, 288.15, 0.0065), (11000.0, 216.65, 0.0), (20000.0, 216.65, -0.001))


def _bases():
    out, p = [], _P0
    for k, (z, t, g) in enumerate(_LAYERS):
        out.append((p, z, t, g))
        if k + 1 < len(_LAYERS):
            z1 = _LAYERS[k + 1][0]
            if g == 0.0:
                p = p * math.exp(-GRAVITY * (z1 - z) / (R_DRY * t))
            else:
                p = p * ((t - g * (z1 - z)) / t) ** (GRAVITY / (R_DRY * g))
    return out


BASES = _bases()  # (p_b, z_b, T_b, Γ) per layer; p_b = 101325, 22632, 5475 Pa


def temperature(p: torch.Tensor) -> torch.Tensor:
    """T_r(p) (K) for p in Pa."""
    out = torch.empty_like(p)
    for k, (pb, _, tb, g) in enumerate(BASES):
        lo = BASES[k + 1][0] if k + 1 < len(BASES) else 0.0
        m = (p <= pb if k else torch.ones_like(p, dtype=torch.bool)) & (p > lo)
        out = torch.where(m, tb * (p / pb) ** (R_DRY * g / GRAVITY) if g else torch.full_like(p, tb), out)
    return out


def geopotential(p: torch.Tensor) -> torch.Tensor:
    """Φ_r(p) = g z_r(p) (m²/s²)."""
    out = torch.empty_like(p)
    for k, (pb, zb, tb, g) in enumerate(BASES):
        lo = BASES[k + 1][0] if k + 1 < len(BASES) else 0.0
        m = (p <= pb if k else torch.ones_like(p, dtype=torch.bool)) & (p > lo)
        if g:
            z = zb + tb / g * (1.0 - (p / pb) ** (R_DRY * g / GRAVITY))
        else:
            z = zb + R_DRY * tb / GRAVITY * torch.log(pb / p)
        out = torch.where(m, GRAVITY * z, out)
    return out


def log_pressure_of_geopotential(phi: torch.Tensor) -> torch.Tensor:
    """ln p_r of the geopotential Φ (inverse of ``geopotential``), for the ground (Φ below 20 km)."""
    z = phi / GRAVITY
    (p0, z0, t0, g0), (p1, z1, t1, _) = BASES[0], BASES[1]
    trop = math.log(p0) + GRAVITY / (R_DRY * g0) * torch.log(torch.clamp((t0 - g0 * (z - z0)) / t0, min=1e-6))
    strat = math.log(p1) - GRAVITY * (z - z1) / (R_DRY * t1)
    return torch.where(z < z1, trop, strat)
