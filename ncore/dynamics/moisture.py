"""Moisture constraints: saturation specific humidity and large-scale condensation.

The learned physics is trained on one-day steps. Over a long rollout it can keep moistening the
upper tropical troposphere, where q is tiny and its normalised value is large, until q is far above
saturation and the physics network sees inputs outside its training range (the daily hybrid hit NaN at
days 9-10 this way: q at 150-300 hPa reached 10-15 x the ERA5 maximum).

`saturation_adjustment` removes the excess as large-scale condensation: the vapour above q_sat(T, p)
condenses, falls out, and its latent heat warms the air, conserving moist static energy c_p T + L q at
fixed pressure. Because q_sat grows with T, the adjusted state is found with a Newton step on
q - q_sat(T + L/c_p (q0 - q), p) = 0 (two steps reach float32 round-off).

q_sat uses Tetens' formula over liquid water at every temperature. Over ice it would be lower below 0 C,
so this is the more permissive bound: it only acts on clear supersaturation.

Above the tropopause saturation does not bind (q_sat at 50 hPa and 210 K is ~40 x the stratospheric q), and the
same runaway then moves there. The real limit in the stratosphere is the cold trap at the tropical tropopause,
which freeze-dries the air entering it. ``q_max`` stands in for it: an upper bound per level (the largest value in
the training years), applied as min(q_sat, q_max) with the same latent heating.
"""
from __future__ import annotations

import torch

from ncore.dynamics.primitive import CP_DRY

LATENT_HEAT = 2.501e6  # J/kg, vaporisation at 0 C
EPSILON = 0.622  # R_dry / R_vapour
_A, _B, _T0 = 17.27, 35.86, 273.16


def saturation_vapour_pressure(t: torch.Tensor) -> torch.Tensor:
    """Tetens over liquid water, Pa."""
    return 610.78 * torch.exp(_A * (t - _T0) / (t - _B))


def q_sat(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Saturation specific humidity (kg/kg) at temperature t (K) and pressure p (Pa)."""
    es = saturation_vapour_pressure(t)
    return EPSILON * es / (p - (1 - EPSILON) * es).clamp_min(1.0)


def saturation_adjustment(q: torch.Tensor, t: torch.Tensor, p: torch.Tensor, n_iter: int = 2,
                          q_max: torch.Tensor | None = None):
    """Condense vapour above saturation; returns (q, t) with q <= q_sat(t, p) and c_p t + L q unchanged.

    q, t broadcast against p (Pa) and ``q_max`` (optional cap, same shape as p). Points below the bound are
    returned unchanged.
    """
    lc = LATENT_HEAT / CP_DRY
    q0, t0 = q, t
    cond = torch.zeros_like(q)
    for _ in range(n_iter):
        tt = t0 + lc * cond
        qs = q_sat(tt, p)
        dqs_dt = qs * _A * (_T0 - _B) / (tt - _B) ** 2
        if q_max is not None:
            capped = qs > q_max
            qs = torch.where(capped, q_max.expand_as(qs), qs)
            dqs_dt = torch.where(capped, torch.zeros_like(dqs_dt), dqs_dt)
        # residual r(c) = q0 - c - qs(t0 + lc c); Newton step, never condensing a negative amount
        r = q0 - cond - qs
        cond = (cond + r / (1 + lc * dqs_dt)).clamp_min(0)
    cond = torch.minimum(cond, q0.clamp_min(0))
    return q0 - cond, t0 + lc * cond
