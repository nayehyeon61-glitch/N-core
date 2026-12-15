"""Column interpolation between ERA5 pressure levels and terrain-following σ levels (differentiable).

Both coordinates are handled in ln p. Because p = σ·pₛ, a σ level sits at ln p = ln σ + ln pₛ, so
in every column one of the two grids is fixed (ERA5's ln P_j or the model's ln σ_k) and the other is
shifted by ln pₛ. Interpolation is linear in ln p; outside the source range the caller chooses
the extrapolation (constant, or a standard-atmosphere lapse rate for T and hydrostatic Φ).
"""

from __future__ import annotations

import torch


def interp_fixed_source(x: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor):
    """Linear interpolation along dim −2.

    x:   [..., Ls, V] values at the fixed, increasing source coordinates ``src`` [Ls];
    tgt: [..., Lt, V] target coordinates (any order). Returns (values [..., Lt, V], below, above) where
    ``below``/``above`` mark targets left of src[0] / right of src[-1] (clamped to the end values).
    """
    Ls = src.shape[0]
    t = tgt.clamp(src[0], src[-1])
    idx = torch.searchsorted(src, t.contiguous(), right=False).clamp(1, Ls - 1)
    x0 = src[idx - 1]
    x1 = src[idx]
    w = (t - x0) / (x1 - x0)
    lo = torch.gather(x, -2, idx - 1)
    hi = torch.gather(x, -2, idx)
    return lo + w * (hi - lo), tgt < src[0], tgt > src[-1]


def interp_column_source(x: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor):
    """``interp_fixed_source`` with a source coordinate per column: ``src`` [..., Ls, V] increasing along −2 (a hybrid
    core's ln p of its levels). Returns (values [..., Lt, V], tgt < src[0] (above the top level), tgt > src[-1]
    (below the lowest)), in the order of ``interp_fixed_source``."""
    Ls = src.shape[-2]
    lead = torch.broadcast_shapes(src.shape[:-2], tgt.shape[:-2], x.shape[:-2])
    src = src.expand(*lead, *src.shape[-2:])
    tgt = tgt.expand(*lead, *tgt.shape[-2:])
    x = x.expand(*lead, *x.shape[-2:])
    lo_b, hi_b = src[..., :1, :], src[..., -1:, :]
    t = torch.minimum(torch.maximum(tgt, lo_b), hi_b)
    idx = torch.searchsorted(src.transpose(-1, -2).contiguous(), t.transpose(-1, -2).contiguous(), right=False)
    idx = idx.transpose(-1, -2).clamp(1, Ls - 1)
    x0, x1 = torch.gather(src, -2, idx - 1), torch.gather(src, -2, idx)
    w = (t - x0) / (x1 - x0)
    lo, hi = torch.gather(x, -2, idx - 1), torch.gather(x, -2, idx)
    return lo + w * (hi - lo), tgt < lo_b, tgt > hi_b
