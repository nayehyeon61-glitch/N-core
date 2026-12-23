"""Annihilation read off the state a day arrives at (design.md §65.32).

Part of what a day of the core gets wrong goes with the forecast itself: structures that it carries on or makes and that the
atmosphere no longer has. With the forecast f_h after h hours and the analysis x its day set out from, both as anomalies from
their own yearly cycles, the errors e_h = o_h − f_h are split into

    e_h = D_h [f_h, x] + r_h,

D the least-squares map that is the same all around a latitude circle: degree by degree over all rows of the Π field, on
the fields, their eastward derivatives and both times sin φ and sin² φ (``Blocks``). The first part is annihilation: it takes from
the forecast what the atmosphere does not have. The rest goes with neither f nor x, so members that are given a random r
with the covariance of the rest have the atmosphere's own covariance: cov(f + D [f, x]) + cov r = cov o. Creation with the
size of the whole error on top of the forecast's own variance does not (degrees 21 … 30: 1.3 … 2.2 times ERA5's variance
after one day). The law of the Π field cannot do this: it reads the state at the start of the day, where the structures of a
day later are not yet where they will be.

D_h acts on what the core hands out at the hour h, and D_24 on the state that the next day sets out from.
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.stochastic.response import Banded, mode_operators


class Blocks:
    """[B, p, M] → [B, 6p, M]: the rows x, ∂_λx, μx, μ∂_λx, μ²x, μ²∂_λx (μ = sin φ) on the modes ``inv``, ``fwd``."""

    n = 6

    def __init__(self, inv, fwd, deg):
        ops = mode_operators(np.asarray(inv, np.float64), np.asarray(fwd, np.float64))
        self.mu, self.mu2, self.rot = (Banded(np.asarray(o), np.asarray(deg), reach) for o, reach in zip(ops, (1, 2, 0)))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        d = self.rot(x)
        return torch.cat([x, d, self.mu(x), self.mu(d), self.mu2(x), self.mu2(d)], 1)


def slices(deg) -> list[slice]:
    """The modes of the degrees 0 … N (they come in order of degree)."""
    deg = np.asarray(deg)
    at = [np.where(deg == n)[0] for n in range(int(deg.max()) + 1)]
    return [slice(i[0], i[-1] + 1) for i in at]


class Annihilation:
    """``tables``: "D" [4, N + 1, P, 12P] (physical units; the blocks of the forecast, then of the start), "forecast"
    [4, 3, P, V] and "start" [3, P, V] the yearly cycles (mean, cosine, sine) that the anomalies are taken from. ``pi``: the
    Π field (its modes and rows)."""

    def __init__(self, tables: dict, pi, dtype=torch.float32):
        self.pi, self.at = pi, slices(pi.deg)
        self.D, self.forecast, self.start = (torch.as_tensor(tables[k]).to(dtype) for k in ("D", "forecast", "start"))
        self.blocks = Blocks(pi.inv, pi.fwd, pi.deg)
        if tuple(self.D.shape[1:]) != (len(self.at), pi.P, 2 * Blocks.n * pi.P):
            raise ValueError("annihilation fitted for other degrees or rows than this Π field has")

    def modes(self, x: torch.Tensor, cycle: torch.Tensor, doy) -> torch.Tensor:
        return (x - self.pi.seasonal(cycle.to(x), doy)) @ self.pi.fwd.to(x)

    def __call__(self, states: list[torch.Tensor], start: torch.Tensor, doy) -> list[torch.Tensor]:
        """``states``: the rows [B, P, V] of what the day hands out at its hours, ``start``: of what it set out from →
        what is to be added to each."""
        dtype = states[0].dtype
        x = self.blocks(self.modes(start, self.start, doy).float())
        out = []
        for h, s in enumerate(states):
            c = torch.cat([self.blocks(self.modes(s, self.forecast[h], doy).float()), x], 1)  # [B, 12P, M]
            y = torch.zeros(len(c), self.pi.P, c.shape[-1])
            for n, m in enumerate(self.at):
                y[..., m] = self.D[h, n] @ c[..., m]
            out.append(y.to(dtype) @ self.pi.inv.to(dtype))
        return out
