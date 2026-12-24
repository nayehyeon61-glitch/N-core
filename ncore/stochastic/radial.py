"""The radial law of the attractor (design.md §65.52): annihilation that grows with the distance from the middle.

How far out a state is, is told by its power: for every row of the state and band of degrees P = Σ a² over the modes, and its place among
nature's days of the season. On nature's days ln P comes back from outside, and the more the further out it is. A world whose tables were fitted
on single days need not come back: what the last day needed is read by the next day's annihilation, a loop that no fit of one day has seen, and
in the stratosphere it gives the largest scales more than the core loses. The further out the more so: the middle repels. ``scripts/topo/day_radial.py``
measures both drifts, nature's on its days and the world's in free forecasts, and ``Radial`` takes the difference from the end of every day,

    a → a exp(−κ/2),

with κ [per day, of ln P] read between three knots at nature's median (0), the lower end of its upper tenth and its highest day of the season. No state
goes further out than nature's highest: beyond it κ takes what is too much as well. (A learned law that comes back by construction outside of a level set: Tang
et al. 2024, arXiv 2410.00976; a forecast that is left alone up to a threshold and corrected beyond it: arXiv 2611.38793.)"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

BANDS = ((0, 0), (1, 3), (4, 8), (9, 15), (16, 30))  # the degrees whose power is told together


class Radial(nn.Module):
    """``file``: {"bands", "knots" [days of the year, P, bands, 3]: ln P of nature's median, upper tenth and highest; "rate" [P, bands, 3]: κ
    there; "mean": how much of what the day's end loses the mean of the day does}."""

    def __init__(self, file, deg, inv, fwd):
        super().__init__()
        ck = file if isinstance(file, dict) else torch.load(file, map_location="cpu", weights_only=False)
        deg, bands = np.asarray(deg), [tuple(b) for b in ck["bands"]]
        band = np.array([next((k for k, (lo, hi) in enumerate(bands) if lo <= n <= hi), -1) for n in deg])
        if (band < 0).any():
            raise ValueError(f"no band holds the degrees {sorted(set(deg[band < 0].tolist()))}")
        self.mean, self.n_bands = float(ck["mean"]), len(bands)
        self.register_buffer("band", torch.tensor(band), persistent=False)
        for name, v in (("inv", inv), ("fwd", fwd), ("knots", ck["knots"]), ("rate", ck["rate"])):
            self.register_buffer(name, torch.as_tensor(np.asarray(v)).double(), persistent=False)
        if (self.rate.diff(dim=-1) < 0).any() or (self.rate[..., 0] != 0).any() or (self.knots.diff(dim=-1) < 0).any():
            raise ValueError("the annihilation has to grow with the distance, from nothing at the median")

    def kappa(self, p: torch.Tensor, doy) -> torch.Tensor:
        """κ [B, P, bands] of the powers p [B, P, bands] on the days of the year ``doy``."""
        knots = self.knots[torch.as_tensor(doy).reshape(-1).long()].expand(len(p), -1, -1, -1)
        u, rate = p.clamp_min(1e-300).log(), self.rate.expand(len(p), -1, -1, -1)
        k = torch.zeros_like(u)
        for j in (0, 1):
            a, b = knots[..., j], knots[..., j + 1]
            t = ((u - a) / (b - a).clamp_min(1e-9)).clamp(0, 1)
            k = k + t * (rate[..., j + 1] - rate[..., j])
        return torch.maximum(k, u - knots[..., 2])  # nature's highest day is as far as it goes

    def forward(self, x: torch.Tensor, doy) -> torch.Tensor:
        """[B, 2P, V]: what the rows x [B, P, V] of the day's end, departures from their yearly cycles, and of its mean are given."""
        a = x.double() @ self.fwd
        p = a.new_zeros(*a.shape[:-1], self.n_bands).index_add_(-1, self.band, a.square())
        s = torch.expm1(-0.5 * self.kappa(p, doy))[..., self.band]
        d = (s * a) @ self.inv
        return torch.cat([d, self.mean * d], 1).to(x)
