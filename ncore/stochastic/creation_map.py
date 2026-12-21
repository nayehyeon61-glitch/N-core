"""The PH creation map of the Π field (design.md §65.12).

What the topology showed (§65.8–65.11): almost all the topological events the core misses in a day are births of
small structures (n ≥ 13), and no part of the Π law makes them. The random force of Π, y ~ N(0, Q_n), has a fitted
covariance of 50–90 % of the one-day residual there, but the core takes most of it out within the day (∇⁴, grid↔mesh):
what is left after one day is 3–5 % of the residual's variance. In the ensemble world the Itô kicks (vorticity only,
n 6–24) make up most of the z500 structures, but not the temperature ones: t850 at n 13–30 keeps 0.74–0.90 of the
ERA5 amplitude, z500 at n 21–30 0.80–0.90, and the tropics get too many z500 structures at n 13–20 late in the run.

The map: in each band b of the spontaneous creation of Π (n 13–20, n 21–30) and each field (ζ, T), the random force is
modulated by an amplitude field that depends on the conditions of the place and day,

    y_b  ←  P_b [ a_b,f(x, t) · y_b ],     a_b,f(x, t) = Σ_k w_k(|φ(x)|, s(x, t)) · exp θ_b,f,k ,

with P_b the projection onto the band (the law's own modes) and {w_k} a partition of unity subordinate to an open
cover of the condition space: overlapping intervals of |latitude| (hat functions at the nodes ``lat_nodes``) times
the two halves of the season (s = local winter-ness = cos(2π(doy − 14)/365.25)·sign φ, hats at s = −1 and +1). The
nerve of the cover is the grid graph of its nodes; θ per node is calibrated (scripts/topo/cmap_calib.py) so that the
ensemble's topological mass in the band (the persistence of its structures, by the node they sit in) is that of ERA5,
the distribution view of Louw & Ortega (arXiv:2512.15530) on topological statistics. Like SKEB (Shutts 2005, Berner et
al. 2009) the creation is band-limited and random; unlike it, its amplitude is set per condition by topology, and the
temperature part (which SKEB leaves out and the Itô kicks of this core do not make) is calibrated on its own.
"""
from __future__ import annotations

import math

import torch
from torch import nn

YEAR_DAYS = 365.25


def hat_weights(x: torch.Tensor, nodes) -> torch.Tensor:
    """[K, *x.shape]: piecewise-linear hat functions at the sorted ``nodes`` (a partition of unity on their range;
    constant beyond the ends)."""
    nodes = [float(v) for v in nodes]
    x = x.clamp(nodes[0], nodes[-1])
    w = []
    for k, c in enumerate(nodes):
        left = nodes[k - 1] if k > 0 else None
        right = nodes[k + 1] if k + 1 < len(nodes) else None
        wk = torch.zeros_like(x)
        if left is not None:
            m = (x >= left) & (x <= c)
            wk = torch.where(m, (x - left) / (c - left), wk)
        if right is not None:
            m = (x >= c) & (x <= right)
            wk = torch.where(m, (right - x) / (right - c), wk)
        if left is None:
            wk = torch.where(x <= c, torch.ones_like(x), wk)
        if right is None:
            wk = torch.where(x >= c, torch.ones_like(x), wk)
        w.append(wk)
    return torch.stack(w)


class CreationMap(nn.Module):
    """Condition-dependent amplitude of Π's spontaneous creation in the small-scale bands (see the module text).

    ``spec``: ``bands`` [[13, 20], [21, 30]], ``fields`` ["zeta", "temp"] (rows of the law; others untouched),
    ``lat_nodes`` [0, 30, 60, 90] (degrees), and the gains exp θ ≥ 0 per node: ``gains`` (nested lists
    [band][field][lat node][season node], season nodes = (summer, winter)), ``theta`` (the same as logarithms) or
    ``gain`` (one number for every node)."""

    def __init__(self, core, pi, spec: dict):
        super().__init__()
        self.bands = [tuple(int(v) for v in b) for b in spec.get("bands", [[13, 20], [21, 30]])]
        self.fields = list(spec.get("fields", ["zeta", "temp"]))
        self.lat_nodes = [float(v) for v in spec.get("lat_nodes", [0, 30, 60, 90])]
        nb, nf, nl = len(self.bands), len(self.fields), len(self.lat_nodes)
        if "gains" in spec:
            g = torch.as_tensor(spec["gains"], dtype=torch.float64)
        elif "theta" in spec:
            g = torch.exp(torch.as_tensor(spec["theta"], dtype=torch.float64))
        else:
            g = torch.full((nb, nf, nl, 2), float(spec.get("gain", 1.0)), dtype=torch.float64)
        if g.shape != (nb, nf, nl, 2) or (g < 0).any():
            raise ValueError(f"gains must be ≥ 0 of shape [bands {nb}, fields {nf}, lat nodes {nl}, 2], got {tuple(g.shape)}")
        for f in self.fields:
            if f not in pi.rows:
                raise ValueError(f"field {f!r} is not a row of the law ({list(pi.rows)})")
        dt = pi.inv.dtype
        self.register_buffer("gains", g, persistent=False)
        sinlat = core.ops.unit_xyz[:, 2].double()
        self.register_buffer("sign", torch.sign(sinlat).to(dt), persistent=False)
        self.register_buffer("w_lat", hat_weights(torch.rad2deg(torch.asin(sinlat.clamp(-1, 1))).abs(),
                                                  self.lat_nodes).to(dt), persistent=False)  # [nl, V]
        self.register_buffer("mask", torch.stack([((pi.deg >= lo) & (pi.deg <= hi)) for lo, hi in self.bands]).to(dt),
                             persistent=False)  # [nb, M]
        rowsel = torch.zeros(nf, pi.P, dtype=dt)
        for j, f in enumerate(self.fields):
            rowsel[j, pi.rows[f]] = 1
        self.register_buffer("rowsel", rowsel, persistent=False)  # [nf, P]
        self.fwd, self.inv = pi.fwd, pi.inv

    def winter(self, doy, B: int) -> torch.Tensor:
        """[B, V]: local winter-ness s = cos(2π(doy − 14)/365.25) · sign φ (+1 midwinter, −1 midsummer)."""
        d = torch.as_tensor(doy, dtype=torch.float64).reshape(-1)
        if d.numel() == 1:
            d = d.expand(B)
        if d.numel() != B:
            if B % d.numel():
                raise ValueError(f"doy of length {d.numel()} for a batch of {B}")
            d = d.repeat_interleave(B // d.numel())  # one doy per initial state, members next to each other
        c = torch.cos(2 * math.pi * (d - 14) / YEAR_DAYS).to(self.sign)
        return c[:, None] * self.sign[None]

    def amplitude(self, doy, B: int) -> torch.Tensor:
        """[B, bands, fields, V]: a_b,f(x, t)."""
        s = self.winter(doy, B)
        w_sea = torch.stack([(1 - s) / 2, (1 + s) / 2], 1)  # [B, 2, V] (summer, winter)
        g = self.gains.to(s)  # [nb, nf, nl, 2]
        return torch.einsum("bflk,lv,nkv->nbfv", g, self.w_lat, w_sea)

    def weights(self, doy, B: int) -> torch.Tensor:
        """[B, lat nodes, 2, V]: the partition of unity of the cover (for the calibration)."""
        s = self.winter(doy, B)
        w_sea = torch.stack([(1 - s) / 2, (1 + s) / 2], 1)
        return self.w_lat[None, :, None] * w_sea[:, None]

    def apply(self, y: torch.Tensor, doy) -> torch.Tensor:
        """y [B, P, V] (the random force on the vertices) → y with its band parts modulated and projected back."""
        B = y.shape[0]
        a = self.amplitude(doy, B).to(y)  # [B, nb, nf, V]
        out = y
        cy = y @ self.fwd  # [B, P, M]
        for i in range(len(self.bands)):
            yb = (cy * self.mask[i]) @ self.inv  # the band part on the vertices
            fac = 1 + torch.einsum("fp,bfv->bpv", self.rowsel, a[:, i] - 1)  # rows outside the fields: 1
            out = out - yb + ((yb * fac) @ self.fwd * self.mask[i]) @ self.inv
        return out

    def export(self) -> dict:
        return {"bands": [list(b) for b in self.bands], "fields": self.fields, "lat_nodes": self.lat_nodes,
                "gains": self.gains.tolist()}
