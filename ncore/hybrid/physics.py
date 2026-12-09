"""Learned physics on the manifold (NeuralGCM-style hybrid).

A column network shared by every mesh vertex maps the local state and forcings to tendencies of
(ζ, δ, T, q, Φ_b); horizontal context comes from *manifold diffusion* layers, h ← h + MLP([h, ℓ²Δh]),
which use the same Laplace–Beltrami operator as the dynamical core (so the network is defined on the
manifold, not on the lat-lon chart). The output layer starts at zero: before training the hybrid model
is exactly the dynamical core.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ncore.dynamics import CoreState  # noqa: F401  (also SigmaState: any StateOps dataclass)

FIELDS = ("zeta", "div", "temp", "q")


def solar_cos_zenith(unix_seconds: torch.Tensor, lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    """cos of the solar zenith angle (clipped at 0) for times [B] at points lat/lon [V] (radians)."""
    days = unix_seconds / 86400.0
    doy = torch.remainder(days - 10957.5, 365.2422)  # days since 2000-01-01 12:00, wrapped by year
    gamma = 2 * math.pi * doy / 365.2422
    decl = 0.006918 - 0.399912 * torch.cos(gamma) + 0.070257 * torch.sin(gamma) - 0.006758 * torch.cos(2 * gamma)
    utc_hours = torch.remainder(unix_seconds, 86400.0) / 3600.0
    hour_angle = (utc_hours[:, None] - 12.0) * (math.pi / 12) + lon[None, :]
    c = torch.sin(lat)[None] * torch.sin(decl)[:, None] + torch.cos(lat)[None] * torch.cos(decl)[:, None] * torch.cos(
        hour_angle
    )
    return c.clamp_min(0)


class _Block(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.norm = nn.LayerNorm(2 * h)
        self.mlp = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))

    def forward(self, h: torch.Tensor, lap: torch.Tensor) -> torch.Tensor:
        return h + self.mlp(self.norm(torch.cat([h, lap], -1)))


class ManifoldPhysics(nn.Module):
    def __init__(self, n_levels: int, hidden: int = 192, n_blocks: int = 3, n_static: int = 2, n_aux: int = 0):
        super().__init__()
        L = n_levels
        self.n_levels = L
        self.n_aux = n_aux
        # state, phib, (u,v), cosz, lat/lon/doy, statics, external features (e.g. KAI's aux channels)
        n_in = 4 * L + 1 + 2 * L + 1 + 6 + n_static + n_aux
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([_Block(hidden) for _ in range(n_blocks)])
        self.out = nn.Linear(hidden, 4 * L + 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # normalisation buffers (set by `set_statistics`)
        for f in (*FIELDS, "phib"):
            shape = (L,) if f != "phib" else (1,)
            self.register_buffer(f"{f}_mean", torch.zeros(shape))
            self.register_buffer(f"{f}_std", torch.ones(shape))
            self.register_buffer(f"{f}_tscale", torch.ones(shape))
        self.register_buffer("wind_std", torch.ones(L))
        self.register_buffer("statics", torch.zeros(0))
        self.register_buffer("initialized", torch.tensor(False))

    def set_statistics(self, stats: dict[str, torch.Tensor]) -> None:
        for k, v in stats.items():
            getattr(self, k).copy_(torch.as_tensor(v, dtype=torch.float32))
        self.initialized.fill_(True)

    def set_statics(self, statics_on_mesh: torch.Tensor) -> None:
        """[n_static, V] normalised static fields (orography, land-sea mask) on the mesh."""
        self.statics = statics_on_mesh.float()

    def forward(self, s: CoreState, model, forcings: dict | None) -> CoreState:
        ops = model.ops
        B, L, V = s.temp.shape
        feats = []
        for f in FIELDS:
            x = getattr(s, f)
            feats.append((x - getattr(self, f"{f}_mean")[:, None]) / getattr(self, f"{f}_std")[:, None])
        feats.append(((s.surface - self.phib_mean) / self.phib_std)[:, None])  # Φ_b or ln pₛ
        psi, chi = model.core.streamfunctions(s)
        u, v = ops.velocity_en(psi, chi)
        feats += [u / self.wind_std[:, None], v / self.wind_std[:, None]]
        lat = torch.asin(ops.unit_xyz[:, 2].clamp(-1, 1))
        lon = torch.atan2(ops.unit_xyz[:, 1], ops.unit_xyz[:, 0])
        forcings = forcings or {}
        geo = torch.stack([torch.sin(lat), torch.cos(lat), torch.sin(lon), torch.cos(lon)], 0).expand(B, 4, V)
        if "time" in forcings:
            t = forcings["time"]
            # daily-mean states (KAI-style, mean of 00/06/12/18 UTC): average the insolation over the same times
            offs = forcings.get("cosz_offsets_h", (0.0,))
            cosz = sum(solar_cos_zenith(t.double() + 3600.0 * o, lat.double(), lon.double()) for o in offs)
            cosz = (cosz / len(offs)).float()
            doy = (2 * math.pi * torch.remainder(t.double() / 86400.0, 365.2422) / 365.2422).float()
            sd, cd = torch.sin(doy)[:, None, None].expand(B, 1, V), torch.cos(doy)[:, None, None].expand(B, 1, V)
        else:  # no absolute time (e.g. inside KAI): the solar forcing arrives through `aux` instead
            cosz = s.temp.new_zeros(B, V)
            sd = cd = s.temp.new_zeros(B, 1, V)
        feats += [cosz[:, None], geo, sd, cd]
        if self.statics.numel():
            feats.append(self.statics.expand(B, -1, V))
        if self.n_aux:
            feats.append(forcings["aux"] if "aux" in forcings else s.temp.new_zeros(B, self.n_aux, V))
        x = torch.cat(feats, 1).transpose(1, 2)  # [B, V, C]
        h = self.inp(x)
        ell2 = 1.0 / ops.lambda_max * 8  # Laplacian scaled to O(1) on the grid scale
        for blk in self.blocks:
            lap = ops.laplacian(h.transpose(1, 2)).transpose(1, 2) * ell2
            h = blk(h, lap)
        y = self.out(h).transpose(1, 2)  # [B, 4L+1, V]
        parts = {}
        for i, f in enumerate(FIELDS):
            parts[f] = y[:, i * L : (i + 1) * L] * getattr(self, f"{f}_tscale")[:, None]
        parts["phib"] = y[:, 4 * L] * self.phib_tscale
        # vorticity/divergence tendencies must integrate to zero on the closed manifold
        for f in ("zeta", "div"):
            parts[f] = parts[f] - ops.mean(parts[f])[..., None]
        return type(s)(parts["zeta"], parts["div"], parts["temp"], parts["q"], parts["phib"])
