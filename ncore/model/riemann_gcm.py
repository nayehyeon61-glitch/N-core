"""The hybrid model: ERA5 lat-lon ⇄ manifold encoder/decoder around the Riemannian dynamical core,
plus learned physics tendencies (NeuralGCM-style), one 6-hour step at a time.

    x_t (lat-lon, ERA5 pressure levels: u, v, t, z, q)
      │ encode: remap to mesh, (u,v) → (ζ, δ) by the weak exterior derivative
      ▼
    S_t ── core: IMEX-integrate ∂S/∂t = Dyn(S) + Phys_θ(S, forcings) over 6 h ──▶ S_{t+6h}
      │ decode: (ψ,χ) = Δ⁻¹(ζ,δ), u = k×∇ψ + ∇χ, Φ hydrostatic
      ▼
    x_{t+6h} = x_t + R[ decode(S_{t+6h}) − decode(S_t) ]

Only increments are remapped back, so the smoothing of the lat-lon → mesh → lat-lon round trip
does not enter the prediction (it would otherwise dominate a 6-hour error).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ncore.dynamics import CoreState, PressurePrimitiveEquations
from ncore.dynamics.primitive import GRAVITY
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.manifold.remap import LatLonRemap

VARS = ("u", "v", "t", "z", "q")


class RiemannianGCM(nn.Module):
    def __init__(
        self,
        levels_hpa,
        lat_deg,
        lon_deg,
        mesh_level: int = 4,
        step_hours: float = 6.0,
        n_substeps: int = 8,
        t_ref=None,
        hyperdiffusion_tau_h: float = 3.0,
        physics: nn.Module | None = None,
        stochastic: bool = False,
        solver: str = "auto",
    ):
        super().__init__()
        self.mesh = SphereMesh.icosahedral(mesh_level)
        if solver == "auto":  # dense V×V operators up to level 4, sparse LU above
            solver = "dense" if mesh_level <= 4 else "sparse"
        self.ops = ManifoldOperators(self.mesh, solver=solver)
        self.core = PressurePrimitiveEquations(
            self.ops, np.asarray(levels_hpa), hyperdiffusion_tau_s=hyperdiffusion_tau_h * 3600, t_ref=t_ref
        )
        self.remap = LatLonRemap(self.mesh, np.asarray(lat_deg), np.asarray(lon_deg))
        self.step_seconds = step_hours * 3600.0
        self.n_substeps = n_substeps
        self.physics = physics
        self.levels = np.asarray(levels_hpa)
        self.noise = None
        if stochastic:
            from ncore.stochastic import StochasticForcing

            self.noise = StochasticForcing(self.core, len(self.levels))

    # ------------------------------------------------------------------ encode / decode
    def encode(self, x: dict[str, torch.Tensor]) -> CoreState:
        """x: u, v, t, z (geopotential, m²/s²), q, each [B, L, H, W] in physical units."""
        u_xyz = self.remap.vector_to_mesh(x["u"], x["v"])
        r = self.ops.unit_xyz
        u_xyz = u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r  # tangent projection
        zeta, div = self.ops.vort_div(u_xyz)
        temp = self.remap.scalar_to_mesh(x["t"])
        q = self.remap.scalar_to_mesh(x["q"])
        phib = self.remap.scalar_to_mesh(x["z"][:, -1])
        return CoreState(zeta, div, temp, q, phib)

    def diagnose(self, s: CoreState) -> dict[str, torch.Tensor]:
        psi, chi = self.core.streamfunctions(s)
        return {
            "u_xyz": self.ops.velocity_xyz(psi, chi),
            "t": s.temp,
            "q": s.q,
            "z": self.core.geopotential(s.temp, s.phib),
        }

    def to_grid_increment(self, d0: dict, d1: dict) -> dict[str, torch.Tensor]:
        du, dv = self.remap.vector_to_grid(d1["u_xyz"] - d0["u_xyz"])
        out = {"u": du, "v": dv}
        for k in ("t", "z", "q"):
            out[k] = self.remap.scalar_to_grid(d1[k] - d0[k])
        return out

    # ------------------------------------------------------------------ one step
    def forward(self, x: dict[str, torch.Tensor], forcings: dict[str, torch.Tensor] | None = None) -> dict:
        s0 = self.encode(x)
        tend = None
        if self.physics is not None:
            tend = self.physics(s0, self, forcings)
        noise = None
        if self.noise is not None and self.physics is not None:
            tscale = {f: getattr(self.physics, f"{f}_tscale") for f in ("zeta", "div", "temp", "q", "phib")}
            noise = lambda s, dt: self.noise.increment(s, dt, self.step_seconds, tscale)  # noqa: E731
        s1 = self.core.integrate(s0, self.step_seconds, self.n_substeps, forcing=tend, noise=noise)
        inc = self.to_grid_increment(self.diagnose(s0), self.diagnose(s1))
        y = {k: x[k] + inc[k] for k in VARS}
        y["q"] = y["q"].clamp_min(0)
        return y


def z_to_height(z: torch.Tensor) -> torch.Tensor:
    return z / GRAVITY
