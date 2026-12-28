"""One day of the core on the 1.5° grid: x(t) → what the equations alone make of it by t + 24 h (design.md §65.75).

The core is that of world w16 (13 σ layers, both manifolds carrying variables, §38–41, with the mendings of §65.66: the kinetic energy of
the corners, the steps split by what the wind carries through a cell, the dry adjustment above the boundary layer), without the Π field:
in the + version annihilation and creation act at the day's end, on the grid (``closure``). It holds no dense matrix
(``ManifoldOperators(dense=False)``, ``ncore.dynamics.helmholtz``), so mesh level 5 (240 km) and 6 (120 km) differ only in time.

Only the increment comes back from the mesh, x + R[diag(s(24 h)) − diag(s(0))]: what the mesh cannot hold stays as it was at the start
and is panel 1's to move. The day begins from a balanced state, and what the balance took from the start stays in x."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from ncore.dynamics.sigma_dual import BlowUp, SigmaDualCore
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.model.riemann_gcm import RiemannianGCM
from ncore.physics import ColumnPhysics
from ncore.plus.sphere import GridMesh, Harmonics
from ncore.plus.store import LEVELS, H, W, at, group

DUAL = {"scalar_order": 4, "pv_order": 4, "cfl_max": 1.2, "cfl_total": 1.5, "ke_corners": -0.37}
COLUMN = {"bl_scalars": False, "convection": False, "condensation": False, "radiation": False, "newtonian": True,
          "newtonian_ref": "climatology", "oro_blocking": 2.0, "oro_gwd": 2.0, "dry_adjustment": True, "dry_adjustment_above": 0.95}
TOP = {3: 16, 4: 30, 5: 63, 6: 119}  # the degree up to which a mesh of this level is told of the grid's fields
STEPS = {3: 16, 4: 32, 5: 64, 6: 128}  # a day; more where the wind asks for it


class CoreDay(nn.Module):
    input_remap, dual_variables = "face", True
    _encode_sigma = RiemannianGCM._encode_sigma  # the way in and out is that of the coarse core, with the maps of ``GridMesh``
    _diagnose_sigma = RiemannianGCM._diagnose_sigma
    _ln_layer_pressure = RiemannianGCM._ln_layer_pressure
    to_grid_increment = RiemannianGCM.to_grid_increment

    def __init__(self, fixed: dict, t_ref: np.ndarray, level: int = 5, steps: int | None = None, top: int | None = None,
                 oro_path: str = "data/orography/era5_0p25_orography.npz", cache: str | None = None, column: dict | None = None):
        """``fixed``: the store's ground ("orography" m²/s², "land"); ``t_ref`` [13]: the mean temperature of the pressure levels, about
        which the implicit part is linear. Without the file of the 0.25° heights the core runs without the drag of the mountains' detail."""
        super().__init__()
        self.level, self.steps = int(level), int(steps or STEPS[level])
        mesh = SphereMesh.icosahedral(level)
        ops = ManifoldOperators(mesh, poisson=False, dense=False)
        ops.coboundary_form = True
        self.core = None
        from ncore.manifold.trisk import DualMesh

        self.sphere = Harmonics(H, W, H - 1)
        maps = GridMesh(mesh, DualMesh(mesh), self.sphere, top or TOP[level], cache=cache)
        self.core = SigmaDualCore(ops, maps.scalar_to_mesh(torch.as_tensor(fixed["orography"])), hyperdiffusion_tau_s=3 * 3600.0,
                                  t_ref=np.interp(np.log(SIGMA_CENTRES), np.log(np.array(LEVELS) / 1000.0), np.asarray(t_ref, float)), **DUAL)
        self.core.flux_continuity = self.core.exact_harmonic = True
        self.core.cfl_split_max = 8  # strong jets ask for 2 or 3; more is a state that has gone astray
        # The anticipated potential vorticity diffuses it along the stream by ½ τ |u|². w16's hour damps the smallest vortices of level 4
        # in a jet within 20 minutes; those of level 5 it would damp in 5, faster than an explicit step can follow (a 90 m/s jet over the
        # Pacific blew up within three hours), so τ falls with the square of the cells' size and the grid scale lives as long on every level
        self.core.apvm_tau, self.core.zeta_hyper_scale = 3600.0 * 4.0 ** (4 - level), 0.5
        self.remap_in = self.remap_out = self.remap = maps
        self.register_buffer("ln_p_levels", torch.log(torch.tensor(LEVELS, dtype=torch.float32) * 100.0), persistent=False)
        self.register_buffer("ln_sigma", torch.log(self.core.sigma), persistent=False)
        opt = {**COLUMN, "oro_path": oro_path, **(column or {})}
        if not os.path.exists(oro_path):
            opt["oro_blocking"] = opt["oro_gwd"] = 0.0
        self.column = ColumnPhysics(self.core, maps.scalar_to_mesh(torch.as_tensor(fixed["land"])).clamp(0, 1), opt)

    @staticmethod
    def fields(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {**{v: x[:, group(v)] for v in "ztuvq"}, "sp": x[:, at("sp")], "t2m": x[:, at("t2m")]}

    @torch.no_grad()
    def forward(self, x: torch.Tensor, normal_t: torch.Tensor, hours: float = 24.0, on_the_way: int = 0):
        """x [B, C, H, W] in physical units, ``normal_t`` [B, 13, H, W] the climate's temperature of the date → the state ``hours`` later
        with t2m as it was; ``on_the_way`` = n: the list of the states after every n-th part of the time instead. A time that does not
        hold is gone through again with steps of a half and of a quarter; after that ``BlowUp``."""
        for finer in (1, 2, 4):
            try:
                out = self._go(x, normal_t, hours, on_the_way or 1, finer * max(1, round(self.steps * hours / 24)))
            except BlowUp:
                continue
            if all(bool(y.isfinite().all()) for y in out):
                return out if on_the_way else out[-1]
        raise BlowUp(f"{hours:.0f} hours of the core do not hold from {len(x)} states, not even with a quarter of the step")

    def _go(self, x, normal_t, hours, n, steps):
        f = self.fields(x)
        s0 = self.core.nnmi(self._encode_sigma(f))
        bc = {"ts": self.column.surface_temperature(self.remap.scalar_to_mesh(f["t2m"])),
              "t_ref_p": self.remap.scalar_to_mesh(normal_t), "ln_p": self.ln_p_levels}
        if steps % n:
            raise ValueError(f"{steps} steps do not fall into {n} parts")
        passed = []
        self.core.integrate(s0, hours * 3600.0, steps, column=lambda s, dt: self.column(s, dt, bc)[0],
                            tap=lambda k, s: passed.append(s) if k % (steps // n) == 0 else None)
        d0 = self._diagnose_sigma(s0)
        out = []
        for s in passed:
            inc = self.to_grid_increment(d0, self._diagnose_sigma(s))
            y = x.clone()
            for v in "ztuvq":
                y[:, group(v)] += inc[v]
            y[:, at("sp")] += inc["sp"]
            y[:, group("q")] = y[:, group("q")].clamp_min(0)
            out.append(y)
        return out


def _centres() -> np.ndarray:
    from ncore.dynamics.sigma import DEFAULT_BOUNDARIES

    b = np.asarray(DEFAULT_BOUNDARIES, dtype=float)
    return 0.5 * (b[1:] + b[:-1])


SIGMA_CENTRES = _centres()
