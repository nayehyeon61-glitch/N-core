"""Equation-discovery harness (design of 2026-12-18, §03): one N-core world whose adiabatic term of the temperature
equation is ``original`` (κ T ω/p), ``masked`` (0) or a ``candidate`` G_e(X, c), integrated on the mesh with snapshots.

Everything else (grid, NNMI, column physics, sub-steps) is the same code path in all modes. The Π field and the Itô
exchange are off (experiment I)."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from ncore.forecast import CORE_E2, Forecaster
from ncore.model.riemann_gcm import daily_insolation, day_of_year

# the pure core of design.md §49 (c3: orographic drag, lid, planetary damping, hybrid σ–p dual core)
SPEC_C3 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "docs", "results", "d10loop", "specs6.json")


def world_kwargs(name: str = "c3") -> dict:
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[])
    kw.update(json.load(open(SPEC_C3))[name])
    return kw


class Harness:
    def __init__(self, data: str, world: str = "c3", substeps: int = 16):
        self.fc = Forecaster(data, {"w": "core:" + json.dumps(world_kwargs(world))}, substeps=substeps)
        self.model = self.fc.models["w"]
        self.core = self.model.core
        self.sub_h = 24.0 / self.model.n_substeps

    def set_mode(self, mode: str, fn=None):
        self.core.adiabatic_mode = mode
        self.core.adiabatic_fn = fn

    def boundary(self, x, t0):
        m = self.model
        bc = {"ts": m.column.surface_temperature(m.remap.scalar_to_mesh(x["t2m"])),
              "insolation": daily_insolation(m.mesh_lat, t0)}
        if m.t_clim_mesh is not None:
            bc["t_ref_p"] = m.t_clim_mesh[day_of_year(t0).to(m.t_clim_mesh.device)]
            bc["ln_p"] = m.ln_p_levels
        return bc

    def initial(self, dates):
        """Balanced mesh states of the ERA5 daily means of ``dates`` (NNMI with the ORIGINAL equation: all modes
        start from the same state) and their boundary conditions."""
        x0, t0 = self.fc.initial_state(dates)
        dt = self.core.dsigma.dtype
        x0 = {k: v.to(dt) for k, v in x0.items()}
        mode, fn = self.core.adiabatic_mode, self.core.adiabatic_fn
        self.set_mode("original")
        m = self.model
        with torch.no_grad():
            bc = self.boundary(x0, t0)
            s0 = m.encode(x0)
            if hasattr(self.core, "reset_partner"):
                self.core.reset_partner()
            s0 = m.balance(s0, m._diabatic_forcing(bc, None) if m.init_diabatic else None)
        self.set_mode(mode, fn)
        return s0, bc

    def run(self, s0, bc, hours=(6, 12, 24), grad: bool = False):
        """Integrate from ``s0`` and return the states at ``hours`` (multiples of the sub-step)."""
        m = self.model
        column = (lambda s, dt: m.column(s, dt, bc)[0]) if m.column is not None else None  # noqa: E731
        out, s, t = [], s0, 0.0
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            for h in hours:
                n = int(round((h - t) / self.sub_h))
                if n > 0:
                    s = self.core.integrate(s, n * self.sub_h * 3600.0, n, column=column, scheme=m.time_scheme)
                t = h
                out.append(s)
        return out

    def context(self, s):
        """(ctx, F_rest, term): the candidate's inputs at state ``s`` (T, q, ω/p, p on A's cells), the temperature
        tendency without the adiabatic term, and the current adiabatic term (explicit + implicit, all of it)."""
        cap = {}
        core = self.core
        mode, fn = core.adiabatic_mode, core.adiabatic_fn

        def spy(ctx):
            cap.update(ctx)
            return torch.zeros_like(ctx["T"])

        with torch.no_grad():
            core.adiabatic_mode, core.adiabatic_fn = "candidate", spy
            f_rest = core.tendency(s).temp
            core.adiabatic_mode, core.adiabatic_fn = mode, fn
            full = core.tendency(s).temp
        ctx = {k: cap[k] for k in ("T", "q", "omega_p", "p")}
        ctx["core"] = core
        return ctx, f_rest, full - f_rest
