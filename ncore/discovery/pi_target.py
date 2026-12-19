"""The integral PINN's deterministic forcing as the target of equation discovery (experiment II, T equation first).

The trained Π field (law B_n + transfer h_nm, design.md §59) is what the core needs on top of its own equations to
follow ERA5 for a day. Its temperature rows, Π_T(x) in K/s on A's cells, are the residual a discovered term G_e(x, c)
should explain. Writing it as a formula moves that part of the closure from the black box into the core.
"""
from __future__ import annotations

import json

import torch

from ncore.forecast import Forecaster
from ncore.model.riemann_gcm import day_of_year
from ncore.stochastic.pifield import PiForcing

IPINN = "/mnt/project-files/ncore-ipinn"


def r0_world(pi_tables: str = f"{IPINN}/v6do_ipinn8_pi_s200.pt",
             transfer: str = f"{IPINN}/v6do_ipinn8cap_h_s200.pt") -> dict:
    """R0 = σ dual core + integral PINN ipinn8 s200 (the screen7/10 world), deterministic: Π noise 0, no Itô."""
    w = json.load(open(f"{IPINN}/v6do_world_ipinn8cap.json"))
    w.pop("energy_exchange", None)
    w.pop("warm_start", None)
    w["pi_field"] = {"tables": pi_tables, "evolution": "flow", "noise": 0.0, "members": 1, "transfer": transfer}
    return w


class PiTarget:
    def __init__(self, data: str, world: dict | None = None):
        self.fc = Forecaster(data, {"r0": "core:" + json.dumps(world or r0_world())})
        self.model = self.fc.models["r0"]
        self.core = self.model.core
        self.pi = self.core.pi

    @torch.no_grad()
    def states(self, dates):
        """Balanced mesh states of ERA5 daily means, their day of year and boundary conditions."""
        m = self.model
        x0, t0 = self.fc.initial_state(dates)
        x0 = {k: v.to(self.core.dsigma.dtype) for k, v in x0.items()}
        s = m.balance(m.encode(x0))
        return s, day_of_year(t0), x0, t0

    @torch.no_grad()
    def source_T(self, doy) -> torch.Tensor:
        """The seasonal source J(doy) part of Π_T (through the transfer, which is linear), K/s: a fixed field per day
        of year, no state in it."""
        pi = self.pi
        d = pi.apply_transfer(pi.source * pi.seasonal(pi.src, doy))
        return d[:, pi.rows["temp"]] / self.model.step_seconds

    @torch.no_grad()
    def forcing_T(self, s, doy) -> torch.Tensor:
        """Π_T [B, L, V] in K/s: the deterministic temperature forcing the core gets at state s (all sub-steps of a
        refresh use it; 'flow' evolution refreshes it at every sub-step)."""
        v = self.core.vertex_view(s) if hasattr(self.core, "vertex_view") else s
        f = PiForcing(self.pi, self.core, v, doy, self.model.step_seconds, self.model.n_substeps)
        return f.f["temp"]

    @torch.no_grad()
    def anomaly_T(self, s, doy) -> torch.Tensor:
        """T − T̄(doy): the temperature anomaly from the Π field's seasonal mean state (what its law reads)."""
        xbar = self.pi.seasonal(self.pi.xbar, doy)
        return s.temp - xbar[:, self.pi.rows["temp"]]
