"""The integral PINN's deterministic forcing as the target of equation discovery (experiment II, T equation first).

The trained Π field (law B_n + transfer h_nm, design.md §59) is what the core needs on top of its own equations to
follow ERA5 for a day. Its temperature rows, Π_T(x) in K/s on A's cells, are the residual a discovered term G_e(x, c)
should explain. Writing it as a formula moves that part of the closure from the black box into the core.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch

from ncore.forecast import Forecaster
from ncore.model.riemann_gcm import day_of_year
from ncore.stochastic.pifield import PiForcing

IPINN = os.environ.get("NCORE_IPINN", "/mnt/project-files/ncore-ipinn")  # integral-PINN tables (ipinn8 s200)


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
        core, pi = self.core, self.pi
        self.ops = SimpleNamespace(lap_cells=core.lap_cells, dlam=lambda x: pi.rotate(core, x))  # what ctx["core"] needs

    @classmethod
    def around(cls, fc: Forecaster, model) -> "PiTarget":
        """The target around a world that already stands (e.g. an ensemble world of ``scripts/ito_exchange.py`` with
        its Itô exchange and Π noise): what an ``EquationIntegral`` needs to be attached to that world's core."""
        self = cls.__new__(cls)
        self.fc, self.model, self.core, self.pi = fc, model, model.core, model.core.pi
        core, pi = self.core, self.pi
        self.ops = SimpleNamespace(lap_cells=core.lap_cells, dlam=lambda x: pi.rotate(core, x))
        return self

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

    def gates(self) -> dict:
        """The static gates of the regimes on the core's cells (design.md §62.21): Gl the land fraction, Gt the
        tropics (``regimes.gate_fields`` with the land–sea mask of the data), built once."""
        if getattr(self, "_gates", None) is None:
            from ncore.discovery.regimes import gate_fields

            xyz = torch.as_tensor(self.core.ops.unit_xyz, dtype=torch.float64)
            lon, lat = torch.atan2(xyz[:, 1], xyz[:, 0]), torch.asin(xyz[:, 2].clamp(-1, 1))
            self._gates = gate_fields(lon.numpy(), lat.numpy(), self.fc.lsm, self.fc.lat, self.fc.lon)
        return self._gates

    def features(self, ctx: dict, doy) -> dict:
        """The candidate's inputs from the core's hook context (T, q, ω/p, p, ln pₛ, u at the current stage) and the
        day of year: Ta = T − T̄(doy), Tz = ∂T/∂ln p, Tm = layer-mass mean of Ta, Z = relative vorticity and D =
        divergence on A's cells, Pa = ln pₛ − its seasonal mean; and the static gates Gl, Gt of the regimes. The one
        definition used by the data and the core."""
        core, pi = self.core, self.pi
        T, lnps = ctx["T"], ctx["lnps"]
        xbar = pi.seasonal(pi.xbar, doy).to(T.dtype)
        Ta = T - xbar[:, pi.rows["temp"]]
        p = ctx["p"].expand_as(T)
        lnp = torch.log(p)
        Tz = torch.gradient(T, dim=-2)[0] / torch.gradient(lnp, dim=-2)[0]
        dp = core.layer_dp(torch.exp(lnps)) if core.hybrid is not None else \
            torch.exp(lnps).unsqueeze(-2) * core.dsigma[:, None]
        Tm = ((Ta * dp).sum(-2, keepdim=True) / dp.sum(-2, keepdim=True)).expand_as(Ta)
        Pa = (lnps - xbar[:, pi.rows["lnps"]][:, 0])[:, None, :].expand_as(Ta)
        return {"T": T, "q": ctx["q"], "omega_p": ctx["omega_p"], "p": p, "Ta": Ta, "Tz": Tz, "Tm": Tm,
                "Z": core.V2C(core.CURL(ctx["u"])), "D": core.DIV(ctx["u"]), "Pa": Pa, "core": self.ops, "dp": dp,
                **{k: g.to(T.dtype) for k, g in self.gates().items()}}

    @torch.no_grad()
    def context(self, s, doy) -> dict:
        """``features`` at a state (through the core's own hook, so the inputs are exactly what a candidate sees)."""
        core = self.core
        cap = {}
        mode, fn = core.adiabatic_mode, core.adiabatic_fn
        core.adiabatic_mode = "candidate"
        core.adiabatic_fn = lambda c: (cap.update(c), torch.zeros_like(c["T"]))[1]  # noqa: E731
        try:
            core.tendency(s)
        finally:
            core.adiabatic_mode, core.adiabatic_fn = mode, fn
        return self.features(cap, doy)

    @torch.no_grad()
    def anomaly_T(self, s, doy) -> torch.Tensor:
        """T − T̄(doy): the temperature anomaly from the Π field's seasonal mean state (what its law reads)."""
        xbar = self.pi.seasonal(self.pi.xbar, doy)
        return s.temp - xbar[:, self.pi.rows["temp"]]
