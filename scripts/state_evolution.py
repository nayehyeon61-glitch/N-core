"""State-evolution diagnostics (design.md §20): invariant budgets of the σ core, term by term, for analytic (JW2006)
and ERA5 states, the drift the time integrator adds, and the drift of the production (float32) core over days for
each structural option (assembled vs coboundary operators, advective vs mass-flux continuity, IMEX vs midpoint).

    python -I scripts/state_evolution.py --data data/era5_5p625_daily --out docs/results/structure/budget.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState  # noqa: E402
from ncore.dynamics.structure import INVARIANTS, invariant_rates, invariants, rate_scales  # noqa: E402
from ncore.manifold import ManifoldOperators, SphereMesh  # noqa: E402

UNITS = {"mass": "1/day", "energy": "W/m2", "aam": "1/day", "entropy": "W/m2/K", "tracer": "1/day"}


def jw_states(level):
    from jw_baroclinic import jw_state  # noqa: E402

    mesh = SphereMesh.icosahedral(level)
    ops32 = ManifoldOperators(mesh)
    probe = SigmaPrimitiveEquations(ops32, torch.zeros(len(mesh.lat)))
    s, phis, _ = jw_state(ops32, mesh, probe.sigma.numpy(), True)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    core = SigmaPrimitiveEquations(ops, phis.double(), hyperdiffusion_tau_s=1e30)
    s64 = SigmaState(*(x.double() for x in (s.zeta, s.div, s.temp, s.q, s.lnps)))
    return core, s64, (ops32, phis, s, None)


def era5_states(data, dates, level):
    from ncore.forecast import Forecaster

    fc = Forecaster(data, {"core": 'core:{"conservation":["mass"]}'})
    m = fc.models["core"]
    x0, _ = fc.initial_state(dates)
    with torch.no_grad():
        s = m.encode({v: x0[v] for v in ("u", "v", "t", "z", "q", "sp")})
    ops = ManifoldOperators(m.mesh, dtype=torch.float64)
    t_ref = m.core.t_ref.double().numpy()
    core = SigmaPrimitiveEquations(ops, m.core.orography.double(), hyperdiffusion_tau_s=1e30, t_ref=t_ref)
    s64 = SigmaState(*(x.double() for x in (s.zeta, s.div, s.temp, s.q, s.lnps)))
    return core, s64, (m.ops, m.core.orography, s, t_ref)


def budget(core, s, flux: bool = False):
    """Semi-discrete invariant rates per term (inviscid, adiabatic); ``flux``: mass-flux continuity (§20.2)."""
    core.nu = 0.0
    core.flux_continuity = flux
    try:
        r = invariant_rates(core, s)
        sc = rate_scales(core, s)
    finally:
        core.flux_continuity = False
    return {inv: {t: (v / sc[inv]).mean().item() for t, v in terms.items()} for inv, terms in r.items()}


# production configurations: (operators in coboundary form, mass-flux continuity + exact harmonic δ, time scheme)
CONFIGS = {
    "v4": (False, False, "imex"),
    "coboundary": (True, False, "imex"),
    "structure": (True, True, "imex"),
    "structure_midpoint": (True, True, "midpoint"),
}


def production_drift(ops32, phis32, s32, days, t_ref=None, substeps=16):
    """Invariant drift of the float32 core with its hyperdiffusion, no fixers, over ``days`` (per configuration):
    relative change of mass, tracer and AAM, and mean energy / entropy tendencies in W/m² (W/m²/K)."""
    out = {}
    area = float(ops32.integrate(torch.ones_like(s32.lnps[:1]))[0])
    for name, (cob, flux, scheme) in CONFIGS.items():
        ops32.coboundary_form = cob
        kw = {} if t_ref is None else {"t_ref": t_ref}
        core = SigmaPrimitiveEquations(ops32, phis32, **kw)
        core.flux_continuity = core.exact_harmonic = flux
        i0 = {k: v.double() for k, v in invariants(core, s32).items()}
        x = s32
        rows = []
        with torch.no_grad():
            for d in range(days):
                x = core.integrate(x, 86400.0, substeps, scheme=scheme)
                i1 = {k: v.double() for k, v in invariants(core, x).items()}
                sec = 86400.0 * (d + 1)
                rows.append({
                    "mass": ((i1["mass"] - i0["mass"]) / i0["mass"]).mean().item(),
                    "tracer": ((i1["tracer"] - i0["tracer"]) / i0["tracer"].abs().clamp_min(1e-30)).mean().item(),
                    "aam": ((i1["aam"] - i0["aam"]) / i0["aam"].abs()).mean().item(),
                    "energy_Wm2": ((i1["energy"] - i0["energy"]) / area / sec).mean().item(),
                    "entropy_Wm2K": ((i1["entropy"] - i0["entropy"]) / area / sec).mean().item(),
                    "finite": bool(torch.isfinite(x.lnps).all()),
                })
        out[name] = rows
    ops32.coboundary_form = False
    return out


def time_drift(core, s, dt_list, hours=24.0):
    """Relative change of every invariant over ``hours`` of the adiabatic inviscid float64 core with the
    structure-preserving options, per integrator and Δt (what the time discretisation adds)."""
    core.nu = 0.0
    core.ops.coboundary_form = core.flux_continuity = core.exact_harmonic = True
    i0 = invariants(core, s)
    out = {}
    for scheme in ("imex", "midpoint", "rk4"):
        for dt in dt_list:
            n = int(round(hours * 3600 / dt))
            with torch.no_grad():
                s1 = core.integrate(s, hours * 3600, n, scheme=scheme)
            i1 = invariants(core, s1)
            out[f"{scheme} dt={dt:g}s"] = {k: ((i1[k] - i0[k]) / i0[k].abs().clamp_min(1e-30)).mean().item()
                                         for k in INVARIANTS}
    core.ops.coboundary_form = core.flux_continuity = core.exact_harmonic = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--dates", nargs="+", default=["2018-01-15", "2018-04-15", "2018-07-15", "2018-10-15"])
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--dt", type=float, nargs="+", default=[5400.0, 2700.0, 1350.0])
    ap.add_argument("--days", type=int, default=10, help="length of the production-drift runs")
    ap.add_argument("--out", default="docs/results/structure/budget.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = {}
    for case, make in (("jw", lambda: jw_states(a.level)), ("era5", lambda: era5_states(a.data, a.dates, a.level))):
        core, s, (ops32, phis32, s32, t_ref) = make()
        res[case] = {"semi_discrete": budget(core, s), "semi_discrete_flux": budget(core, s, flux=True),
                     "time": time_drift(core, s, a.dt),
                     "production": production_drift(ops32, phis32, s32, a.days, t_ref)}
        print(case, "done", flush=True)
    res["units"] = UNITS
    json.dump(res, open(a.out, "w"), indent=1)
    for case, r in res.items():
        if case == "units":
            continue
        print(f"== {case}: semi-discrete rates (per term; units {UNITS})")
        for key in ("semi_discrete", "semi_discrete_flux"):
            print(f"  [{key}]")
            for inv, terms in r[key].items():
                nz = {t: f"{v:+.3g}" for t, v in terms.items() if abs(v) > 0}
                print(f"  {inv:8s}", nz)
        print(f"== {case}: 24 h drift (relative)")
        for k, v in r["time"].items():
            print(f"  {k:16s}", {i: f"{x:+.2e}" for i, x in v.items()})
        print(f"== {case}: production float32 core, {a.days} days, no fixers")
        for k, rows in r["production"].items():
            print(f"  {k:20s}", {i: f"{x:+.2e}" if isinstance(x, float) else x for i, x in rows[-1].items()})


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
