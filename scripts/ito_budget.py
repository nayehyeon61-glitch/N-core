"""Energy ledger of the Itô exchange on the adiabatic σ core (design.md §21): the float32 structure-preserving core
with its ∇⁴ terms, no fixers, no column physics, from ERA5 states and from the JW2006 baroclinic wave.

    python -I scripts/ito_budget.py --data data/era5_5p625_daily --out docs/results/ito/budget.json

Per configuration and day (means over the states):
  energy_Wm2        mean rate of the resolved total energy ∫∫(K + c_pT)dm + ∫Φₛpₛ/g since day 0
  closed_Wm2        the same for resolved + reservoir (what is left is not booked: time stepping, ∇⁴ of pₛ and q)
  K, A              kinetic energy and Lorenz's quadratic available potential energy (J/m²)
  mass, pool        relative mass change; reservoir (J/m²)
  fed_*, expected, quadratic, realised   the reservoir's ledger as mean rates (W/m²)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.dynamics.sigma import SigmaPrimitiveEquations  # noqa: E402
from ncore.stochastic.exchange import ItoEnergyExchange  # noqa: E402

CONFIGS = {
    "structure": None,
    "ito": {},
    "backscatter": {"coherent": 1.0},
    "ito_heat": {"tau_heat_h": 72.0},
    "ito_red": {"memory_h": 6.0},
    "ito_transport": {"transport_h": 3.0},
}


def run(ops32, phis32, s32, days, t_ref, substeps, seed=0):
    out = {}
    area = float(ops32.mass.double().sum())
    ops32.coboundary_form = True
    try:
        for name, kw in CONFIGS.items():
            core = SigmaPrimitiveEquations(ops32, phis32, **({} if t_ref is None else {"t_ref": t_ref}))
            core.flux_continuity = core.exact_harmonic = True
            ex = None if kw is None else ItoEnergyExchange(core, **kw)
            probe = ex or ItoEnergyExchange(core)
            if ex is not None:
                ex.generator = torch.Generator().manual_seed(seed)

            def parts(x):
                dm = probe._dm(core, x)
                k = (dm * core.ops.kinetic_energy(*core.streamfunctions(x)).double()).sum((-1, -2)) / area
                a = (dm * probe.available_energy(core, x).double()).sum((-1, -2)) / area
                return k, a

            e0, m0 = core.total_energy(s32).double(), core.total_mass(s32).double()
            k0, a0 = parts(s32)
            x, rows = s32, [{"day": 0, "K": k0.mean().item(), "A": a0.mean().item()}]
            with torch.no_grad():
                for d in range(days):
                    x = core.integrate(x, 86400.0, substeps, **({} if ex is None else {"exchange": ex}))
                    sec = 86400.0 * (d + 1)
                    de = (core.total_energy(x).double() - e0) / area
                    k, a = parts(x)
                    row = {"day": d + 1, "energy_Wm2": (de / sec).mean().item(), "K": k.mean().item(),
                           "A": a.mean().item(), "mass": ((core.total_mass(x).double() - m0) / m0).mean().item(),
                           "finite": bool(torch.isfinite(x.lnps).all())}
                    if ex is not None:
                        b = ex.budget(core, x)
                        pool0 = b.get("initial", 0.0)
                        row["closed_Wm2"] = float(((de.numpy() + b["pool"] - pool0) / sec).mean())
                        row["pool"] = float(b["pool"].mean())
                        row["pool_min_Jkg"] = float(ex.specific(core, x).min())
                        for key in ("fed_visc", "fed_ape", "expected", "quadratic", "realised", "transport_k", "heat"):
                            if key in b:
                                row[key] = float((b[key] / sec).mean())
                        for key in ("limited_steps", "transport_skipped_steps"):
                            if key in b:
                                row[key] = float(b[key].mean())
                    rows.append(row)
            out[name] = rows
            print(name, {k: (f"{v:+.4g}" if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    finally:
        ops32.coboundary_form = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--dates", nargs="+", default=["2018-01-15", "2018-04-15", "2018-07-15", "2018-10-15"])
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--substeps", type=int, default=16)
    ap.add_argument("--cases", nargs="+", default=["era5", "jw"])
    ap.add_argument("--out", default="docs/results/ito/budget.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    from state_evolution import era5_states, jw_states

    res = {}
    for case in a.cases:
        _, _, (ops32, phis32, s32, t_ref) = jw_states(a.level) if case == "jw" else era5_states(a.data, a.dates, a.level)
        print("==", case, flush=True)
        res[case] = run(ops32, phis32, s32, a.days, t_ref, a.substeps)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
