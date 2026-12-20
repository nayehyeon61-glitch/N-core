"""Experiment II in the core: does a discovered T term carry the forecast value of the integral PINN's T law?

Deterministic forecasts (Π noise 0, no Itô) from 2018 ERA5 daily means, scored against ERA5:
  R0     the full core: dynamics + Π (law and source, all fields)
  Rm     Π without its temperature LAW: Π writes ζ and ln pₛ, the temperature gets only Π's seasonal source J_T(doy)
  R2:x   Rm + the formula x in the temperature equation (Π's ζ, ln pₛ parts as in R0, nothing retrained)
recovery = (Rm − R2) / (Rm − R0): the share of what Π's T law adds that the formula adds.

    python -I scripts/discovery/exp2_core.py --formula "NAME=EXPR" ... --out runs/discovery/exp2_core.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ncore.discovery import grammar as G
from ncore.discovery.pi_target import PiTarget
from ncore.dynamics.primitive import KAPPA
from ncore.model.riemann_gcm import day_of_year

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--data-file", default="runs/discovery/pi_data.pt")
ap.add_argument("--formula", nargs="*", default=[], help="NAME=EXPR (nested call form); coefficients fitted to Π_T law")
ap.add_argument("--year", type=int, default=2018)
ap.add_argument("--n-ics", type=int, default=12)
ap.add_argument("--days", type=int, default=3)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--out", default="runs/discovery/exp2_core.json")
ap.add_argument("--scales", type=float, nargs="*", default=[],
                help="a posteriori step: also pick one overall scale α of each formula from these values by the 3-day "
                     "z500 RMSE on --tune-year ICs (2018 is only scored)")
ap.add_argument("--tune-year", type=int, default=2017)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
t_start = time.time()

# coefficients: fitted on the 2016 states of the data file (the same fit as the search)
D = torch.load(a.data_file, weights_only=False)
op = G.LapOp(D["lap"], D.get("dlam"))
CTX = [{**{k: b[k] for k in G.STATE}, "core": op} for b in D["train"]]
Y = [b["y_law"] for b in D["train"]]
W = [b["w"] for b in D["train"]]
formulas = {}
for spec in a.formula:
    name, _, expr = spec.partition("=")
    node = G.parse(G.from_text(expr))
    c, loss = G.fit_coefficients(node, CTX, Y, W)
    formulas[name] = (node, c)
    print(f"{name}: {expr} fitted, explained (2016) {1 - loss:.3f}", flush=True)
del D, CTX, Y, W

P = PiTarget(a.data)
fc, model, core, pi = P.fc, P.model, P.core, P.pi
L, lev = fc.L, list(fc.levels)
ch = {"z500": 3 * L + lev.index(500), "t850": 2 * L + lev.index(850), "t500": 2 * L + lev.index(500)}
w_lat = np.cos(np.deg2rad(fc.lat))[:, None]
w_lat = w_lat / w_lat.mean()
STATE = {"doy": None}


def hook(extra):
    """The temperature equation's adiabatic term plus Π's T source plus the formula (Π's T rows switched off)."""
    def fn(ctx):
        doy = STATE["doy"]
        out = KAPPA * ctx["T"] * ctx["omega_p"] + P.source_T(doy).to(ctx["T"].dtype)
        if extra is not None:
            node, c = extra
            f = P.features(ctx, doy)
            out = out + G.evaluate(node, f, c.to(ctx["T"].dtype))
        return out
    return fn


def ic_dates(year):
    ics = np.linspace(0, 364 - a.days, a.n_ics).astype(int)
    return [str(np.datetime64(f"{year}-01-01") + np.timedelta64(int(i), "D")) for i in ics]


def score(extra, dd_all):
    """Squared errors [n, days] per channel of the world: None = R0, "none" = Rm, (node, c) = Rm + formula."""
    if extra is None:
        pi.write, core.adiabatic_mode, core.adiabatic_fn = tuple(pi.fields), "original", None
    else:
        pi.write = tuple(f for f in pi.fields if f != "temp")
        core.adiabatic_mode, core.adiabatic_fn = "candidate", hook(None if isinstance(extra, str) else extra)
    se = {k: np.zeros((len(dd_all), a.days)) for k in ch}
    for i in range(0, len(dd_all), a.batch):
        dd = dd_all[i:i + a.batch]
        x0, t0 = fc.initial_state(dd)
        STATE["doy"] = day_of_year(t0)
        out = fc.run(x0, t0, a.days)["r0"]  # [n, D, C, H, W]
        tr = fc.truth(t0, a.days)
        for k, c in ch.items():
            se[k][i:i + len(dd)] = (((out[:, :, c] - tr[:, :, c]) ** 2) * w_lat).mean((-2, -1))
    return se


dates = ic_dates(a.year)

# a posteriori scale: one α per formula, chosen on another year (the offline fit only sees Π's tendency)
if a.scales:
    tune = ic_dates(a.tune_year)
    for k in list(formulas):
        node, c = formulas[k]
        best = None
        for al in a.scales:
            t_g = time.time()
            z = float(np.sqrt(score((node, c * al), tune)["z500"].mean(0))[-1])
            print(f"tune {k} α={al}: z500 day {a.days} {z:.2f} ({time.time() - t_g:.0f} s)", flush=True)
            best = min(best or (z, al), (z, al))
        formulas[f"{k}@{best[1]}"] = (node, c * best[1])

groups = {"R0": None, "Rm": "none", **{f"R2:{k}": v for k, v in formulas.items()}}
res = {"dates": dates, "formulas": {k: {"expr": G.to_text(n), "coef": c.tolist()} for k, (n, c) in formulas.items()}}
for g, extra in groups.items():
    t_g = time.time()
    se = score(extra, dates)
    res[g] = {k: {"rmse": np.sqrt(v.mean(0)).tolist(), "se": v.tolist()} for k, v in se.items()}
    print(f"{g}: " + ", ".join(f"{k} {np.round(np.sqrt(v.mean(0)), 3).tolist()}" for k, v in se.items())
          + f" ({time.time() - t_g:.0f} s)", flush=True)
pi.write, core.adiabatic_mode, core.adiabatic_fn = tuple(pi.fields), "original", None
for g in groups:
    if g.startswith("R2"):
        rec = {}
        for k in ch:
            r0, rm, r2 = (np.array(res[x][k]["rmse"]) for x in ("R0", "Rm", g))
            rec[k] = (100 * (rm - r2) / np.where(np.abs(rm - r0) > 1e-9, rm - r0, np.nan)).tolist()
        res[g]["recovery_pct"] = rec
        print(f"{g} recovery % of Π's T law: " + ", ".join(f"{k} {np.round(v, 1).tolist()}" for k, v in rec.items()))
json.dump(res, open(a.out, "w"), indent=1)
print(f"done ({time.time() - t_start:.0f} s)")
