"""Forecasts of the worlds of the equation-aware integral PINN (design.md §62), scored against ERA5.

  R0            σ dual core + integral PINN (ipinn8 s200) as trained without any LLM equation
  NAME=DIR      a run of scripts/discovery/eq_ipinn.py: DIR/pi_field.pt, DIR/h.pt and, if there, DIR/eq.pt (the
                equation inside the core, its coefficients and its structure-conditioned transfer)
  NAME=DIR@nopi the same run's equation in the bare core (no Π field): the equation before the integral PINN
  NAME=DIR@qcap a run saved before §62.12 with the moisture its terms see capped at saturation (flags combine: @nopi@qcap)
  NAME=DIR@neutral the equation without its pure damping of the temperature anomalies (§62.18)
  --bare        the bare core (no Π, no equation) as BARE
  --legacy KEY  the 12-19 structure for comparison: Π without its temperature law + Π's seasonal source + the formula
                KEY of --formula-json with its offline coefficients as a plain tendency (exp2_core.py's R2)

Deterministic (Π noise 0, no Itô), --n-ics start days spread over --year, RMSE of z500 / t850 / t500 per lead day,
and for every world its difference from R0 with the number of start days on which it is better. Each score is also
given without the area-mean error of the map ("pattern": the one-day loss of the training does not see the global
mean, so a world can gain in pattern and lose in the mean, §62.6); ``bias`` is that mean error.

    python -I scripts/discovery/eq_core.py --world J1=runs/eqipinn/j1 C1=runs/eqipinn/c1 --out runs/eqipinn/core.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery import periods  # noqa: E402
from ncore.discovery.eq_integral import Attached, EquationIntegral, split_terms, term_scales  # noqa: E402
from ncore.discovery.pi_target import PiTarget, r0_world  # noqa: E402
from ncore.dynamics.sigma_dual import BlowUp  # noqa: E402
from ncore.model.riemann_gcm import day_of_year  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--world", nargs="*", default=[], help="NAME=DIR of eq_ipinn.py runs")
ap.add_argument("--legacy", nargs="*", default=[], help="keys of --formula-json run in the 12-19 structure")
ap.add_argument("--formula-json", default="/mnt/project-files/ncore-discovery/exp2_core_d10.json")
ap.add_argument("--year", type=int, default=2018)
ap.add_argument("--n-ics", type=int, default=12)
ap.add_argument("--days", type=int, default=3)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--no-r0", action="store_true", help="take R0 from --out if it is there (same dates and days)")
ap.add_argument("--bare", action="store_true", help="also the bare core (no Π, no equation)")
ap.add_argument("--split-max", type=int, default=12, help="CFL sub-steps beyond which a forecast counts as blown up")
ap.add_argument("--out", default="runs/eqipinn/core.json")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
t_start = time.time()
ics = np.linspace(0, 364 - a.days, a.n_ics).astype(int)
dates = [str(np.datetime64(f"{a.year}-01-01") + np.timedelta64(int(i), "D")) for i in ics]
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
if res.get("dates") != dates or res.get("days") != a.days:
    res = {"dates": dates, "days": a.days}


@torch.no_grad()
def score(P: PiTarget, att: Attached | None):
    fc = P.fc
    L, lev = fc.L, list(fc.levels)
    ch = {"z500": 3 * L + lev.index(500), "t850": 2 * L + lev.index(850), "t500": 2 * L + lev.index(500)}
    w_lat = np.cos(np.deg2rad(fc.lat))[:, None]
    w_lat = w_lat / w_lat.mean()
    se = {k: np.full((len(dates), a.days), np.nan) for k in ch}
    sp = {k: np.full((len(dates), a.days), np.nan) for k in ch}  # without the map's area-mean error
    bias = {k: np.full((len(dates), a.days), np.nan) for k in ch}
    failed = 0
    P.core.cfl_split_max = a.split_max
    for i in range(0, len(dates), a.batch):
        dd = dates[i:i + a.batch]
        x0, t0 = fc.initial_state(dd)
        try:
            if att is None:
                out = fc.run(x0, t0, a.days)["r0"]
            else:  # the day of year of the equation's features moves with the lead
                def step_log(msg, t0=t0):
                    att.doy = day_of_year(t0 + 86400.0 * int(msg.split()[1].split("/")[0]))
                att.doy = day_of_year(t0)
                out = fc.run(x0, t0, a.days, log=step_log)["r0"]
        except BlowUp as err:
            print(f"   blow-up on {dd}: {err}", flush=True)
            failed += len(dd)
            continue
        failed += fc.failed["r0"]
        tr = fc.truth(t0, a.days)
        for k, c in ch.items():
            e = out[:, :, c] - tr[:, :, c]
            m = (e * w_lat).mean((-2, -1), keepdims=True)
            se[k][i:i + len(dd)] = ((e ** 2) * w_lat).mean((-2, -1))
            sp[k][i:i + len(dd)] = (((e - m) ** 2) * w_lat).mean((-2, -1))
            bias[k][i:i + len(dd)] = m[..., 0, 0]
    return {**{k: {"rmse": np.sqrt(np.nanmean(v, 0)).tolist(), "se": v.tolist(),
                   "rmse_pattern": np.sqrt(np.nanmean(sp[k], 0)).tolist(), "se_pattern": sp[k].tolist(),
                   "bias": np.nanmean(bias[k], 0).tolist()} for k, v in se.items()}, "failed": failed}


def report(name):
    r = res[name]
    line = ", ".join(f"{k} {np.round(r[k]['rmse'], 2).tolist()}" for k in ("z500", "t850", "t500"))
    print(f"{name}: {line}" + (f"  FAILED samples {r['failed']}" if r.get("failed") else ""), flush=True)
    if "bias" in r["z500"]:
        print("   bias: " + ", ".join(f"{k} {np.round(r[k]['bias'], 2).tolist()}" for k in ("z500", "t850", "t500")),
              flush=True)
    if name != "R0" and "R0" in res:
        for key, tag in (("se", ""), ("se_pattern", " pattern")):
            if key not in r["z500"] or key not in res["R0"]["z500"]:
                continue
            for k in ("z500", "t850", "t500"):
                d = np.sqrt(np.array(r[k][key])) - np.sqrt(np.array(res["R0"][k][key]))  # [n, days] per start day
                print(f"   {k}{tag} − R0: " + ", ".join(
                    f"d{j + 1} {np.nanmean(d[:, j]):+.2f} ({int((d[:, j] < 0).sum())}/{len(d)})"
                    for j in range(d.shape[1])), flush=True)


def save():
    json.dump(res, open(a.out, "w"), indent=1)


P = None
if not (a.no_r0 and "R0" in res) or a.legacy:
    P = PiTarget(a.data)
if not (a.no_r0 and "R0" in res):
    t = time.time()
    res["R0"] = score(P, None)
    report("R0")
    print(f"   ({time.time() - t:.0f} s)", flush=True)
    save()
for key in a.legacy:
    f = json.load(open(a.formula_json))["formulas"][key]
    bodies = [G.to_text(b) for b in split_terms(G.parse(G.from_text(f["expr"])))]
    ts, tT = term_scales(P, bodies, [f"{periods.fit_years()[-1]}-01-15", f"{periods.fit_years()[-1]}-07-15"])
    eq = EquationIntegral(P, bodies, ts, tT, cond="none", zero_mean=False, gamma_clamp=None, q_cap=False)  # as it ran on 12-19
    eq.set_coef(torch.tensor(f["coef"]))
    P.pi.write = tuple(x for x in P.pi.fields if x != "temp")
    att = Attached(P, eq, in_balance=True, extra=lambda ctx, doy: P.source_T(doy))
    res[f"legacy:{key}"] = score(P, att)
    att.detach()
    P.pi.write = tuple(P.pi.fields)
    report(f"legacy:{key}")
    save()
if a.bare and "BARE" not in res:
    P = P or PiTarget(a.data)
    P.core.pi = None
    res["BARE"] = score(P, None)
    report("BARE")
    save()
del P
for spec in a.world:
    name, _, d = spec.partition("=")
    d, *flags = d.split("@")
    t = time.time()
    P = PiTarget(a.data, r0_world(os.path.join(d, "pi_field.pt"), os.path.join(d, "h.pt")))
    if "nopi" in flags:
        P.core.pi = None
    att = None
    if os.path.exists(os.path.join(d, "eq.pt")):
        eq = EquationIntegral.load(P, torch.load(os.path.join(d, "eq.pt"), weights_only=False))
        if "qcap" in flags:  # a run saved before §62.12 with the guard switched on (q ≤ q_sat for the terms)
            eq.q_cap = True
        if "neutral" in flags:  # §62.18: without the part of the equation that only shrinks the anomalies
            eq.neutral = "damping"
        att = Attached(P, eq)
    res[name] = score(P, att)
    report(name)
    print(f"   ({time.time() - t:.0f} s)", flush=True)
    save()
    del P, att
print(f"done ({time.time() - t_start:.0f} s)")
