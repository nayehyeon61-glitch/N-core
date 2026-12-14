"""What each added term does to the forecast error: bias, amplitude and phase (design.md §26).

For every run (saved ensemble mean or deterministic run [N, D, C, H, W] of an ``ito_exchange.py`` evaluation) and
every variable and lead, the area-weighted squared error of the anomalies (forecast and analysis minus the daily
climatology) splits exactly into

    MSE = bias² + (σ_f − σ_o)² + 2 σ_f σ_o (1 − r)
          mean     amplitude      phase / position

averaged over the initial dates. A term that creates or annihilates energy (the Π field) acts on the bias and the
amplitude; a term that only moves heat (the commutator, conservative by construction) can act only through r.

    python scripts/role_diagnostics.py --runs base=runs/nn_only/eval/base.mean.npy nn=... --out docs/results/heat/roles.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.forecast import Forecaster  # noqa: E402

VARS = {"z500": ("z", 500), "t850": ("t", 850), "t500": ("t", 500), "u250": ("u", 250), "q700": ("q", 700)}
ORDER = ["u", "v", "t", "z", "q"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/home/user/data/era5_5p625_daily")
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fc = Forecaster(a.data, {"clim": "clim"})
    n_days = (dt.date(a.year, 12, 31) - dt.date(a.year, 1, 1)).days + 1 - 10
    ics = np.linspace(0, n_days - 1, a.n_ics).astype(int)
    dates = [(dt.date(a.year, 1, 1) + dt.timedelta(days=int(i))).isoformat() for i in ics]
    runs = {k: np.load(v, mmap_mode="r") for k, v in (r.split("=", 1) for r in a.runs)}
    L = len(fc.levels)
    w = np.cos(np.deg2rad(np.asarray(fc.lat)))[:, None] * np.ones(len(fc.lon))[None]
    w = w / w.sum()
    chans = {k: ORDER.index(v) * L + fc.levels.index(p) for k, (v, p) in VARS.items()}
    acc = {n: {k: {t: [] for t in ("bias2", "amp", "phase", "r", "ratio")} for k in VARS} for n in runs}
    D = next(iter(runs.values())).shape[1]
    for i0 in range(0, len(dates), 6):
        _, t0 = fc.initial_state(dates[i0:i0 + 6])
        tr = fc.truth(t0, D)  # [n, D, C, H, W]
        cl = np.stack([np.asarray(fc.climatology((t0 + 86400.0 * (d + 1)).tolist())) for d in range(D)], 1)
        for n, arr in runs.items():
            f = np.asarray(arr[i0:i0 + tr.shape[0]])
            for k, c in chans.items():
                fa, oa = f[:, :, c] - cl[:, :, c], tr[:, :, c] - cl[:, :, c]  # [n, D, H, W]
                mf, mo = (fa * w).sum((-1, -2)), (oa * w).sum((-1, -2))
                fc_, oc_ = fa - mf[..., None, None], oa - mo[..., None, None]
                sf, so = np.sqrt((fc_**2 * w).sum((-1, -2))), np.sqrt((oc_**2 * w).sum((-1, -2)))
                r = (fc_ * oc_ * w).sum((-1, -2)) / np.maximum(sf * so, 1e-30)
                acc[n][k]["bias2"].append((mf - mo) ** 2)
                acc[n][k]["amp"].append((sf - so) ** 2)
                acc[n][k]["phase"].append(2 * sf * so * (1 - r))
                acc[n][k]["r"].append(r)
                acc[n][k]["ratio"].append(sf / np.maximum(so, 1e-30))
    out = {"dates": dates, "runs": a.runs, "terms": "MSE = bias2 + amp + phase (area-weighted anomalies vs daily climatology)"}
    for n in runs:
        out[n] = {}
        for k in VARS:
            e = {t: np.concatenate(v).mean(0) for t, v in acc[n][k].items()}  # [D]
            e["mse"] = e["bias2"] + e["amp"] + e["phase"]
            out[n][k] = {t: v.round(7).tolist() for t, v in e.items()}
            print(n, k, "d10 rmse", round(float(np.sqrt(e["mse"][-1])), 3), "bias2/amp/phase share",
                  [round(float(e[t][-1] / e["mse"][-1]), 3) for t in ("bias2", "amp", "phase")],
                  "ACC", round(float(e["r"][-1]), 3), "amp ratio", round(float(e["ratio"][-1]), 3), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
