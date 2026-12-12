"""Fit the Kalman graph's blend weights (BLUE per lead × scale band × channel × world) on a fit year (design.md §19).

    python -I scripts/kalman_fit.py --data data/era5_5p625_daily --fit-year 2014 --out my_blend.pt \
        --worlds v3=docs/results/hybrid_v3_daily_checkpoint.pt \
                 v4=docs/results/papers/hybrid_v4_daily_checkpoint.pt core=core clim=clim

Runs every world free for --days from --n-ics daily ICs spread over the fit year (about 30 min for 48 ICs on 4 CPU
cores) and saves the weights with the world specs, so scripts/forecast.py --blend my_blend.pt rebuilds the same worlds.
The fit year must not be the test year (the 2018 scores use weights fitted on 2014).
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.forecast import Forecaster, KalmanBlend  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--fit-year", type=int, default=2014)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--worlds", nargs="+", required=True, metavar="NAME=SPEC", help="core | core:{JSON} | clim | .pt")
    ap.add_argument("--vnet", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NCORE_THREADS", 4)))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    specs = dict(w.split("=", 1) for w in a.worlds)
    fc = Forecaster(a.data, specs)
    n_days = 365 - a.days  # ICs whose 10-day truth is inside the fit year (as the experiments' ERA5Pairs index)
    ics = np.linspace(0, n_days - 1, a.n_ics).astype(int)
    jan1 = dt.date(a.fit_year, 1, 1)
    dates = [(jan1 + dt.timedelta(days=int(i))).isoformat() for i in ics]
    runs, truth, t0 = [], [], time.time()
    for b in range(0, len(dates), a.batch):
        x0, ts = fc.initial_state(dates[b:b + a.batch])
        fc.pi_warm_start(x0, ts, ensemble=True)  # worlds with a Π field start from yesterday's residual
        runs.append(fc.run(x0, ts, a.days, ensemble=True))  # an ensemble world (core6x4, ...) gives its members' mean
        truth.append(fc.truth(ts, a.days))
        print(f"{min(b + a.batch, len(dates))}/{len(dates)} ICs {time.time() - t0:.0f}s failed={fc.failed}", flush=True)
    worlds = {n: np.concatenate([r[n] for r in runs]) for n in specs}
    kg = KalmanBlend.fit(worlds, np.concatenate(truth), fc.lat, a.vnet, a.ridge, specs,
                         {"fit_year": a.fit_year, "n_ics": len(dates), "days": a.days})
    kg.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
