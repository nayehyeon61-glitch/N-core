"""Paired comparison of two variants of an ``ito_exchange.py`` evaluation from their saved ensemble means.

Per initial date the area-weighted MSE of each variable and lead is computed against ERA5; the RMSE over the dates is
√(mean MSE) as in ``ito_exchange.py``, and the difference A − B gets a 95 % bootstrap interval over dates (the same
dates for both variants).

    python scripts/paired_eval.py --a runs/operators/final/v7.mean.npy --b runs/omega/final/v6cvMH.mean.npy \
        --year 2018 --n-ics 48 --out docs/results/operators/paired_v7_vs_v6cvMH.json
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

VARS = {"z500": ("z", 500), "t850": ("t", 850), "t500": ("t", 500), "q700": ("q", 700), "u250": ("u", 250),
        "u850": ("u", 850)}
ORDER = ("u", "v", "t", "z", "q")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/home/user/data/era5_5p625_daily")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fc = Forecaster(a.data, {"clim": "clim"})
    n_days = (dt.date(a.year, 12, 31) - dt.date(a.year, 1, 1)).days + 1 - 10
    ics = np.linspace(0, n_days - 1, a.n_ics).astype(int)
    dates = [(dt.date(a.year, 1, 1) + dt.timedelta(days=int(i))).isoformat() for i in ics]
    A, B = np.load(a.a, mmap_mode="r"), np.load(a.b, mmap_mode="r")
    L = len(fc.levels)
    w = np.cos(np.deg2rad(fc.lat))[:, None] * np.ones(len(fc.lon))[None]
    w = w / w.sum()
    errs = {k: ([], []) for k in VARS}
    for i0 in range(0, len(dates), 6):
        _, t0 = fc.initial_state(dates[i0:i0 + 6])
        tr = fc.truth(t0, A.shape[1])
        for k, (v, p) in VARS.items():
            c = ORDER.index(v) * L + fc.levels.index(p)
            for j in range(tr.shape[0]):
                for arr, out in ((A, errs[k][0]), (B, errs[k][1])):
                    e = ((np.asarray(arr[i0 + j, :, c]) - tr[j, :, c]) ** 2 * w).sum((-1, -2))  # MSE
                    out.append(e)
    rng = np.random.default_rng(0)
    res = {"a": a.a, "b": a.b, "dates": dates}
    for k in VARS:
        ea, eb = np.array(errs[k][0]), np.array(errs[k][1])  # [N, D]
        ra, rb = np.sqrt(ea.mean(0)), np.sqrt(eb.mean(0))
        idx = rng.integers(0, len(ea), (a.boot, len(ea)))
        bm = np.sqrt(ea[idx].mean(1)) - np.sqrt(eb[idx].mean(1))
        res[k] = {"n": len(ea), "a": ra.round(7).tolist(), "b": rb.round(7).tolist(),
                  "diff": (ra - rb).round(7).tolist(), "lo": np.percentile(bm, 2.5, 0).round(7).tolist(),
                  "hi": np.percentile(bm, 97.5, 0).round(7).tolist()}
        print(k, "a", res[k]["a"][::3], "b", res[k]["b"][::3], "diff d10", res[k]["diff"][-1],
              [res[k]["lo"][-1], res[k]["hi"][-1]], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
