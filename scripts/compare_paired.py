#!/usr/bin/env python
"""Two runs of scripts/ito_exchange.py paired by initial date (the dates both hold, so a run on every k-th date pairs
with a run on all of them): z500 RMSE of the ensemble mean and of the members and the centred CRPS, new − reference
with a 95 % bootstrap interval of the date means, and the share of dates the new run wins.

    python scripts/compare_paired.py NEW.json:key REF.json:key [--out OUT.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load(spec):
    path, key = spec.rsplit(":", 1)
    r = json.load(open(path))
    return r["meta"]["dates"], r[key]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    dn, rn = load(a.new)
    dr, rr = load(a.ref)
    common = [d for d in dn if d in set(dr)]
    if not common:
        raise SystemExit("no common dates")
    i_n = [dn.index(d) for d in common]
    i_r = [dr.index(d) for d in common]
    rng = np.random.default_rng(0)
    out = {"n_dates": len(common), "new": a.new, "ref": a.ref}
    for key in ("z500_mse_mean_ic", "z500_mse_member_ic", "z500_crps_centred_ic"):
        if key not in rn or key not in rr:
            continue
        x = np.asarray(rn[key], dtype=np.float64)[i_n]  # [dates, leads]
        y = np.asarray(rr[key], dtype=np.float64)[i_r]
        sq = "mse" in key
        f = np.sqrt if sq else (lambda v: v)
        rows = []
        for k in range(x.shape[1]):
            diff = f(x[:, k].mean()) - f(y[:, k].mean())
            idx = rng.integers(0, len(common), size=(a.boot, len(common)))
            bd = f(x[idx, k].mean(1)) - f(y[idx, k].mean(1))
            lo, hi = np.percentile(bd, [2.5, 97.5])
            rows.append({"lead": k + 1, "new": round(float(f(x[:, k].mean())), 2), "ref": round(float(f(y[:, k].mean())), 2),
                         "diff": round(float(diff), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)],
                         "wins": int((x[:, k] < y[:, k]).sum())})
        out[key] = rows
        sel = [0, 2, 4, 6, 9] if x.shape[1] >= 10 else range(x.shape[1])
        print(f"{key:24s} " + "  ".join(f"d{rows[k]['lead']} {rows[k]['new']:.1f}−{rows[k]['ref']:.1f}={rows[k]['diff']:+.1f} "
                                         f"[{rows[k]['ci95'][0]:+.1f},{rows[k]['ci95'][1]:+.1f}] {rows[k]['wins']}/{len(common)}"
                                         for k in sel))
    for name in ("spread", "rmse_member"):
        if name in rn and name in rr and "z500" in rn[name]:
            print(f"{name:24s} new {[round(v) for v in rn[name]['z500']][::3]} ref {[round(v) for v in rr[name]['z500']][::3]}"
                  " (all dates of each run)")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
