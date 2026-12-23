#!/usr/bin/env python
"""Put the pieces of one ensemble run together again.

A long run dies with the container; so a run of 12 dates is made as pieces of 4 (scripts/ito_exchange.py
--ic-stride 12 --ic-offset 0 | 4 | 8 for the dates of --ic-stride 4) and this script joins what the pieces wrote:
the scores of every date are concatenated in the order of the dates, the date means are taken again (rmse from the
mean square errors of the dates), the other numbers are averaged over the pieces with the number of their dates as
weight, and the saved fields are concatenated. The result reads like the result of one run
(scripts/topo/compare_all.py OUT/result.json:world …).

  python scripts/topo/merge_pieces.py runs/topo/w17 runs/topo/w17.p0 runs/topo/w17.p4 runs/topo/w17.p8
"""
import glob
import json
import os
import sys

import numpy as np


def merge(values, n, order):
    """One entry of the world's result over the pieces: per-date arrays are concatenated and put in the order of the
    dates, everything else is the mean over the pieces weighted by their dates."""
    v0 = values[0]
    if isinstance(v0, dict):
        return {k: merge([v[k] for v in values], n, order) for k in v0 if all(k in v for v in values)}
    if isinstance(v0, bool) or not isinstance(v0, (int, float, list)):
        return v0
    a = [np.asarray(v, dtype=np.float64) for v in values]
    if a[0].ndim == 2 and all(len(x) == k for x, k in zip(a, n)):
        return np.concatenate(a)[order].tolist()
    return (sum(x * k for x, k in zip(a, n)) / sum(n)).tolist()


def main():
    out, pieces = sys.argv[1], sys.argv[2:]
    res = [json.load(open(os.path.join(p, "result.json"))) for p in pieces]
    dates = sum((r["meta"]["dates"] for r in res), [])
    order = np.argsort(dates, kind="stable")
    n = [len(r["meta"]["dates"]) for r in res]
    merged = {"meta": dict(res[0]["meta"], dates=[dates[i] for i in order], pieces=pieces)}
    for name in [k for k in res[0] if k != "meta" and not k.startswith("paired_vs_")]:
        w = merge([r[name] for r in res], n, order)
        for key, ic, root in (("rmse_member", "mse_member_ic", True), ("rmse_mean", "mse_mean_ic", True),
                              ("crps", "crps_ic", False)):
            for var, rows in w.get(ic, {}).items():  # the date means, taken again from the dates
                m = np.asarray(rows).mean(0)
                w[key][var] = (np.sqrt(m) if root else m).tolist()
        for key in ("spread",):  # a root mean square over the dates: averaged as a square
            for var in w.get(key, {}):
                sq = sum(np.asarray(r[name][key][var]) ** 2 * k for r, k in zip(res, n)) / sum(n)
                w[key][var] = np.sqrt(sq).tolist()
        w["failed"] = int(sum(r[name].get("failed", 0) for r in res))
        w["seconds"] = float(sum(r[name].get("seconds", 0) for r in res))
        merged[name] = w
    os.makedirs(out, exist_ok=True)
    json.dump(merged, open(os.path.join(out, "result.json"), "w"), indent=1)
    for f in sorted({os.path.basename(p) for d in pieces for p in glob.glob(os.path.join(d, "*.npy"))}):
        if all(os.path.exists(os.path.join(d, f)) for d in pieces):
            np.save(os.path.join(out, f), np.concatenate([np.load(os.path.join(d, f)) for d in pieces])[order])
    print(f"{out}: {len(dates)} dates of {len(pieces)} pieces")


if __name__ == "__main__":
    main()
