"""Paired comparison of two ensemble worlds of one ito_exchange run (design.md §65.7): mean rmse, spread, CRPS per
lead and channel, and the paired difference of the per-date z500 CRPS / mean MSE with a bootstrap 90 % interval.

    python -I scripts/topo/compare_ens.py runs/topo/e12/result.json ip8 seed
    python -I scripts/topo/compare_ens.py runs/topo/e12/result.json:ip8 runs/topo/e12cmap/result.json:cmap   (two runs)
"""
import json
import sys

import numpy as np

if ":" in sys.argv[1]:  # path:variant path:variant (the same dates, from two runs)
    (pa, a), (pb, b) = (x.rsplit(":", 1) for x in sys.argv[1:3])
    r = {a: json.load(open(pa))[a], b: json.load(open(pb))[b]}
else:
    r = json.load(open(sys.argv[1]))
    a, b = sys.argv[2], sys.argv[3]
D = len(r[a]["z500_crps_ic"][0])
leads = tuple(d for d in (0, 2, 4, 6, 9) if d < D)
for c in ("z500", "t850", "u250"):
    for k in ("rmse_mean", "spread", "crps"):
        if c in r[a][k]:
            print(f"{c} {k:9s} {a}: {[round(r[a][k][c][d], 2) for d in leads]}  {b}: {[round(r[b][k][c][d], 2) for d in leads]}")
rng = np.random.default_rng(0)
for key, name in (("z500_crps_ic", "CRPS"), ("z500_mse_mean_ic", "mean MSE")):
    A, B = np.asarray(r[a][key]), np.asarray(r[b][key])  # [N, D]
    for d in leads:
        diff = B[:, d] - A[:, d]
        if name == "mean MSE":  # as an rmse difference of the date means
            f = lambda i: np.sqrt(B[i, d].mean()) - np.sqrt(A[i, d].mean())  # noqa: E731
        else:
            f = lambda i: diff[i].mean()  # noqa: E731
        bs = [f(rng.integers(0, len(diff), len(diff))) for _ in range(2000)]
        print(f"z500 {name} d{d + 1}: {b} − {a} = {f(np.arange(len(diff))):+.1f} [{np.quantile(bs, .05):+.1f}, {np.quantile(bs, .95):+.1f}]")
print("failed", r[a]["failed"], r[b]["failed"])
