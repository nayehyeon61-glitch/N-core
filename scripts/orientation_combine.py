"""Average saved forecasts made on several mesh orientations (design.md §51) and compare the averages, paired by
initial date.

    python scripts/orientation_combine.py OUTDIR name=a.npy,b.npy,... [name=...]   # writes OUTDIR/name.mean.npy
    python scripts/orientation_combine.py --paired DIAG.json A B [--var z500]       # paired bootstrap of the MSE

The first form averages ``<variant>.mean.npy`` files [dates, days, channels, lat, lon] of scripts/ito_exchange.py; the
second reads the per-date RMSE (``rmse_ic``) that scripts/longrange_diag.py stores for each run and returns, per lead,
the mean of RMSE(A) − RMSE(B) over the dates as √MSE differences with a 95 % bootstrap interval and the number of
dates on which A is better."""
import json
import os
import sys

import numpy as np


def average(outdir, groups):
    os.makedirs(outdir, exist_ok=True)
    for g in groups:
        name, files = g.split("=", 1)
        arrs = [np.load(f, mmap_mode="r") for f in files.split(",")]
        out = np.lib.format.open_memmap(os.path.join(outdir, f"{name}.mean.npy"), mode="w+", dtype=np.float32,
                                        shape=arrs[0].shape)
        for i in range(arrs[0].shape[0]):
            out[i] = np.mean([np.asarray(a[i], dtype=np.float64) for a in arrs], 0)
        out.flush()
        print(name, len(arrs), "files →", os.path.join(outdir, f"{name}.mean.npy"))


def paired(diag, a, b, var="z500"):
    d = json.load(open(diag))
    rng = np.random.default_rng(0)
    rows = {}
    for ld in (1, 3, 5, 7, 10):
        r = d[f"{var}_d{ld}"]
        x, y = np.asarray(r[a]["rmse_ic"]) ** 2, np.asarray(r[b]["rmse_ic"]) ** 2
        diff = np.sqrt(x.mean()) - np.sqrt(y.mean())
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(x), len(x))
            bs.append(np.sqrt(x[i].mean()) - np.sqrt(y[i].mean()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows[f"d{ld}"] = [round(float(diff), 3), round(float(lo), 3), round(float(hi), 3), int((x < y).sum())]
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "--paired":
        var = sys.argv[sys.argv.index("--var") + 1] if "--var" in sys.argv else "z500"
        print(json.dumps(paired(sys.argv[2], sys.argv[3], sys.argv[4], var)))
    else:
        average(sys.argv[1], sys.argv[2:])
