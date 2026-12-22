"""Does the wave phase explain what the one-day forecast misses? (design.md §65.15)

The phase says where a low and where a high of n 13–20 is born (``phase_test.py``). If the core and the Π law did not
already use it, the error of their one-day forecast (ERA5 − forecast, n 13–20) would follow it. Two numbers per field,
from the 121 one-day forecasts of 2017 saved by ``ph_cover.py collect``: the correlation of the error with the
birth-sign field −(η_low − η_high) (the fitted laws of ``phase_worlds.py``, projected on the band), and the
out-of-sample R² of a regression of the error on all phase features (|lat| nodes × channels; two folds of 12-day blocks).

    python -I scripts/topo/phase_error.py
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmap_calib import BANDS  # noqa: E402
from phase_test import Mesh, design, features  # noqa: E402
from phase_worlds import PHASE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--fields", default="runs/topo/cover/fields.npz")
    ap.add_argument("--coef", default="runs/topo/phase_worlds_era5.npz")
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--stride", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    M = Mesh(a)
    f, c = np.load(a.fields), np.load(a.coef)
    lev = {int(l): i for i, l in enumerate(np.load(os.path.join(a.data, "static.npz"))["levels"])}
    clim, scale = [c["clim0"], c["clim1"]], {(n, b): c[f"scale_{n}{b}"] for n in "zt" for b in (0, 1)}
    z, t = (np.load(os.path.join(a.data, str(a.year), f"{v}.npy"), mmap_mode="r")[:, lev[p]].astype(np.float64)
            for v, p in (("z", 500), ("t", 850)))
    o = np.zeros_like(z)
    F = np.stack([z, t, o, o, o + 250, o, o], 1)  # the state-cover channels are not used
    G, _, _ = features(M, F, np.arange(len(z)), clim, scale)
    days = np.arange(0, 363, a.stride)
    if np.abs(f["truth"][:, 0] - z[days + 1]).max() > 1:
        raise ValueError("the saved forecasts are not one-day forecasts from these days")
    X = np.concatenate([design(M, G, (), days), design(M, G, PHASE, days)], 1)
    w, blk = np.tile(M.area, len(days)), np.repeat(np.arange(len(days)) // 4, len(M.lat))
    lo, hi = BANDS[0]
    band = lambda x: M.band(M.coef(x), lo, hi).astype(float)  # noqa: E731
    rng = np.random.default_rng(0)
    for fi, name in enumerate(("z500", "t850")):
        key = f"{name} n{lo}-{hi}"
        D = (X @ c[f"{key}1ph"] - X @ c[f"{key}-1ph"]).reshape(len(days), -1)
        P = -M.band(torch.as_tensor(D).double() @ M.fwd, lo, hi).astype(float).ravel()
        for world in ("pure", "law"):
            e = (band(f["truth"][:, fi]) - band(f[world][:, fi])).ravel()
            s = np.stack([np.bincount(blk, w * v) for v in (P * e, P * P, e * e)])
            pick = rng.integers(0, s.shape[1], (1000, s.shape[1]))
            b = s[:, pick].sum(-1)
            r = s[0].sum() / np.sqrt(s[1].sum() * s[2].sum())
            ci = np.percentile(b[0] / np.sqrt(b[1] * b[2]), [5, 95])
            sse = sst = 0.0
            for k in (0, 1):
                tr, te = blk % 2 == k, blk % 2 != k
                Xw = X[tr] * w[tr][:, None]
                beta = np.linalg.solve(Xw.T @ X[tr] + 1e-3 * w[tr].sum() * np.eye(X.shape[1]), Xw.T @ e[tr])
                sse += (w[te] * (e[te] - X[te] @ beta) ** 2).sum()
                sst += (w[te] * e[te] ** 2).sum()
            print(f"{key} {world:4s}: corr(birth sign, next-day error) {r:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] | "
                  f"out-of-sample R² of the phase {1 - sse / sst:+.4f}", flush=True)


if __name__ == "__main__":
    main()
