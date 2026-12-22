"""Spread / error of the ensemble mean by spherical band (design.md §65.13–65.14).

Reported as √((M+1)/M) · spread / error, so that 1 is calibrated for any member count M (an M-member ensemble drawn
from the truth's distribution has E|mean − truth|² = (1 + 1/M) σ²; Leutbecher & Palmer 2008). Without the factor the
calibrated value is √(M/(M+1)) = 0.89 for 4 members.

    python -I scripts/topo/band_spread.py --truth runs/topo/e12 --worlds runs/topo/e12:ip8 runs/topo/e12cmap4:cmap4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ph_bands import law_kw  # noqa: E402

BANDS = [(1, 5), (6, 12), (13, 20), (21, 30)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="run dir whose truth.fields.npy is the reference")
    ap.add_argument("--worlds", nargs="+", required=True, help="run_dir:variant")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from ncore.forecast import Forecaster
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    fc = Forecaster(a.data, {"law": "core:" + json.dumps(law_kw(a.law))})
    model = fc.models["law"]
    pi, remap = model.core.pi, model.remap
    area = model.core.ops.mass.double()
    area = area / area.sum()
    fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg
    masks = [((deg >= lo) & (deg <= hi)).double() for lo, hi in BANDS]
    rdt = (remap.to_mesh_S if remap.sparse else remap.to_mesh_T).dtype
    to_c = lambda x: remap.scalar_to_mesh(torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=rdt)).double() @ fwd  # noqa: E731
    T = np.load(os.path.join(a.truth, "truth.fields.npy"), mmap_mode="r")
    res = {}
    for spec in a.worlds:
        run, v = spec.rsplit(":", 1)
        X = np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")
        for fi, fn in enumerate(("z500", "t850")):
            for ld in a.leads:
                if ld > X.shape[2]:
                    continue
                x = np.asarray(X[:, :, ld - 1, fi])
                N, M = x.shape[:2]
                cx = to_c(x.reshape(N * M, *x.shape[-2:])).reshape(N, M, -1)
                ct = to_c(np.asarray(T[:, ld - 1, fi]))
                r, e2 = [], []
                for mk in masks:
                    xb, tb = (cx * mk) @ inv, (ct * mk) @ inv
                    err = ((xb.mean(1) - tb) ** 2 * area).sum(-1).mean()
                    spr = (xb.var(1, unbiased=True) * area).sum(-1).mean()
                    r.append(float((spr * (M + 1) / M / err).sqrt()))  # (M+1)/M: finite-ensemble correction
                    e2.append(float(err))
                sh = [e / sum(e2) for e in e2]  # share of each band in the error variance of the ensemble mean
                res.setdefault(v, {}).setdefault(fn, {})[f"d{ld}"] = r
                res[v].setdefault(f"{fn} error share", {})[f"d{ld}"] = sh
                print(f"{v:8s} {fn} d{ld} spread/error n1-5, 6-12, 13-20, 21-30:", [round(t, 2) for t in r],
                      "| error share %", [round(100 * t) for t in sh], flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
