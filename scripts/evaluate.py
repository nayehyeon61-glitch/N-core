"""Score persistence, the pure Riemannian core, and the trained hybrid on ERA5 2018 (6-hourly, 5.625°).

    python -I scripts/evaluate.py --data data/era5_5p625_6h --checkpoint runs/hybrid/checkpoint.pt \
        --out runs/hybrid/eval_2018.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.data.era5 import VARS, ERA5Pairs  # noqa: E402
from ncore.hybrid import ManifoldPhysics  # noqa: E402
from ncore.model import RiemannianGCM  # noqa: E402

HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("z", 850), ("t", 500)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_6h")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="eval.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    ds = ERA5Pairs(a.data, [a.year], horizon=a.steps)
    ics = np.linspace(0, len(ds) - 1, a.n_ics).astype(int)
    lev = list(ds.levels)
    w = torch.tensor(np.cos(np.deg2rad(ds.lat)), dtype=torch.float32)[:, None]
    w = w / w.mean()

    models = {}
    meta = {}
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu")
        meta = ck["meta"]
    t_ref = np.array(meta["t_ref"]) if meta else np.load(os.path.join(a.data, "2015", "t.npy"), mmap_mode="r")[::40].mean(
        axis=(0, 2, 3))
    nsub = meta.get("substeps", 6)
    models["core"] = RiemannianGCM(ds.levels, ds.lat, ds.lon, n_substeps=nsub, t_ref=t_ref)
    if a.checkpoint:
        phys = ManifoldPhysics(len(lev), hidden=meta["hidden"])
        hyb = RiemannianGCM(ds.levels, ds.lat, ds.lon, n_substeps=nsub, t_ref=t_ref, physics=phys)
        statics = np.stack([(ds.orog - ds.orog.mean()) / ds.orog.std(), ds.lsm])
        phys.set_statics(hyb.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        models["hybrid"] = hyb.eval()

    names = ["persistence", *models]
    sq = {n: {f"{v}{p}": np.zeros(a.steps) for v, p in HEADLINE} for n in names}
    allsq = {n: {v: np.zeros((a.steps, len(lev))) for v in VARS} for n in names}
    cnt = 0
    t0 = time.time()
    with torch.no_grad():
        for chunk in np.array_split(ics, max(1, len(ics) // a.batch)):
            b = [ds[int(i)] for i in chunk]
            seq = {v: torch.stack([s[v] for s in b]) for v in VARS}
            times = torch.stack([s["time"] for s in b])
            x0 = {v: seq[v][:, 0] for v in VARS}
            state = {n: x0 for n in models}
            for k in range(1, a.steps + 1):
                tgt = {v: seq[v][:, k] for v in VARS}
                preds = {"persistence": x0}
                for n, m in models.items():
                    state[n] = m(state[n], {"time": times[:, k - 1]})
                    preds[n] = state[n]
                for n in names:
                    for v in VARS:
                        e = ((preds[n][v] - tgt[v]) ** 2 * w).mean(dim=(-1, -2)).sum(0)  # [L], summed over ICs
                        allsq[n][v][k - 1] += e.numpy()
            cnt += len(chunk)
            print(f"{cnt}/{len(ics)} ICs  {time.time() - t0:.0f}s", flush=True)
    res = {"year": a.year, "n_ics": int(cnt), "lead_hours": [6 * (k + 1) for k in range(a.steps)], "rmse": {}}
    for n in names:
        res["rmse"][n] = {}
        for v in VARS:
            r = np.sqrt(allsq[n][v] / cnt)
            for i, p in enumerate(lev):
                res["rmse"][n][f"{v}{p}"] = r[:, i].round(5).tolist()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    lead_idx = [0, 3, 7, 11]
    print("RMSE (lead " + ", ".join(f"{res['lead_hours'][i]}h" for i in lead_idx) + ")")
    for v, p in HEADLINE:
        row = "  ".join(f"{n}: " + "/".join(f"{res['rmse'][n][f'{v}{p}'][i]:.3g}" for i in lead_idx) for n in names)
        print(f"{v}{p:<5} {row}")
    del sq


if __name__ == "__main__":
    main()
