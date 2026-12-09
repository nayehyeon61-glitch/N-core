"""Score persistence, the pure Riemannian core, and the trained hybrid on ERA5 2018 (6-hourly, 5.625°).

    python -I scripts/evaluate.py --data data/era5_5p625_6h --checkpoint runs/hybrid/checkpoint.pt \
        --out runs/hybrid/eval_2018.json

Several hybrids can be compared at once (``--checkpoint a.pt b.pt``); each checkpoint records its vertical
coordinate ("isobaric" v1 or "sigma" v2) and the matching pure core is scored too.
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
    ap.add_argument("--checkpoint", nargs="*", default=[])
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="eval.json")
    ap.add_argument("--core", nargs="*", default=[], choices=["isobaric", "sigma"],
                    help="extra pure cores to score (besides those matching the checkpoints)")
    ap.add_argument("--core-init", nargs="*", default=["none"], choices=["none", "nnmi"])
    a = ap.parse_args()
    torch.set_num_threads(4)
    ds = ERA5Pairs(a.data, [a.year], horizon=a.steps, extra=("sp",))
    ics = np.linspace(0, len(ds) - 1, a.n_ics).astype(int)
    lev = list(ds.levels)
    w = torch.tensor(np.cos(np.deg2rad(ds.lat)), dtype=torch.float32)[:, None]
    w = w / w.mean()
    t_ref_default = np.load(os.path.join(a.data, "2015", "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
    statics = np.stack([(ds.orog - ds.orog.mean()) / ds.orog.std(), ds.lsm])

    def build(vertical, physics=None, meta=None, initialization="none"):
        meta = meta or {}
        return RiemannianGCM(
            ds.levels, ds.lat, ds.lon, mesh_level=meta.get("mesh_level", 4), n_substeps=meta.get("substeps", 6),
            t_ref=np.array(meta["t_ref"]) if "t_ref" in meta else t_ref_default, physics=physics,
            vertical=vertical, orography=ds.orog if vertical == "sigma" else None,
            initialization=meta.get("initialization", initialization),
        ).eval()

    def tag(vert, init):
        return vert + ("+nnmi" if init == "nnmi" else "")

    models = {}
    cks = [(c, torch.load(c, map_location="cpu")) for c in a.checkpoint]
    cores = sorted({(ck["meta"].get("vertical", "isobaric"), ck["meta"].get("initialization", "none"))
                    for _, ck in cks}) or [("isobaric", "none")]
    cores = sorted(set(cores) | {(v, i) for v in a.core for i in a.core_init})
    for vert, init in cores:
        models[f"core_{tag(vert, init)}"] = build(vert, initialization=init)
    for path, ck in cks:
        meta = ck["meta"]
        vert = meta.get("vertical", "isobaric")
        phys = ManifoldPhysics(len(lev), hidden=meta["hidden"])
        hyb = build(vert, phys, meta)
        phys.set_statics(hyb.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        models[f"hybrid_{tag(vert, meta.get('initialization', 'none'))}"] = hyb

    names = ["persistence", *models]
    sq = {n: {f"{v}{p}": np.zeros(a.steps) for v, p in HEADLINE} for n in names}
    EVARS = (*VARS, "sp")
    allsq = {n: {v: np.zeros((a.steps, len(lev) if v != "sp" else 1)) for v in EVARS} for n in names}
    cnt = 0
    t0 = time.time()
    with torch.no_grad():
        for chunk in np.array_split(ics, max(1, len(ics) // a.batch)):
            b = [ds[int(i)] for i in chunk]
            seq = {v: torch.stack([s[v] for s in b]) for v in EVARS}
            times = torch.stack([s["time"] for s in b])
            x0 = {v: seq[v][:, 0] for v in EVARS}
            state = {n: x0 for n in models}
            for k in range(1, a.steps + 1):
                tgt = {v: seq[v][:, k] for v in EVARS}
                preds = {"persistence": x0}
                for n, m in models.items():
                    out = m(state[n], {"time": times[:, k - 1]})
                    out.setdefault("sp", x0["sp"])  # the isobaric core does not predict sp: persistence
                    state[n] = out
                    preds[n] = out
                for n in names:
                    for v in EVARS:
                        e = ((preds[n][v] - tgt[v]) ** 2 * w).mean(dim=(-1, -2)).sum(0)  # [L] or scalar
                        allsq[n][v][k - 1] += np.atleast_1d(e.numpy())
            cnt += len(chunk)
            print(f"{cnt}/{len(ics)} ICs  {time.time() - t0:.0f}s", flush=True)
    res = {"year": a.year, "n_ics": int(cnt), "lead_hours": [6 * (k + 1) for k in range(a.steps)], "rmse": {}}
    for n in names:
        res["rmse"][n] = {}
        for v in EVARS:
            r = np.sqrt(allsq[n][v] / cnt)
            if v == "sp":
                res["rmse"][n]["sp"] = r[:, 0].round(3).tolist()
                continue
            for i, p in enumerate(lev):
                res["rmse"][n][f"{v}{p}"] = r[:, i].round(5).tolist()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    lead_idx = [i for i in (0, 3, 7, 11) if i < a.steps]
    print("RMSE (lead " + ", ".join(f"{res['lead_hours'][i]}h" for i in lead_idx) + ")")
    for key in [f"{v}{p}" for v, p in HEADLINE] + ["sp"]:
        row = "  ".join(f"{n}: " + "/".join(f"{res['rmse'][n][key][i]:.3g}" for i in lead_idx) for n in names)
        print(f"{key:<6} {row}")
    del sq


if __name__ == "__main__":
    main()
