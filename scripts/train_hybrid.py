"""Train the hybrid Riemannian GCM on ERA5 5.625°: learned physics, core fixed.

    python -I scripts/train_hybrid.py --data data/era5_5p625_6h --out runs/hybrid            # 6-hourly
    python -I scripts/train_hybrid.py --data data/era5_5p625_daily --out runs/daily \
        --vertical sigma --initialization nnmi --substeps 16                                # daily means (KAI)

The model step is the record spacing of the data (``meta.json``: 24 h for daily means).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.data.era5 import VARS, ERA5Pairs  # noqa: E402
from ncore.hybrid import ManifoldPhysics  # noqa: E402
from ncore.model import RiemannianGCM  # noqa: E402


def compute_stats(ds: ERA5Pairs, model: RiemannianGCM, n: int = 128) -> dict:
    """Mesh-state mean/std/tendency scale and lat-lon 6 h-difference std, from training years only."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    VARS = model.variables
    S0, S1, D = [], [], {v: [] for v in VARS}
    with torch.no_grad():
        for chunk in np.array_split(idx, max(1, len(idx) // 16)):
            b = [ds[int(i)] for i in chunk]
            x0 = {v: torch.stack([s[v][0] for s in b]) for v in VARS}
            x1 = {v: torch.stack([s[v][1] for s in b]) for v in VARS}
            S0.append(model.encode(x0))
            S1.append(model.encode(x1))
            for v in VARS:
                D[v].append(x1[v] - x0[v])
    dt = model.step_seconds
    st = {}
    for f in ("zeta", "div", "temp", "q", "phib"):  # "phib" = the surface field (Φ_b or ln pₛ)
        get = (lambda s: s.surface) if f == "phib" else (lambda s, f=f: getattr(s, f))
        a = torch.cat([get(s) for s in S0])
        b = torch.cat([get(s) for s in S1])
        dims = (0, -1)
        st[f"{f}_mean"] = a.mean(dims).reshape(-1)
        st[f"{f}_std"] = a.std(dims).reshape(-1).clamp_min(1e-12)
        st[f"{f}_tscale"] = ((b - a).std(dims) / dt).reshape(-1).clamp_min(1e-15)
    st["zeta_mean"].zero_()
    st["div_mean"].zero_()
    grid_diff_std = {}
    for v in VARS:
        d = torch.cat(D[v])
        grid_diff_std[v] = d.std(dim=(0, -2, -1)) if d.ndim == 4 else d.std().reshape(1)
    return st, grid_diff_std


def loss_fn(pred, target, diff_std, lat_w):
    """Latitude-weighted MSE, each variable-level normalised by the std of its change over one step."""
    if not isinstance(diff_std, dict):  # v1 checkpoints stored a [5, L] tensor
        diff_std = {v: diff_std[i] for i, v in enumerate(VARS)}
    tot = 0.0
    for v, sd in diff_std.items():
        e = (pred[v] - target[v]) / (sd[None, :, None, None] if pred[v].ndim == 4 else sd)
        tot = tot + (e**2 * lat_w).mean()
    return tot / len(diff_std)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_6h")
    ap.add_argument("--out", default="runs/hybrid")
    ap.add_argument("--train-years", type=int, nargs="+", default=[2015, 2016, 2017])
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--substeps", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--horizon", type=int, default=1, help="rollout steps per sample (6 h each)")
    ap.add_argument("--init", default=None, help="checkpoint to start from")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers (0 saves memory)")
    ap.add_argument("--vertical", choices=["isobaric", "sigma"], default="isobaric")
    ap.add_argument("--physics-input-clip", type=float, default=None,
                    help="clamp the physics' normalised inputs to +-this")
    ap.add_argument("--saturation-adjustment", action="store_true",
                    help="condense supersaturated vapour after each step (keeps long rollouts in range)")
    ap.add_argument("--vertical-scheme", choices=["sb81", "legacy"], default="sb81")
    ap.add_argument("--initialization", choices=["none", "nnmi"], default="none",
                    help="slow-manifold (Machenhauer) initialisation of the encoded state each step")
    ap.add_argument("--model-kw", default=None,
                    help="JSON of extra RiemannianGCM options for the core, e.g. "
                         "'{\"casimir_tau_s\": 3600, \"conservation\": [\"dry_mass\"], \"column_physics\": {...}}'")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model_kw = json.loads(a.model_kw) if a.model_kw else {}
    if "conservation" in model_kw:
        model_kw["conservation"] = tuple(model_kw["conservation"])
    column = model_kw.get("column_physics") is not None
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)

    sigma = a.vertical == "sigma"
    ds = ERA5Pairs(a.data, a.train_years, horizon=a.horizon,
                   extra=(("sp", "t2m") if column else ("sp",)) if sigma else ())
    if column:
        model_kw["lsm"] = ds.lsm
    t_ref = np.load(os.path.join(a.data, str(a.train_years[0]), "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
    physics = ManifoldPhysics(len(ds.levels), hidden=a.hidden, input_clip=a.physics_input_clip)
    q_max = None
    if a.saturation_adjustment:  # per-level maximum of q in the training years: the stratospheric cold trap
        q_max = np.max([np.load(os.path.join(a.data, str(y), "q.npy"), mmap_mode="r").max(axis=(0, 2, 3))
                        for y in a.train_years], axis=0)
    model = RiemannianGCM(ds.levels, ds.lat, ds.lon, step_hours=ds.step_hours, n_substeps=a.substeps, t_ref=t_ref,
                          physics=physics, vertical=a.vertical, orography=ds.orog if sigma else None,
                          initialization=a.initialization, vertical_scheme=a.vertical_scheme,
                          saturation_adjustment=a.saturation_adjustment, q_max=q_max, **model_kw)
    # daily means (KAI): the insolation feature is averaged over the same 00/06/12/18 UTC times
    cosz_offsets = tuple(float(h) for h in range(0, 24, 6)) if ds.step_hours == 24 else (0.0,)
    VARS = model.variables
    statics = np.stack([(ds.orog - ds.orog.mean()) / ds.orog.std(), ds.lsm])
    physics.set_statics(model.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        physics.load_state_dict(ck["physics"])
        diff_std = ck["grid_diff_std"]
        if ck["meta"].get("step_hours", 6.0) != ds.step_hours:  # loss scale = change over *this* step
            _, diff_std = compute_stats(ds, model)
    else:
        st, diff_std = compute_stats(ds, model)
        physics.set_statistics(st)
    lat_w = torch.tensor(np.cos(np.deg2rad(ds.lat)), dtype=torch.float32)[:, None]
    lat_w = lat_w / lat_w.mean()

    opt = torch.optim.AdamW(physics.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters))
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
    meta = {"levels": ds.levels.tolist(), "t_ref": t_ref.tolist(), "substeps": a.substeps, "hidden": a.hidden,
            "vertical": a.vertical, "initialization": a.initialization, "step_hours": ds.step_hours,
            "saturation_adjustment": a.saturation_adjustment, "q_max": None if q_max is None else q_max.tolist(),
            "input_clip": a.physics_input_clip,
            "vertical_scheme": a.vertical_scheme, "cosz_offsets_h": list(cosz_offsets),
            "model_kw": {k: (list(v) if isinstance(v, tuple) else v) for k, v in model_kw.items() if k != "lsm"}}
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    it, t0 = 0, time.time()
    while it < a.iters:
        for b in loader:
            x = {v: b[v][:, 0] for v in VARS}
            if column:  # surface temperature of the initial date: boundary condition of the column physics
                x["t2m"] = b["t2m"][:, 0]
            loss = 0.0
            for h in range(1, a.horizon + 1):
                x = model(x, {"time": b["time"][:, h - 1], "cosz_offsets_h": cosz_offsets})
                loss = loss + loss_fn(x, {v: b[v][:, h] for v in VARS}, diff_std, lat_w) / a.horizon
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(physics.parameters(), 1.0)
            opt.step()
            sched.step()
            it += 1
            rec = {"iter": it, "loss": float(loss.detach()), "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if it % 10 == 0:
                print(rec, flush=True)
            if it % 100 == 0 or it == a.iters:
                torch.save({"physics": physics.state_dict(), "grid_diff_std": diff_std, "meta": meta, "iter": it},
                           os.path.join(a.out, "checkpoint.pt"))
            if it >= a.iters:
                break


if __name__ == "__main__":
    main()
