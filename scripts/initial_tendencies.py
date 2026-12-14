"""Initial-tendency diagnosis of the pure core (Rodwell & Thorpe, in Li & Swinbank eds., ch. 1; Klinker &
Sardeshmukh 1992): the one-day increment ERA5(t+1) − core(ERA5(t)) is what the missing physics has to supply.

Averaged over many initial dates, its mean is the systematic forcing of each process (radiation, boundary layer,
convection, condensation) and its variance is what a state-dependent scheme could still explain. Per variable and
level the script reports the bias, the RMS, the share of the mean square that is systematic, zonal-mean
cross-sections, and regressions of the increment on the predictors that the textbook schemes use:

  low-level wind   Δv ≈ −k_v Δt v                    (surface drag: Satoh 11.3.3, Held–Suarez 27.2)
  low-level q      Δq ≈ c (q_s(T_s) − q)              (evaporation, bulk formula)
  low-level T      ΔT ≈ c (T_s − T)                   (sensible heat flux)

    python -I scripts/initial_tendencies.py --data data/era5_5p625_daily --year 2016 --n-ics 96 \
        --out runs/initial_tendencies_2016.json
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
from ncore.dynamics.moisture import q_sat  # noqa: E402
from ncore.model import RiemannianGCM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--n-ics", type=int, default=96)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--fixers", nargs="*", default=["mass"])
    ap.add_argument("--column-physics", default=None, help="JSON of ColumnPhysics options (diagnose with physics)")
    ap.add_argument("--out", default="runs/initial_tendencies_2016.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    ds = ERA5Pairs(a.data, [a.year], horizon=1, extra=("sp", "t2m"))
    lev = np.asarray(ds.levels)
    t_ref = np.load(os.path.join(a.data, "2015", "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
    kw = {}
    if a.column_physics:
        kw["column_physics"] = json.loads(a.column_physics)
        kw["lsm"] = ds.lsm
    model = RiemannianGCM(lev, ds.lat, ds.lon, step_hours=ds.step_hours, n_substeps=16, t_ref=t_ref,
                          vertical="sigma", orography=ds.orog, initialization="nnmi",
                          conservation=tuple(a.fixers), **kw).eval()
    cosz = tuple(float(h) for h in range(0, 24, 6)) if ds.step_hours == 24 else (0.0,)
    ics = np.linspace(0, len(ds) - 1, a.n_ics).astype(int)
    H, W = len(ds.lat), len(ds.lon)
    L = len(lev)
    names = [*VARS, "sp"]
    s1 = {v: np.zeros((L, H, W)) if v != "sp" else np.zeros((H, W)) for v in names}
    s2 = {v: np.zeros_like(s1[v]) for v in names}
    tend2 = {v: np.zeros_like(s1[v]) for v in names}  # mean square of the true one-day change (for scale)
    # regressions at the three lowest levels: Σ x y, Σ x x per (level, land/sea)
    land = ds.lsm > 0.5
    reg = {k: np.zeros((3, 2, 2)) for k in ("drag_u", "drag_v", "evap", "sens")}
    w = np.cos(np.deg2rad(ds.lat))[:, None] * np.ones((1, W))
    t0 = time.time()
    n = 0
    with torch.no_grad():
        for chunk in np.array_split(ics, max(1, len(ics) // a.batch)):
            b = [ds[int(i)] for i in chunk]
            x = {v: torch.stack([s[v][0] for s in b]) for v in (*names, "t2m")}
            xt = {v: torch.stack([s[v][1] for s in b]) for v in names}
            f = {"time": torch.stack([s["time"][0] for s in b]), "cosz_offsets_h": cosz, "t2m": x["t2m"]}
            y = model(x, f)
            for v in names:
                d = (xt[v] - y[v]).double().numpy()
                s1[v] += d.sum(0)
                s2[v] += (d ** 2).sum(0)
                tend2[v] += ((xt[v] - x[v]).double().numpy() ** 2).sum(0)
            # predictors at the lowest three pressure levels (1000, 925, 850 hPa)
            for j, li in enumerate((L - 1, L - 2, L - 3)):
                p = float(lev[li]) * 100
                for k, (dv, pred) in {
                    "drag_u": (xt["u"][:, li] - y["u"][:, li], -y["u"][:, li]),
                    "drag_v": (xt["v"][:, li] - y["v"][:, li], -y["v"][:, li]),
                    "evap": (xt["q"][:, li] - y["q"][:, li],
                             q_sat(x["t2m"], torch.full_like(x["t2m"], p)) - y["q"][:, li]),
                    "sens": (xt["t"][:, li] - y["t"][:, li], x["t2m"] - y["t"][:, li]),
                }.items():
                    dv, pred = dv.double().numpy(), pred.double().numpy()
                    for m, mask in enumerate((~land, land)):
                        ww = (w * mask)[None]
                        reg[k][j, m, 0] += (ww * dv * pred).sum()
                        reg[k][j, m, 1] += (ww * pred * pred).sum()
            n += len(chunk)
            print(f"{n}/{len(ics)} ICs {time.time() - t0:.0f}s", flush=True)
    wn = w / w.mean()
    out = {"year": a.year, "n_ics": n, "levels": lev.tolist(), "fixers": a.fixers, "column_physics": kw.get(
        "column_physics"), "per_level": {}, "zonal_bias": {}, "regression": {}}
    for v in names:
        mean = s1[v] / n
        ms = s2[v] / n
        if v == "sp":
            mean, ms, t2 = mean[None], ms[None], tend2[v][None] / n
        else:
            t2 = tend2[v] / n
        rows = []
        for li in range(mean.shape[0]):
            bias2 = float((wn * mean[li] ** 2).mean())
            mse = float((wn * ms[li]).mean())
            rows.append({"level": float(lev[li]) if v != "sp" else None, "bias_global": float((wn * mean[li]).mean()),
                         "rms_increment": mse ** 0.5, "rms_bias": bias2 ** 0.5, "systematic_share": bias2 / mse,
                         "rms_true_change": float((wn * t2[li]).mean()) ** 0.5})
        out["per_level"][v] = rows
        out["zonal_bias"][v] = mean.mean(-1).tolist()
    for k, r in reg.items():
        out["regression"][k] = {f"{int(lev[L - 1 - j])}hPa": {"ocean": r[j, 0, 0] / r[j, 0, 1],
                                                              "land": r[j, 1, 0] / r[j, 1, 1]} for j in range(3)}
    np.savez(a.out.replace(".json", "_bias.npz"), **{v: s1[v] / n for v in names})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for v in names:
        print(v, " ".join(f"{r['level'] or 0:.0f}:{r['bias_global']:+.3g}/{r['rms_increment']:.3g}"
                          f"({100 * r['systematic_share']:.0f}%)" for r in out["per_level"][v]))
    print(json.dumps(out["regression"], indent=1))


if __name__ == "__main__":
    main()
