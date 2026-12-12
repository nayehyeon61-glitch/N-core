"""The manifold of worlds on top of the Kalman graph (design.md §12.4), on the worlds that
``kalman_graph_experiment.py`` saved: no new forecasts, only the way they are put together changes.

    python -I scripts/world_manifold_experiment.py --runs runs/kalman_graph --data data/era5_5p625_daily

Arms (weights fitted on the fit year's free worlds, scored on the test year):
    flat           per-channel BLUE (the graph-tc blend)
    energy-level   Fréchet mean in the energy metric, one weight per world for each level (u, v, T, q, z together)
    energy-column  one weight per world for the whole column (per lead and spherical-harmonic band)
    … +spd         P smoothed along the lead axis on SPD(K) (log-Euclidean Fréchet mean, kernel ¼ ½ ¼)
    … +slow        the blended state retracted onto the slow manifold (NNMI of the σ core) — best arm only
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.assimilation import WorldLevels, blend, blue_weights, error_covariance  # noqa: E402
from ncore.assimilation.world_manifold import (energy_metric, expand_group_weights, group_covariance,  # noqa: E402
                                               retract_slow, spd_smooth_leads)
from ncore.data.era5 import ERA5Pairs  # noqa: E402
from ncore.model.riemann_gcm import RiemannianGCM  # noqa: E402

NAMES = ["hybrid", "core", "dw", "clim"]
HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("t", 500), ("z", 850)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/kalman_graph")
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--fit-tag", default="fit")
    ap.add_argument("--test-tag", default="test")
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--vnet", type=int, default=3)
    ap.add_argument("--no-retract", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    load = lambda tag, n: np.load(os.path.join(a.runs, f"run_{tag}_{n}.npy"), mmap_mode="r")  # noqa: E731
    F = {n: load(a.fit_tag, n) for n in NAMES}
    TF = load(a.fit_tag, "truth")
    W = {n: load(a.test_tag, n) for n in NAMES}
    T = np.asarray(load(a.test_tag, "truth"))
    ds = ERA5Pairs(a.data, [2018], horizon=0, extra=("sp",))
    lev, lat = list(ds.levels), ds.lat
    L = len(lev)
    levels = WorldLevels(torch.tensor(np.sin(np.deg2rad(lat))), torch.tensor(np.cos(np.deg2rad(lat))), a.vnet)
    wt = torch.tensor(np.cos(np.deg2rad(lat)), dtype=torch.float32)[:, None]
    wt = wt / wt.mean()
    w = wt.numpy()
    N = T.shape[0]

    def chan(v, p):
        return "uvtzq".index(v) * L + lev.index(p)

    def rmse(pred):
        return np.sqrt((((pred - T) ** 2) * w).mean(axis=(0, -2, -1)))

    def headline(r):
        d = {f"{v}{p}": r[:, chan(v, p)].round(5).tolist() for v, p in HEADLINE}
        d["sp"] = r[:, 5 * L].round(3).tolist()
        return d

    def blended(S):
        return np.concatenate([blend([torch.tensor(np.array(W[n][i:i + 2])) for n in NAMES], S, levels).numpy()
                               for i in range(0, N, 2)])

    P = error_covariance([F[n] for n in NAMES], TF, levels, wt, chunk=1)  # [D, J, C, K, K] float64
    clim_r = rmse(np.asarray(W["clim"]))
    ew, grp = energy_metric(lev)
    arms = {}
    arms["flat"] = blue_weights(P, a.ridge)
    for col in (False, True):
        Pg = group_covariance(P, ew, grp, column=col)
        name = "energy-column" if col else "energy-level"
        arms[name] = expand_group_weights(blue_weights(Pg, a.ridge), grp, column=col)
        arms[name + "+spd"] = expand_group_weights(blue_weights(spd_smooth_leads(Pg, dim=0), a.ridge), grp, column=col)
    arms["flat+spd"] = blue_weights(spd_smooth_leads(P, dim=0), a.ridge)
    def energy_err(r):  # energy-norm error per lead (J/kg), from the channel RMSEs
        return np.sqrt(0.5 * ((r ** 2) * ew).sum(-1))

    res, score, outs, energy = {}, {}, {}, {}
    for name, S in arms.items():
        y = blended(S.float())
        r = rmse(y)
        res[name] = headline(r)
        score[name] = float(np.mean(r[:, :5 * L] / clim_r[:, :5 * L]))  # relative to climatology, all levels/leads
        outs[name] = y
        energy[name] = energy_err(r).round(4).tolist()
        print(f"{name:20s} score {score[name]:.4f} energy", " ".join(f"{x:5.2f}" for x in energy[name][:5]), " z500", " ".join(f"{x:5.0f}" for x in r[:, chan('z', 500)]),
              "| v500", " ".join(f"{x:4.2f}" for x in r[:4, chan('v', 500)]), flush=True)
    for n in NAMES:
        r = rmse(np.asarray(W[n]))
        res[n] = headline(r)
        energy[n] = energy_err(r).round(4).tolist()
        print(f"{n:20s} energy", " ".join(f"{x:5.2f}" for x in energy[n][:5]), flush=True)
    best = min(score, key=score.get)
    if not a.no_retract:
        core = RiemannianGCM(lev, lat, ds.lon, step_hours=24.0, n_substeps=16, vertical="sigma", orography=ds.orog,
                             initialization="nnmi", vertical_scheme="sb81").eval()
        y = outs[best]
        C = y.shape[2]
        flat = torch.tensor(y.reshape(-1, C, *y.shape[-2:]))
        parts = []
        for i in range(0, flat.shape[0], 8):
            b = flat[i:i + 8]
            x = {v: b[:, k * L:(k + 1) * L] for k, v in enumerate("uvtzq")}
            x["sp"] = b[:, 5 * L]
            r = retract_slow(core, x)
            parts.append(torch.cat([r[v] for v in "uvtzq"] + [r["sp"][:, None]], 1))
        yr = torch.cat(parts).reshape(y.shape).numpy()
        r = rmse(yr)
        res[best + "+slow"] = headline(r)
        score[best + "+slow"] = float(np.mean(r[:, :5 * L] / clim_r[:, :5 * L]))
        print(f"{best + '+slow':20s} score {score[best + '+slow']:.4f}  z500",
              " ".join(f"{x:5.0f}" for x in r[:, chan('z', 500)]),
              "| v500", " ".join(f"{x:4.2f}" for x in r[:4, chan('v', 500)]), flush=True)
    out = {"year": 2018, "n_ics": N, "lead_hours": [24.0 * (k + 1) for k in range(T.shape[1])], "rmse": res,
           "score_vs_clim": score, "energy_error": energy, "best": best}
    path = a.out or os.path.join(a.runs, "world_manifold_2018.json")
    json.dump(out, open(path, "w"), indent=1)
    print("best", best, "→", path)


if __name__ == "__main__":
    main()
