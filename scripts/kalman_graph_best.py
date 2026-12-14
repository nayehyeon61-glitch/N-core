"""Kalman graph of the best worlds (design.md §19, §22.11): blend cached free worlds, including ensemble means.

Every world is a pair of arrays [N, D, C, H, W] (C = 5 L + 1, physical units) of free runs from the same initial
dates: the fit year (the BLUE weights are fitted there) and the test year (scored). ``{tag}`` in a path is replaced by
``fit`` or ``test``; a world whose two files do not follow one pattern is given as ``NAME=FIT_PATH::TEST_PATH``.
An ensemble world is the mean of its members (scripts/ito_exchange.py keeps it in OUT/NAME.mean.npy).

    python -I scripts/kalman_graph_best.py --out docs/results/kalman_graph_v3 \
        --truth runs/kalman_graph/run_{tag}_truth.npy \
        --world v3=runs/kalman_graph/run_{tag}_hybrid.npy clim=runs/kalman_graph/run_{tag}_clim.npy \
                v4pi=runs/kg3/{tag}_v4pi/v4pi.mean.npy ... \
        --sets best=v3,v4pi,core6,clim prev=v3,v4,core2,dw,clim --ref prev

Writes kalman_graph_2018.json (RMSE by lead of every world and blend, paired differences with bootstrap intervals,
mean z500 weights per scale level) and the weights of every set (blend_SET.pt, loadable by ncore.forecast.KalmanBlend).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.assimilation import WorldLevels, blend, blue_weights, error_covariance  # noqa: E402

VARS = ("u", "v", "t", "z", "q")
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("t", 500), ("z", 850)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/era5_5p625_daily", help="for the latitudes (static.npz)")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--world", nargs="+", required=True, metavar="NAME=PATTERN")
    ap.add_argument("--sets", nargs="+", required=True, metavar="NAME=w1,w2,...")
    ap.add_argument("--ref", default=None, help="set (or world) the paired differences are taken against")
    ap.add_argument("--specs", default=None, help="JSON {world: forecast spec}, stored with the weights")
    ap.add_argument("--vnet", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))

    lat = np.load(os.path.join(a.data, "static.npz"))["lat"]
    w = torch.tensor(np.cos(np.deg2rad(lat)), dtype=torch.float32)[:, None]
    w = w / w.mean()
    levels = WorldLevels(torch.tensor(np.sin(np.deg2rad(lat))), torch.tensor(np.cos(np.deg2rad(lat))), a.vnet)
    L = len(LEVELS)

    def paths(spec):
        if "::" in spec:
            f, t = spec.split("::")
            return {"fit": f, "test": t}
        return {tag: spec.replace("{tag}", tag) for tag in ("fit", "test")}

    worlds = {n: paths(p) for n, _, p in (x.partition("=") for x in a.world)}
    truth = {tag: np.load(p, mmap_mode="r") for tag, p in paths(a.truth).items()}
    arrays = {n: {tag: np.load(p, mmap_mode="r") for tag, p in ps.items()} for n, ps in worlds.items()}
    for n, d in arrays.items():
        for tag in ("fit", "test"):
            assert d[tag].shape == truth[tag].shape, (n, tag, d[tag].shape, truth[tag].shape)
            assert np.isfinite(np.asarray(d[tag][:, -1, :, ::4, ::4])).all(), f"{n} {tag} has non-finite values"
    sets = {n: s.split(",") for n, _, s in (x.partition("=") for x in a.sets)}

    wn = w.numpy()

    def per_ic(pred, tt):  # [N, D, C, H, W] → [N, D, C] weighted MSE
        return ((np.asarray(pred, dtype=np.float32) - tt) ** 2 * wn).mean(axis=(-2, -1))

    def chan(v, p):
        return VARS.index(v) * L + LEVELS.index(p)

    def headline(mse):  # [N, D, C] → {var: RMSE by lead}
        r = np.sqrt(mse.mean(0))
        d = {f"{v}{p}": r[:, chan(v, p)].round(5).tolist() for v, p in HEADLINE}
        d["sp"] = r[:, 5 * L].round(3).tolist()
        return d

    tt = np.asarray(truth["test"], dtype=np.float32)
    mse = {n: per_ic(arrays[n]["test"], tt) for n in arrays}
    weights, timing = {}, {}
    for sname, names in sets.items():
        t0 = time.time()
        P = error_covariance([torch.tensor(np.asarray(arrays[n]["fit"])) for n in names],
                             torch.tensor(np.asarray(truth["fit"])), levels, w, chunk=1)
        S = blue_weights(P, a.ridge).float()
        N = tt.shape[0]
        y = np.concatenate([blend([torch.tensor(np.asarray(arrays[n]["test"][i:i + 2])) for n in names], S,
                                  levels).numpy() for i in range(0, N, 2)])
        mse[f"blend:{sname}"] = per_ic(y, tt)
        specs = json.loads(a.specs) if a.specs else {}
        torch.save({"S": S, "names": names, "lat": lat, "vnet": a.vnet,
                    "specs": {n: specs.get(n, n) for n in names},
                    "info": {"fit": {n: worlds[n]["fit"] for n in names}, "ridge": a.ridge}},
                   os.path.join(a.out, f"blend_{sname}.pt"))
        weights[sname] = {f"level{j}": dict(zip(names, S[:, j, chan("z", 500)].mean(0).numpy().round(3).tolist()))
                          for j in range(S.shape[1])}
        weights[sname]["by_lead_level0"] = {n: S[:, 0, chan("z", 500), k].numpy().round(3).tolist()
                                            for k, n in enumerate(names)}
        timing[sname] = round(time.time() - t0)
        r = np.sqrt(mse[f"blend:{sname}"].mean(0))[:, chan("z", 500)]
        print(f"{sname:>14s} {names} z500 {[round(x) for x in r]} ({timing[sname]} s)", flush=True)

    rmse = {n: headline(m) for n, m in mse.items()}
    paired = {}
    if a.ref:
        ref = mse[a.ref if a.ref in mse else f"blend:{a.ref}"]
        rng = np.random.default_rng(0)
        N = ref.shape[0]
        idx = rng.integers(0, N, (a.boot, N))
        for n, m in mse.items():
            out = {}
            for v, p in (("z", 500), ("t", 850)):
                c = chan(v, p)
                x, y0 = np.sqrt(m[:, :, c]), np.sqrt(ref[:, :, c])  # per-IC RMSE [N, D]
                d = x - y0
                bs = d[idx].mean(1)  # [boot, D]
                out[f"{v}{p}"] = {"mean": d.mean(0).round(3).tolist(),
                                  "lo": np.percentile(bs, 2.5, 0).round(3).tolist(),
                                  "hi": np.percentile(bs, 97.5, 0).round(3).tolist()}
            paired[n] = out
    res = {"year": a.year, "n_ics": int(tt.shape[0]), "lead_hours": [24.0 * (k + 1) for k in range(tt.shape[1])],
           "worlds": worlds, "sets": sets, "ref": a.ref, "rmse": rmse, "paired_vs_ref": paired,
           "mean_weights_z500": weights, "seconds": timing, "args": vars(a)}
    json.dump(res, open(os.path.join(a.out, f"kalman_graph_{a.year}.json"), "w"), indent=1, default=float)
    for v in ("z500", "t850"):
        print(v, {n: [round(x, 1) for x in r[v][::3]] for n, r in rmse.items()})


if __name__ == "__main__":
    main()
