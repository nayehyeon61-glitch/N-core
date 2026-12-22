"""Which part of the creation–annihilation law makes the forecasts better? (design.md §65.17)

Scores of worlds that differ only in the parts of the law that are switched on (no noise, one member): rmse, and the two
things rmse mixes: the anomaly correlation (is the pattern right?) and the amplitude of the forecast anomaly over the
analysed one (is it damped or overgrown?). A law that only damps lowers the rmse at long leads without a better pattern.
Climatology: annual mean + two harmonics per grid point, 2015–2017. Paired bootstrap over the dates, 90 %.

    python -I scripts/topo/law_ablation.py --worlds runs/topo/e12:pure runs/topo/ab_src:src runs/topo/ab_annS:annS \
        runs/topo/e12:law --pairs src-pure annS-src law-src law-annS
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIELDS = {"z500": ("z", 7), "t850": ("t", 10)}
LEADS = (1, 3, 5, 7, 10)


def harmonics(doy):
    a = 2 * np.pi * np.asarray(doy, dtype=float) / 365.25
    return np.stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)], -1)


def climatology(data, years=(2015, 2016, 2017)):
    out = {}
    for f, (v, lev) in FIELDS.items():
        x = np.concatenate([np.asarray(np.load(os.path.join(data, str(y), f"{v}.npy"), mmap_mode="r")[:, lev], dtype=np.float64)
                            for y in years])
        H = harmonics(np.concatenate([np.arange((dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days) for y in years]))
        out[f] = np.linalg.lstsq(H, x.reshape(len(x), -1), rcond=None)[0].reshape(5, *x.shape[1:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--worlds", nargs="+", required=True, help="run_dir:variant ...")
    ap.add_argument("--truth", default="runs/topo/e12", help="run directory whose truth.fields.npy and dates are used")
    ap.add_argument("--pairs", nargs="*", default=[], help="a-b: paired differences a − b")
    ap.add_argument("--out", default="runs/topo/law_ablation.json")
    a = ap.parse_args()
    lat = np.load(os.path.join(a.data, "static.npz"))["lat"]
    w = np.cos(np.deg2rad(lat))[:, None]
    w = w / w.mean()
    clim = climatology(a.data)
    dates = json.load(open(os.path.join(a.truth, "result.json")))["meta"]["dates"]
    T = np.load(os.path.join(a.truth, "truth.fields.npy"), mmap_mode="r")
    doy = np.array([[(dt.date.fromisoformat(d) + dt.timedelta(days=k + 1)).timetuple().tm_yday - 1 for k in range(T.shape[1])]
                    for d in dates])
    S = {}
    for spec in a.worlds:
        run, v = spec.rsplit(":", 1)
        X = np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")
        D = X.shape[2]
        for i, f in enumerate(FIELDS):
            c = np.einsum("ndk,khw->ndhw", harmonics(doy[:, :D]), clim[f])
            x, t = np.asarray(X[:, :, :, i], dtype=np.float64).mean(1) - c, np.asarray(T[:, :D, i], dtype=np.float64) - c
            m = lambda q: (q * w).mean((-1, -2))  # noqa: E731
            S.setdefault(v, {})[f] = {"mse": m((x - t) ** 2), "xx": m(x * x), "tt": m(t * t), "xt": m(x * t)}

    def stat(s, idx, what):
        q = {k: v[idx].mean(0) for k, v in s.items()}
        return {"rmse": q["mse"] ** 0.5, "acc": q["xt"] / (q["xx"] * q["tt"]) ** 0.5, "amp": (q["xx"] / q["tt"]) ** 0.5}[what]

    n = len(dates)
    rng = np.random.default_rng(0)
    B = rng.integers(0, n, (2000, n))
    ld = [k - 1 for k in LEADS if k <= T.shape[1]]
    out = {"dates": dates, "leads": [k + 1 for k in ld], "worlds": {}, "pairs": {}}
    for f in FIELDS:
        print(f"{f}   leads {[k + 1 for k in ld]}")
        for v, s in S.items():
            r = {q: stat(s[f], np.arange(n), q)[ld] for q in ("rmse", "acc", "amp")}
            out["worlds"].setdefault(v, {})[f] = {k: x.tolist() for k, x in r.items()}
            print(f"  {v:7s} rmse " + " ".join(f"{x:7.2f}" for x in r["rmse"]) + "  ACC " + " ".join(f"{x:.3f}" for x in r["acc"])
                  + "  amplitude " + " ".join(f"{x:.2f}" for x in r["amp"]))
        for p in a.pairs:
            u, v = p.split("-")
            row = {}
            for q in ("rmse", "acc"):
                d = np.stack([stat(S[u][f], b, q)[ld] - stat(S[v][f], b, q)[ld] for b in B])
                lo, hi = np.quantile(d, [0.05, 0.95], axis=0)
                e = stat(S[u][f], np.arange(n), q)[ld] - stat(S[v][f], np.arange(n), q)[ld]
                row[q] = [[float(x), float(y), float(z)] for x, y, z in zip(e, lo, hi)]
            out["pairs"].setdefault(p, {})[f] = row
            star = lambda x: "*" if x[1] * x[2] > 0 else " "  # noqa: E731
            print(f"  {p:12s} rmse " + " ".join(f"{x[0]:+7.2f}{star(x)}" for x in row["rmse"]) + "  ACC "
                  + " ".join(f"{x[0]:+.3f}{star(x)}" for x in row["acc"]))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
