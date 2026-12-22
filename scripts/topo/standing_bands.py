"""Where a change of the mean forecast sits: the standing error and the scatter per latitude band (design.md §65.22 (8e)).

For two worlds on the same dates, from their saved fields (`ito_exchange.py --save-fields z500 t850`): the error of the
(ensemble-)mean forecast e = x̄ − truth, per lead and latitude band,

    MSE = |date-mean of e|² + scatter,   standing² = (|mean_N e|² − MSE / N) / (1 − 1 / N)   (unbiased for N dates),

and the band mean of e (the bias of the band-mean height or temperature). A standing source can only take the first part.

    python -I scripts/topo/standing_bands.py --pairs runs/topo/y19_law:law,runs/topo/y19_lawJ:lawJ \
        runs/topo/e12cmap2:cmap2,runs/topo/e12cmap2J:cmap2J --out runs/topo/standing_bands.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

LATB = {"all": (0, 91), "0-30": (0, 30), "30-60": (30, 60), "60-90": (60, 91)}
FIELDS = ("z500", "t850")


def mean_error(spec: str) -> np.ndarray:
    """run_dir:variant → error of the mean forecast [N, D, 2, H, W] (z500, t850: the first two saved channels)."""
    d, v = spec.rsplit(":", 1)
    X = np.load(os.path.join(d, f"{v}.fields.npy"), mmap_mode="r")
    T = np.load(os.path.join(d, "truth.fields.npy"), mmap_mode="r")
    return np.asarray(X[:, :, :, :2], dtype=np.float64).mean(1) - np.asarray(T[:, :, :2], dtype=np.float64)


def split(e: np.ndarray, m: np.ndarray):
    """e [N, D, H, W], weights m [H, W] summing to 1 → MSE, standing², band-mean bias, each [D]."""
    N = e.shape[0]
    mse = ((e ** 2) * m).sum((-1, -2)).mean(0)
    raw = ((e.mean(0) ** 2) * m).sum((-1, -2))
    return mse, (raw - mse / N) / (1 - 1 / N), (e * m).sum((-1, -2)).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, metavar="RUN:VARIANT,RUN:VARIANT", help="reference,changed (same dates)")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5, 7, 10])
    ap.add_argument("--out", default="runs/topo/standing_bands.json")
    a = ap.parse_args()
    res = {}
    for pair in a.pairs:
        ref, new = pair.split(",")
        ea, eb = mean_error(ref), mean_error(new)
        if ea.shape != eb.shape:
            raise SystemExit(f"{pair}: the two runs have other dates or leads ({ea.shape} and {eb.shape})")
        N, D, _, H, W = ea.shape
        lat = np.linspace(-90 + 90 / H, 90 - 90 / H, H)[::-1]
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones(W)[None]
        L = [d - 1 for d in a.leads if d <= D]
        name = f"{new.rsplit(':', 1)[1]} − {ref.rsplit(':', 1)[1]} ({os.path.basename(new.rsplit(':', 1)[0])}, {N} dates)"
        print(name, "| leads", [d + 1 for d in L])
        res[name] = {"leads": [d + 1 for d in L]}
        for k, f in enumerate(FIELDS):
            for b, (lo, hi) in LATB.items():
                m = ((np.abs(lat) >= lo) & (np.abs(lat) < hi))[:, None] * w
                m = m / m.sum()
                (ma, sa, ba), (mb, sb, bb) = split(ea[:, :, k], m), split(eb[:, :, k], m)
                r = {"mse_change": (mb / ma - 1)[L], "bias_ref": ba[L], "bias_new": bb[L],
                     "standing_ref": (sa / ma)[L], "standing_new": (sb / ma)[L],
                     "scatter_ref": ((ma - sa) / ma)[L], "scatter_new": ((mb - sb) / ma)[L]}
                res[name][f"{f} {b}"] = {key: np.round(val, 4).tolist() for key, val in r.items()}
                print(f"  {f} {b:5s} bias " + " ".join(f"{x:+.2f}→{y:+.2f}" for x, y in zip(r["bias_ref"], r["bias_new"]))
                      + " | MSE % " + " ".join(f"{100 * x:+.1f}" for x in r["mse_change"]))
                print("              standing² % of the reference MSE "
                      + " ".join(f"{100 * x:.1f}→{100 * y:.1f}" for x, y in zip(r["standing_ref"], r["standing_new"]))
                      + " | scatter % " + " ".join(f"{100 * x:.1f}→{100 * y:.1f}" for x, y in zip(r["scatter_ref"], r["scatter_new"])))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
