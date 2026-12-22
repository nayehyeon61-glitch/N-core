"""Is there a loop in time? Sliding-window H1 persistence of the environment waves (design.md §65.15).

The circle on which a phase lives is an H1 class of the sliding-window embedding (Perea & Harer 2015). For the
environment waves (z500 and t850, n 1–5 and 6–12, annual cycle removed) at mesh points per latitude belt, 90-day
segments of ERA5 are embedded with a window of ``--dim`` days, centred and normalised per window, and the longest H1
bar / √3 (1 = a perfect loop) is compared with red noise of the same lag-one correlation (AR(1): no preferred period)
and with a phase-randomised copy (same spectrum, no other structure).

    python -I scripts/topo/phase_loops.py --out runs/topo/phase_loops.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from ripser import ripser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase_test import ENV, Mesh, annual_basis, quadrature  # noqa: E402

BELTS = {"0-20": (0, 20), "30-60 N": (30, 60), "30-60 S": (-60, -30), "60-90": (60, 90)}


def loop(x, dim):
    P = np.stack([x[i:len(x) - dim + 1 + i] for i in range(dim)], 1)
    P = P - P.mean(1, keepdims=True)
    P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
    h1 = ripser(P, maxdim=1)["dgms"][1]
    return float((h1[:, 1] - h1[:, 0]).max() / np.sqrt(3)) if len(h1) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--n", type=int, default=160, help="segments per belt and channel")
    ap.add_argument("--out", default="runs/topo/phase_loops.json")
    a = ap.parse_args()
    M = Mesh(a)
    lev = {int(l): i for i, l in enumerate(np.load(os.path.join(a.data, "static.npz"))["levels"])}
    rng = np.random.default_rng(0)
    out = {}
    for name, var, p in (("z500", "z", 500), ("t850", "t", 850)):
        X = [np.asarray(np.load(os.path.join(a.data, str(y), f"{var}.npy"), mmap_mode="r")[:, lev[p]], np.float64) for y in a.years]
        B = annual_basis(np.concatenate([np.arange(len(x)) for x in X]))
        X = np.concatenate(X)
        X = X - (B @ np.linalg.lstsq(B, X.reshape(len(X), -1), rcond=None)[0]).reshape(X.shape)
        c = M.coef(quadrature(X)[0])
        for lo, hi in ENV:
            w = M.band(c, lo, hi).astype(np.float64)
            for belt, (l0, l1) in BELTS.items():
                lat = np.abs(M.lat) if belt in ("0-20", "60-90") else M.lat
                vs = np.where((lat >= l0) & (lat <= l1))[0]
                s = {"era5": [], "red": [], "same_spectrum": []}
                r1 = []
                for _ in range(a.n):
                    v, t = rng.choice(vs), rng.integers(0, len(w) - 90)
                    x = w[t:t + 90, v]
                    x = (x - x.mean()) / x.std()
                    r = float(np.clip((x[1:] * x[:-1]).mean(), 0, 0.98))
                    r1.append(r)
                    y = np.zeros(90)
                    y[0] = rng.normal()
                    for k in range(1, 90):
                        y[k] = r * y[k - 1] + np.sqrt(1 - r * r) * rng.normal()
                    f = np.fft.rfft(x)
                    ph = np.exp(2j * np.pi * rng.random(len(f)))
                    ph[0] = ph[-1] = 1
                    for k, q in (("era5", x), ("red", y), ("same_spectrum", np.fft.irfft(f * ph, n=90))):
                        s[k].append(loop(q, a.dim))
                e, n0, n1 = (np.array(s[k]) for k in ("era5", "red", "same_spectrum"))
                d = np.array([(e[i] - n0[i]).mean() for i in rng.integers(0, a.n, (2000, a.n))])
                d1 = np.array([(e[i] - n1[i]).mean() for i in rng.integers(0, a.n, (2000, a.n))])
                key = f"{name} n{lo}-{hi} {belt}"
                out[key] = {"era5": e.mean(), "red": n0.mean(), "same_spectrum": n1.mean(), "r1": float(np.mean(r1)),
                            "above_red95": float((e > np.quantile(n0, 0.95)).mean()),
                            "minus_red": np.percentile(d, [5, 95]).tolist(), "minus_spec": np.percentile(d1, [5, 95]).tolist()}
                q = out[key]
                print(f"{key:22s} loop ERA5 {q['era5']:.3f} red noise {q['red']:.3f} same spectrum {q['same_spectrum']:.3f} | "
                      f"ERA5−red [{q['minus_red'][0]:+.3f},{q['minus_red'][1]:+.3f}] ERA5−spec [{q['minus_spec'][0]:+.3f},"
                      f"{q['minus_spec'][1]:+.3f}] | above 95 % of red {100 * q['above_red95']:.0f} % | r1 {q['r1']:.2f}", flush=True)
                json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
