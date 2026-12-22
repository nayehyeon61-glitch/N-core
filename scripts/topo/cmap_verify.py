"""Scores of ensemble worlds from their saved fields (design.md §65.12): ensemble-mean rmse, spread and CRPS (fair and
standard) of z500 and t850 on the latitude-weighted grid, per lead and latitude band, with the paired difference to a
reference world (bootstrap over dates, 90 %).

    python -I scripts/topo/cmap_verify.py --ref runs/topo/e12:ip8 --worlds runs/topo/e12cmap:cmap runs/topo/e12cmapT:cmapT
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

LEADS = (0, 2, 4, 6, 9)
LATB = {"all": (0, 91), "0-30": (0, 30), "30-60": (30, 60), "60-90": (60, 91)}


def scores(X, T, lat):
    """X [N, M, D, H, W], T [N, D, H, W] → dict of [N, D] per latitude band."""
    M = X.shape[1]
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(X.shape[-1])[None]
    mean = X.mean(1)
    se = (mean - T) ** 2
    var = X.var(1, ddof=1)
    e1 = np.abs(X - T[:, None]).mean(1)
    pair = np.abs(X[:, :, None] - X[:, None]).sum((1, 2)) / (M * M)
    crps = e1 - 0.5 * pair
    fair = e1 - 0.5 * pair * M / (M - 1)
    out = {}
    for b, (lo, hi) in LATB.items():
        m = ((np.abs(lat) >= lo) & (np.abs(lat) < hi))[:, None] * w
        avg = lambda f: (f * m).sum((-1, -2)) / m.sum()  # noqa: E731
        out[b] = {"mse": avg(se), "var": avg(var), "crps": avg(crps), "fair": avg(fair)}
    return out


def boot(diff, rng, n=2000):
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))


def main():
    global LEADS
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="run_dir:variant")
    ap.add_argument("--worlds", nargs="+", required=True, help="run_dir:variant ...")
    ap.add_argument("--out", default="runs/topo/cmap_verify.json")
    ap.add_argument("--leads", type=int, nargs="+", default=[d + 1 for d in LEADS], help="days shown (those every run has)")
    a = ap.parse_args()
    lat = None
    res = {}
    S = {}
    for spec in [a.ref] + a.worlds:
        d, v = spec.rsplit(":", 1)
        X = np.load(os.path.join(d, f"{v}.fields.npy"), mmap_mode="r")
        T = np.load(os.path.join(d, "truth.fields.npy"), mmap_mode="r")
        H = X.shape[-2]
        lat = np.linspace(-90 + 90 / H, 90 - 90 / H, H)[::-1] if lat is None else lat
        S[v] = {f: scores(np.asarray(X[:, :, :, k], dtype=np.float64), np.asarray(T[:, :, k], dtype=np.float64), lat)
                for k, f in enumerate(("z500", "t850"))}
    ref = a.ref.rsplit(":", 1)[1]
    LEADS = tuple(d - 1 for d in a.leads if d <= min(s["z500"]["all"]["mse"].shape[1] for s in S.values()))
    rng = np.random.default_rng(0)
    for f in ("z500", "t850"):
        for v, s in S.items():
            al = s[f]["all"]
            print(f"{f} {v:6s} rmse(mean) {[round(float(np.sqrt(al['mse'][:, d].mean())), 2) for d in LEADS]} "
                  f"spread {[round(float(np.sqrt(al['var'][:, d].mean())), 2) for d in LEADS]} "
                  f"fairCRPS {[round(float(al['fair'][:, d].mean()), 3) for d in LEADS]}")
            res.setdefault(v, {})[f] = {b: {k: x.mean(0).round(5).tolist() for k, x in s[f][b].items()} for b in LATB}
        for v in S:
            if v == ref:
                continue
            for b in LATB:
                line = f"{f} {b:5s} {v} − {ref} fairCRPS:"
                for d in LEADS:
                    m, lo, hi = boot(S[v][f][b]["fair"][:, d] - S[ref][f][b]["fair"][:, d], rng)
                    line += f" d{d + 1} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    res[v][f][b].setdefault("fair_diff", {})[f"d{d + 1}"] = [m, lo, hi]
                print(line)
            line = f"{f} all   {v} − {ref} mse(mean) / {ref}'s:"
            for d in LEADS:
                m, lo, hi = boot(S[v][f]["all"]["mse"][:, d] - S[ref][f]["all"]["mse"][:, d], rng)
                base = float(S[ref][f]["all"]["mse"][:, d].mean())
                line += f" d{d + 1} {m / base:+.3f} [{lo / base:+.3f}, {hi / base:+.3f}]"
                res[v][f]["all"].setdefault("mse_diff_rel", {})[f"d{d + 1}"] = [m / base, lo / base, hi / base]
            print(line)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
