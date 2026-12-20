"""What a small ensemble's mean error is made of (design.md §62.20): the centre and the sampling noise.

The error of the mean of N members is not a property of the world alone. With members x_i = μ + δ_i (μ the mean of
infinitely many members, Var δ = V the spread²),

    MSE(mean of N) = |μ − truth|² + V / N,

so a world whose members vary less has a smaller N-member-mean error even when its centre μ is no better. From the
per-date errors of ``scripts/ito_exchange.py`` (``z500_mse_member_ic``, ``z500_mse_mean_ic``) this script estimates,
without bias and per start date,

    spread² V  = (MSE_member − MSE_mean) · N / (N − 1),
    centre²    = MSE_mean − V / N = (N · MSE_mean − MSE_member) / (N − 1),

i.e. the error the ensemble mean would have with many members. For a reliable ensemble the truth is one more member:
centre² = V, MSE(mean of N) = V (N + 1) / N (Fortin et al. 2014, J. Hydrometeor. 15, 1708). The ratio spread / centre
is the calibration (1 = reliable, < 1 too little spread), and centre · √((N + 1) / N) is the N-member mean error the
same centre would have with a reliable spread.

    python -I scripts/discovery/ens_centre.py runs/ens/e12/result.json --base ip8 --names eq eqf \
        [--record docs/results/pifield/eval_2018_v6do.json:v6do:4] [--json out.json]

``--record FILE:NAME:STRIDE`` adds a world of another result file on every STRIDE-th of its dates (the same dates as
this file's when the screens were made with the same --n-ics and --ic-stride). Differences are of the RMSE over the
dates, with a paired bootstrap over the dates (95 %).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

DAYS = (0, 2, 4, 6, 9)


def parts(v: dict, sl=slice(None)) -> dict:
    n = v["members"]
    mem, mean = np.asarray(v["z500_mse_member_ic"])[sl], np.asarray(v["z500_mse_mean_ic"])[sl]
    var = (mem - mean) * n / (n - 1)
    return {"members": n, "member": mem, "mean": mean, "spread": var, "centre": mean - var / n}


def rm(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(x.mean(0), 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--base", required=True)
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--record", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    res = json.load(open(a.result))
    W = {k: parts(res[k]) for k in [a.base] + a.names}
    if a.record:
        f, name, stride = a.record.split(":")
        W[name] = parts(json.load(open(f))[name], slice(None, None, int(stride)))
    rng = np.random.default_rng(0)
    out = {}
    days = [d for d in DAYS if d < W[a.base]["mean"].shape[1]]
    print("z500 (m) on day " + ", ".join(str(d + 1) for d in days) + f"; {W[a.base]['mean'].shape[0]} dates")
    for k, p in W.items():
        n = p["members"]
        cen, spr = rm(p["centre"]), rm(p["spread"])
        out[k] = {"members": n, "rmse_mean": rm(p["mean"]).tolist(), "rmse_member": rm(p["member"]).tolist(),
                  "spread": spr.tolist(), "centre": cen.tolist(), "spread_over_centre": (spr / cen).tolist(),
                  "mean_if_reliable": (cen * np.sqrt((n + 1) / n)).tolist()}
        print(f"{k:>6s} (N = {n})")
        for tag, x in (("mean of N", rm(p["mean"])), ("member", rm(p["member"])), ("spread", spr), ("centre", cen),
                       ("spread/centre", spr / cen), ("mean if reliable", cen * np.sqrt((n + 1) / n))):
            fmt = "{:7.3f}" if tag == "spread/centre" else "{:7.1f}"
            print(f"   {tag:17s}" + " ".join(fmt.format(x[d]) for d in days))
    base = W[a.base]
    nd = base["mean"].shape[0]
    for k, p in W.items():
        if k == a.base or p["mean"].shape[0] != nd:
            continue
        out[k]["vs_" + a.base] = {}
        print(f"{k} − {a.base}")
        for tag in ("mean", "member", "spread", "centre"):
            d0 = rm(p[tag]) - rm(base[tag])
            bs = []
            for _ in range(a.boot):
                i = rng.integers(0, nd, nd)
                bs.append(rm(p[tag][i]) - rm(base[tag][i]))
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            out[k]["vs_" + a.base][tag] = {"diff": d0.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
            print(f"   {tag:8s}" + "  ".join(f"d{d + 1} {d0[d]:+6.1f} [{lo[d]:+6.1f}, {hi[d]:+6.1f}]" for d in days))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
