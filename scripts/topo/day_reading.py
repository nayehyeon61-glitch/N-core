"""What the annihilation says in the language of the equations (design.md §65.34).

The least-squares map D[f, x, e₋₁] of ``day_annihilation.py`` has thousands of numbers a degree. This asks how much of it is said
by four, every row on its own, for every degree n:

    e = α (f − x) − a f − s ∂_λ f + ρ e₋₁          (+ ρ′ ē₋₁)

with f what the core hands out after a day, x what the day set out from, e what the day needed and e₋₁ what the day before
needed (anomalies from their yearly cycles):

  α   the core's change over the day is this share too small (< 0: too large, part of what it changes is not there in nature)
  a   the share of what it hands out that has to vanish
  s   how far its waves have to be moved eastward, in degrees of longitude
  ρ   the share of yesterday's need that comes back
  ρ′  the same for what yesterday had needed in the mean of its day: whether it matters when in the day the need arose

Printed by group of rows and band of degrees: the four numbers (fitted on ``--train``), and the share of the error's square left on
the other days by α alone, by the four, with ρ′ too, and by the whole map (read from its log, if ``--law`` is given).

    python scripts/topo/day_reading.py --law f6
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402
from day_annihilation import BANDS, groups  # noqa: E402
from ncore.stochastic.annihilation import Blocks, slices  # noqa: E402
from ncore.stochastic.panel import season  # noqa: E402

ROOT = df.ROOT


def solve(G, H, use):
    """The coefficients of the normal equations ``G`` [K, K], ``H`` [K] with only the terms ``use``."""
    c = np.zeros(len(H))
    c[use] = np.linalg.solve(G[np.ix_(use, use)] + 1e-9 * np.trace(G) * np.eye(len(use)), H[use])
    return c


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--law", help="name of the annihilation whose log tells what the whole map leaves")
    ap.add_argument("--out", default="runs/topo/frame/reading.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    z = df.load(a.collection, ())
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    train = np.isin([d.year for d in dates], a.train)
    S = season([d.timetuple().tm_yday - 1 for d in dates]).astype(np.float64)
    at = slices(z["deg"])
    N, turn = len(at) - 1, Blocks(z["inv"], z["fwd"], z["deg"]).rot
    x, rows = df.rows_of(a.collection, "start", vapour=True)
    e = df.rows_of(a.collection, "err", 3, True)[0]
    f = df.rows_of(a.collection, "truth", 3, True)[0]
    f -= e
    mean = sum(df.rows_of(a.collection, "err", h, True)[0] / 4 for h in range(4))
    for v in (x, e, f, mean):
        df.yearly(v, S, train)
    where = {d: i for i, d in enumerate(dates)}
    prev = np.array([where.get(d - dt.timedelta(days=1), -1) for d in dates])
    ok = prev >= 0
    P = x.shape[1]
    G, H, E = np.zeros((2, N + 1, P, 5, 5)), np.zeros((2, N + 1, P, 5)), np.zeros((2, N + 1, P))
    for k, days in enumerate((np.where(train & ok)[0], np.where(~train & ok)[0])):
        for i in np.array_split(days, -(-len(days) // 64)):
            fi, y = torch.from_numpy(f[i]), torch.from_numpy(e[i])
            c = torch.stack([fi - torch.from_numpy(x[i]), -fi, -turn(fi), torch.from_numpy(e[prev[i]]), torch.from_numpy(mean[prev[i]])], 2)  # [B, P, 5, M]
            for n in range(1, N + 1):
                u, v = c[..., at[n]].double(), y[..., at[n]].double()
                G[k, n] += torch.einsum("bpim,bpjm->pij", u, u).numpy()
                H[k, n] += torch.einsum("bpim,bpm->pi", u, v).numpy()
                E[k, n] += v.square().sum((0, 2)).numpy()
    whole = {}
    if a.law:
        lines = open(os.path.join(ROOT, f"logs/frame/annihilation_{a.law}.log")).read().split("after 24 h")[-1].splitlines()
        whole = {g: re.findall(r"(\d\.\d+) \| \d", line) for g, _ in groups(rows) for line in lines if line.strip().startswith(g)}
    result = {}
    print("α (core's change too small +) · a (has to vanish) · s (° eastward) · ρ (yesterday's need back) | share of the error's square left: α alone, the four, with ρ′, the whole map")
    for g, q in groups(rows):
        line = []
        for b, (lo, hi) in enumerate(BANDS.values()):
            c, left = np.zeros(5), np.zeros(3)
            for r in q:
                gt, ht = G[0, lo:hi + 1, r].sum(0), H[0, lo:hi + 1, r].sum(0)
                gv, hv, ev = G[1, lo:hi + 1, r].sum(0), H[1, lo:hi + 1, r].sum(0), E[1, lo:hi + 1, r].sum()
                w = [solve(gt, ht, use) for use in ([0], [0, 1, 2, 3], [0, 1, 2, 3, 4])]
                c += w[1] / len(q)
                left += [(ev - 2 * v @ hv + v @ gv @ v) / ev / len(q) for v in w]
            result[f"{g} {list(BANDS)[b]}"] = {"alpha": c[0], "a": c[1], "s_deg": float(np.degrees(c[2])), "rho": c[3], "left by alpha": left[0], "left by four": left[1], "left by five": left[2]}
            line.append(f"{c[0]:+.2f} {c[1]:+.2f} {np.degrees(c[2]):+.2f}° {c[3]:+.2f} | {left[0]:.2f} {left[1]:.2f} {left[2]:.2f} {whole[g][b] if g in whole else ''}")
        print(f"  {g:9s} " + "    ".join(line), flush=True)
    json.dump(result, open(os.path.join(ROOT, a.out), "w"), indent=1)


if __name__ == "__main__":
    main()
