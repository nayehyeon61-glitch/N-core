#!/usr/bin/env python
"""The two layers of the board, checked on ERA5 (design.md §65.26).

Layer 1 is a probability. The state is split by scale, X = P†X_L + (I − P†P)Z: the large scales X_L (the degrees
below ``--cut``) are kept as they are, and what the core smears (the degrees from ``--cut`` on) is a random field Z
that changes nothing of X_L, P(I − P†P)Z = 0. Layer 2 is the topology on that probability: the pairs of X_L + Z.

`surrogate` asks whether the pairs of the atmosphere are the pairs of its large scales plus a noise of the right
SHAPE. The small scales of ERA5's anomaly are replaced by

  large      nothing (what a board on a smeared state sees)
  spectrum   a stationary isotropic Gaussian field with the spectrum of ERA5's small scales
  place      … with the amplitude of every place and season (mean and annual cycle of the local variance)
  envelope   … with the amplitude ERA5's own small scales have around every vertex on that day
  other      ERA5's small scales of the same season of another year (all of their structure, none of today's)

and the pairs of every row are counted by depth (persistence over the local standard deviation of the row).
What "place" already gives is the part of the topology that the shape of a Gaussian noise fixes; what only
"envelope" gives is the part a state-dependent amplitude adds; what only "other" gives is structure a Gaussian
noise does not have; and what none gives is tied to today's large scales in another way.

  python scripts/topo/dual_structure.py surrogate --out runs/topo/dual
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import pair_target as pt  # noqa: E402

VARIANTS = ["truth", "large", "spectrum", "place", "envelope", "other"]
RANDOM = {"spectrum", "place", "envelope"}
EDGES = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, float("inf")]
SMOOTH = 8  # the envelope: the square of the small scales under a heat kernel of this degree


def era5(a, pc):
    """ERA5's anomaly of every day of every collection in the modes of the board, float32 [T, R, M], with the
    0-based day of the year of every day."""
    R = len(pc.row_idx)
    out = []
    for c in a.collections:
        _, X, inv_c, days, _ = pt.collection(c)
        to_board = torch.as_tensor(inv_c) @ pc.fwd  # the collection's modes → the board's
        cx = torch.as_tensor(np.asarray(X[:, 0, :R], dtype=np.float64)) @ to_board
        doy, basis = pt.season(days)
        out.append((cx.float(), doy, torch.as_tensor(basis)))
    return out


def shape_of_small(data, pc, small, deg):
    """(variance of a small-scale coefficient by row and mode, isotropic [R, M]; mean and annual cycle of the local
    variance of the small scales [3, R, V]; the local variance of the stationary surrogate [R, V])."""
    R, M = data[0][0].shape[1:]
    n_max = int(deg.max()) + 1
    sq, S, rhs = torch.zeros(R, M, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64), 0
    T = 0
    for cx, _, basis in data:
        z = cx.double() * small
        sq += z.square().sum(0)
        T += len(z)
        for i in range(0, len(z), 64):
            f2 = (z[i:i + 64] @ pc.inv).square()  # [t, R, V]
            rhs = rhs + torch.einsum("ts,trv->srv", basis[i:i + 64], f2)
        S += basis.T @ basis
    by_deg = torch.zeros(R, n_max, dtype=torch.float64).index_add_(1, deg, sq / T)
    by_deg = by_deg / torch.bincount(deg, minlength=n_max).clamp_min(1)
    var_m = by_deg[:, deg] * small
    place = torch.linalg.solve(S, rhs.reshape(3, -1)).reshape(rhs.shape)
    return var_m, place, var_m @ pc.inv.square()


def count(pc, f, hist, daily, k, j0):
    """Add the pairs of the fields ``f`` [B, R, V] to variant ``k``: by sign, row and depth (number and depth sum),
    and the number of pairs deeper than one standard deviation of every day and row."""
    B, R, V = f.shape
    edges = torch.tensor(EDGES[1:-1], dtype=torch.float64)
    for s, sign in enumerate((1.0, -1.0)):
        t = pc.forest.lows(sign * f.reshape(B * R, V))
        fin = ~t.alive
        p = pc.row_idx[t.field % R][fin]
        depth = (t.pers / pc.scale[pc.row_idx[t.field % R], t.vertex])[fin]
        cell = (s * R + p) * (len(EDGES) - 1) + torch.bucketize(depth, edges, right=True)
        n = 2 * R * (len(EDGES) - 1)
        hist[k, 0] += torch.bincount(cell, minlength=n).view(2, R, -1)
        hist[k, 1] += torch.bincount(cell, weights=depth, minlength=n).view(2, R, -1)
        day = torch.div(t.field, R, rounding_mode="floor")[fin] + j0
        deep = depth >= 1.0
        daily[k, s].view(-1).index_add_(0, (day * R + p)[deep], torch.ones(int(deep.sum()), dtype=torch.float64))


def surrogate(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    small = (deg >= a.cut).double()
    heat = torch.exp(-(deg * (deg + 1)).double() / (SMOOTH * (SMOOTH + 1)))
    R = len(pc.row_idx)
    data = era5(a, pc)
    var_m, place, var_s0 = shape_of_small(data, pc, small, deg)
    env_s0 = ((var_s0 @ pc.fwd) * heat) @ pc.inv
    print(f"ERA5: {sum(len(d[0]) for d in data)} days; small scales hold "
          f"{float((var_m.sum(1) / torch.stack([d[0].double().square().mean(0).sum(1) for d in data]).mean(0)).mean()):.2f}"
          " of the variance of the coefficients", flush=True)

    days = [np.arange(0, len(d[0]), a.every) for d in data]
    n_days = sum(len(d) for d in days)
    hist = torch.zeros(len(VARIANTS), 2, 2, R, len(EDGES) - 1, dtype=torch.float64)  # variant, number | depth, sign
    daily = torch.zeros(len(VARIANTS), 2, n_days, R, dtype=torch.float64)
    kept = torch.zeros(len(VARIANTS), R, dtype=torch.float64)  # variance of the small scales put in, over ERA5's
    t0, j0 = time.time(), 0
    for ci, (cx, doy, basis) in enumerate(data):
        other, doy_o, _ = data[(ci + 1) % len(data)]
        for i0 in range(0, len(days[ci]), a.days):
            ii = days[ci][i0:i0 + a.days]
            x = cx[ii].double()
            xl, xs = (x * (1 - small)) @ pc.inv, (x * small) @ pc.inv
            env = (((xs.square() @ pc.fwd) * heat) @ pc.inv).clamp_min(0)
            var_here = torch.einsum("ts,srv->trv", basis[ii], place).clamp_min(0)
            near = [int(np.argmin(np.abs((doy_o - doy[i] - np.random.randint(-10, 11) + 182.6) % 365.25 - 182.6)))
                    for i in ii]
            for k, name in enumerate(VARIANTS):
                for _ in range(a.draws if name in RANDOM else 1):
                    if name == "truth":
                        s = xs
                    elif name == "large":
                        s = torch.zeros_like(xs)
                    elif name == "other":
                        s = (other[near].double() * small) @ pc.inv
                    else:
                        s = (torch.randn(len(ii), R, len(deg), dtype=torch.float64) * var_m.sqrt()) @ pc.inv
                        if name == "place":
                            s = s * (var_here / var_s0).sqrt()
                        elif name == "envelope":
                            s = s * (env / env_s0).sqrt()
                        if name != "spectrum":  # back into the small scales alone: P(I − P†P)Z = 0
                            s = ((s @ pc.fwd) * small) @ pc.inv
                    kept[k] += s.square().mean((0, 2)) / xs.square().mean((0, 2)) * len(ii)
                    count(pc, xl + s, hist, daily, k, j0)
            j0 += len(ii)
            if a.verbose:
                print(f"collection {ci}: {i0 + len(ii)}/{len(days[ci])} days, {time.time() - t0:.0f} s", flush=True)

    draws = torch.tensor([a.draws if v in RANDOM else 1 for v in VARIANTS], dtype=torch.float64)
    hist = hist / (draws.view(-1, 1, 1, 1, 1) * n_days)
    daily = daily / draws.view(-1, 1, 1, 1)
    kept = kept / (draws.view(-1, 1) * n_days)
    L = R // 2
    groups = {"zeta top": range(0, 3), "zeta troposphere": range(3, 10), "zeta near ground": range(10, L),
              "T top": range(L, L + 3), "T troposphere": range(L + 3, L + 10), "T near ground": range(L + 10, R)}
    out = {"cut": a.cut, "edges": EDGES[:-1], "days": n_days, "draws": a.draws, "variants": VARIANTS, "groups": {}}
    for name, rows in groups.items():
        rows = list(rows)
        h = hist[:, :, :, rows].mean(3)  # [variant, number | depth, sign, bin] per field
        both = h[:, 0].sum(1)
        d = daily[:, :, :, rows].sum(1)  # [variant, day, row]: lows + highs deeper than 1
        track = [float(np.mean([np.corrcoef(d[k, :, r].numpy(), d[0, :, r].numpy())[0, 1] for r in range(len(rows))]))
                 for k in range(len(VARIANTS))]
        out["groups"][name] = {
            "pairs_per_field": {v: both[k].tolist() for k, v in enumerate(VARIANTS)},
            "lows_over_highs": {v: (h[k, 0, 0] / h[k, 0, 1].clamp_min(1e-9)).tolist() for k, v in enumerate(VARIANTS)},
            "depth_sum": {v: float(h[k, 1].sum()) for k, v in enumerate(VARIANTS)},
            "deeper_than_1": {v: float(both[k, 4:].sum()) for k, v in enumerate(VARIANTS)},
            "day_to_day": {v: track[k] for k, v in enumerate(VARIANTS)},
            "small_variance_kept": {v: float(kept[k, rows].mean()) for k, v in enumerate(VARIANTS)}}
        print(f"\n{name}: pairs per field by depth (from {EDGES[:-1]}), then deeper than 1 | lows/highs deeper than 1 "
              "| day-to-day correlation with ERA5 | small variance kept")
        for k, v in enumerate(VARIANTS):
            lh = float(h[k, 0, 0, 4:].sum() / h[k, 0, 1, 4:].sum().clamp_min(1e-9))
            print(f"  {v:9s} " + " ".join(f"{float(c):6.1f}" for c in both[k]) + f" | {float(both[k, 4:].sum()):6.2f} "
                  f"({float(both[k, 4:].sum() / both[0, 4:].sum()):.2f}) | {lh:.2f} | {track[k]:.2f} | "
                  f"{float(kept[k, rows].mean()):.2f}")
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    with open(os.path.join(ROOT, a.out, "surrogate.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["surrogate"])
    ap.add_argument("--out", default="runs/topo/dual")
    ap.add_argument("--collections", nargs="+", default=pt.COLLECTIONS)
    ap.add_argument("--geo", default="runs/topo/turnover/geo.npz")
    ap.add_argument("--tables", default="runs/topo/memory_all/ph_level.pt")
    ap.add_argument("--cut", type=int, default=13, help="the first degree of the small scales")
    ap.add_argument("--every", type=int, default=3, help="every this many days of a collection")
    ap.add_argument("--days", type=int, default=8, help="days per batch")
    ap.add_argument("--draws", type=int, default=2, help="draws of every random surrogate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    np.random.seed(a.seed)
    {"surrogate": surrogate}[a.cmd](a)


if __name__ == "__main__":
    main()
