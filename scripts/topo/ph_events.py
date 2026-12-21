"""Births and deaths of structures from one day to the next (design.md §65.6): is the lost structure count a
genesis deficit or a lysis excess?

For each day the lows (and highs) of z500 with persistence above the threshold are taken with the position of their
centre vertex; a structure of day d is the same as one of day d+1 if their centres are within ``--radius`` km
(greedy matching by distance, deepest first). Unmatched on day d+1 = created (genesis), unmatched on day d = annihilated
(lysis). Rates per day, for ERA5 (truth.fields, the consecutive days of the forecast window) and for every world.

    python -I scripts/topo/ph_events.py --run runs/topo/e12 --worlds pure law --out runs/topo/e12/events.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.manifold.persistence import diagram, grid_edges  # noqa: E402


def structures(f, E, xyz, thr, sign):
    D, pairs = diagram(torch.as_tensor(np.asarray(f, dtype=np.float64).reshape(-1)), E, sign, thr)
    return xyz[pairs[:, 0]] if len(pairs) else np.zeros((0, 3)), (D[:, 1] - D[:, 0]).numpy()


def match(a, b, rad):
    """Number of matched pairs between centre sets a, b (unit vectors), greedy by distance below rad (radians)."""
    if len(a) == 0 or len(b) == 0:
        return 0
    d = np.arccos(np.clip(a @ b.T, -1, 1))
    n, used_a, used_b = 0, set(), set()
    for k in np.argsort(d, axis=None):
        i, j = divmod(int(k), d.shape[1])
        if d[i, j] > rad:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i), used_b.add(j)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--worlds", nargs="+", required=True)
    ap.add_argument("--channel", type=int, default=0, help="index in the saved channels (0 = z500)")
    ap.add_argument("--thr", type=float, default=200.0)
    ap.add_argument("--radius", type=float, default=1000.0, help="km a centre may move in a day")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truth = np.load(os.path.join(a.run, "truth.fields.npy"), mmap_mode="r")  # [N, D, K, H, W]
    N, D, K, H, W = truth.shape
    E = grid_edges(H, W)
    lat = np.deg2rad(np.linspace(-87.1875, 87.1875, H))  # the 5.625° grid of the data
    lon = np.deg2rad(np.arange(W) * 360.0 / W)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    rad = a.radius / 6371.0

    def events(seq):
        """seq [D, H, W] → per kind: count per day, births and deaths per transition."""
        out = {}
        for kind, s in (("low", 1.0), ("high", -1.0)):
            c = [structures(seq[d], E, xyz, a.thr, s)[0] for d in range(len(seq))]
            n = [len(x) for x in c]
            m = [match(c[d], c[d + 1], rad) for d in range(len(seq) - 1)]
            out[kind] = {"n": n, "birth": [n[d + 1] - m[d] for d in range(len(m))],
                         "death": [n[d] - m[d] for d in range(len(m))]}
        return out

    res = {"meta": {"thr": a.thr, "radius_km": a.radius}}
    rows = {"era5": [events(np.asarray(truth[i, :, a.channel])) for i in range(N)]}
    for w in a.worlds:
        F = np.load(os.path.join(a.run, f"{w}.fields.npy"), mmap_mode="r")  # [N, M, D, K, H, W]
        rows[w] = [events(np.asarray(F[i, m, :, a.channel])) for i in range(N) for m in range(F.shape[1])]
    for name, rr in rows.items():
        res[name] = {}
        for kind in ("low", "high"):
            b = np.array([r[kind]["birth"] for r in rr], float)
            dd = np.array([r[kind]["death"] for r in rr], float)
            n = np.array([r[kind]["n"] for r in rr], float)
            res[name][kind] = {"n": n.mean(0).round(2).tolist(), "birth": b.mean(0).round(2).tolist(),
                               "death": dd.mean(0).round(2).tolist()}
    json.dump(res, open(a.out, "w"), indent=1)
    for kind in ("low", "high"):
        print(f"\n{kind}s: births / deaths per day, mean over transitions d1→2 … d9→10 (and d1→2 … d3→4)")
        for name in rows:
            r = res[name][kind]
            print(f"{name:6s} birth {np.mean(r['birth']):.2f} ({np.mean(r['birth'][:3]):.2f})  death "
                  f"{np.mean(r['death']):.2f} ({np.mean(r['death'][:3]):.2f})  n d1 {r['n'][0]:.1f} d10 {r['n'][-1]:.1f}")


if __name__ == "__main__":
    main()
