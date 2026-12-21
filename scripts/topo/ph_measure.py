"""Persistence diagrams of forecasts against ERA5 (design.md §65.2): are structures created and annihilated right?

Reads the member fields kept by ``ito_exchange.py --save-fields`` and, per world, lead day and channel, counts the
lows and highs (0-dimensional lower-star persistence of f and of −f on the triangulated grid) above a persistence
threshold, sums their persistence, and measures the sliced Wasserstein distance of the forecast's diagram to ERA5's.
Rows: every member ("member"), the ensemble mean field ("mean"), and two references: ERA5 against ERA5 of a
different date of the set ("clim" = the distance of two unrelated states of the same climate) and against the
initial state ("persist").

    python -I scripts/topo/ph_measure.py --run runs/topo/e12 --worlds pure law ip8 --out runs/topo/e12/ph.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.manifold.persistence import diagram, grid_edges, sliced_wasserstein  # noqa: E402


def stats(f: np.ndarray, E: np.ndarray, thr: float):
    """Diagrams (lows, highs) of one field [H, W] and their summary."""
    x = torch.as_tensor(f.reshape(-1), dtype=torch.float64)
    lo, hi = diagram(x, E, 1.0)[0], diagram(x, E, -1.0)[0]
    out = {}
    for k, D in (("low", lo), ("high", hi)):
        p = (D[:, 1] - D[:, 0]).numpy()
        out[k] = {"n": int((p > thr).sum()), "total": float(p[p > thr].sum()), "max": float(p.max() if len(p) else 0),
                  "noise_n": int((p <= thr).sum())}
    return (lo, hi), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--worlds", nargs="+", required=True)
    ap.add_argument("--channels", nargs="+", default=["z500", "t850"])
    ap.add_argument("--thr", nargs="+", type=float, default=[200.0, 1.0],
                    help="persistence threshold per channel (z500 in m²/s²: 200 ≈ 20 m; t850 in K)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truth = np.load(os.path.join(a.run, "truth.fields.npy"), mmap_mode="r")  # [N, D, K, H, W]
    N, D, K, H, W = truth.shape
    E = grid_edges(H, W)
    res = {"meta": {"channels": a.channels, "thr": a.thr, "N": N, "D": D}}

    def summarise(rows):  # list over (ic, …) of dicts → mean per key
        keys = rows[0].keys()
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    tdiag = {}
    tr = {c: [[] for _ in range(D)] for c in a.channels}
    for ci, c in enumerate(a.channels):
        for i in range(N):
            for d in range(D):
                dg, st = stats(truth[i, d, ci], E, a.thr[ci])
                tdiag[c, i, d] = dg
                tr[c][d].append({f"{k}_{q}": st[k][q] for k in st for q in st[k]})
    res["era5"] = {c: [summarise(tr[c][d]) for d in range(D)] for c in a.channels}
    # references: two unrelated dates of the same climate; persistence forecast (day d against day 0 of the lead)
    ref = {c: [] for c in a.channels}
    for c in a.channels:
        for d in range(D):
            cl = [float(sliced_wasserstein(tdiag[c, i, d][s], tdiag[c, (i + 1) % N, d][s])) for i in range(N)
                  for s in (0, 1)]
            pe = [float(sliced_wasserstein(tdiag[c, i, d][s], tdiag[c, i, 0][s])) for i in range(N) for s in (0, 1)]
            ref[c].append({"sw_clim": float(np.mean(cl)), "sw_persist_from_d1": float(np.mean(pe))})
    res["reference"] = ref
    for wname in a.worlds:
        F = np.load(os.path.join(a.run, f"{wname}.fields.npy"), mmap_mode="r")  # [N, M, D, K, H, W]
        M = F.shape[1]
        res[wname] = {}
        for ci, c in enumerate(a.channels):
            per_day = []
            for d in range(D):
                rows_m, rows_e = [], []
                for i in range(N):
                    for m in range(M):
                        dg, st = stats(F[i, m, d, ci], E, a.thr[ci])
                        r = {f"{k}_{q}": st[k][q] for k in st for q in st[k]}
                        r["sw"] = float(np.mean([float(sliced_wasserstein(dg[s], tdiag[c, i, d][s])) for s in (0, 1)]))
                        rows_m.append(r)
                    if M > 1:
                        dg, st = stats(np.asarray(F[i, :, d, ci]).mean(0), E, a.thr[ci])
                        r = {f"{k}_{q}": st[k][q] for k in st for q in st[k]}
                        r["sw"] = float(np.mean([float(sliced_wasserstein(dg[s], tdiag[c, i, d][s])) for s in (0, 1)]))
                        rows_e.append(r)
                per_day.append({"member": summarise(rows_m), **({"mean": summarise(rows_e)} if rows_e else {})})
            res[wname][c] = per_day
    json.dump(res, open(a.out, "w"), indent=1)
    for ci, c in enumerate(a.channels):
        print(f"\n{c} (threshold {a.thr[ci]}): n lows / n highs / total persistence (lows+highs) / SW to ERA5")
        for d in (0, 2, 4, 6, 9):
            if d >= D:
                continue
            t = res["era5"][c][d]
            line = [f"d{d + 1}: ERA5 {t['low_n']:.1f}/{t['high_n']:.1f}/{t['low_total'] + t['high_total']:.0f} "
                    f"(SW clim {ref[c][d]['sw_clim']:.0f})"]
            for wname in a.worlds:
                for kind, r in res[wname][c][d].items():
                    line.append(f"{wname}.{kind} {r['low_n']:.1f}/{r['high_n']:.1f}/"
                                f"{r['low_total'] + r['high_total']:.0f}/{r['sw']:.0f}")
            print(" | ".join(line))


if __name__ == "__main__":
    main()
