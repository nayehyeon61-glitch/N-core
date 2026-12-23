"""The level of the attractor: how much structure ERA5 holds in every band, variable, layer, place and season
(design.md §65.23)

The controller of ``ncore/stochastic/attractor.py`` compares the energy that a member of the ensemble holds in a band
of a row of the Π field's state (ζ and T on the 13 layers, ln pₛ) with the energy that the atmosphere holds there.
This script makes that reference from the start states of the collections of ``residual_memory.py collect --state``
(ERA5 after the model's own initialisation, in the layout and on the modes of the Π field, three years):

    level[c, b, p, v]   the mean (c = 0) and the annual cycle (cos, sin of the day of the year) of x′_{b,p}(v)², the
                        square of the band b of row p of the anomaly at vertex v, smoothed with a heat kernel
    mean_log, sd_log, ar1 [b, p, k]   the reference model of the controller, from ERA5 itself: the logarithm u of
                        the ratio Σ_v w_k E / Σ_v w_k E* of a class k of the cover (hats over |latitude| ×
                        hemisphere) wanders about its mean with this standard deviation and returns to it with this
                        day-to-day correlation: u(t+1) − m = a (u(t) − m) + noise. That is weather: what a controller
                        must leave alone. The script also checks whether the return is linear (it prints the share of
                        the variance of the day's change explained on a year left out by the line and by a cubic).

    python -I scripts/topo/attractor_level.py --out runs/topo/memory_all/attractor_level.pt
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/topo"))
import turnover_probe as tp  # noqa: E402

BANDS = [(6, 12), (13, 20), (21, 30)]
LAT_NODES = [0.0, 30.0, 60.0, 90.0]


def classes(lat, nodes=LAT_NODES):
    """The partition of unity of the cover [K, V]: hats over |latitude| at the nodes, for each hemisphere (first
    the southern classes, then the northern)."""
    al = np.abs(np.rad2deg(lat))
    hats = np.stack([np.interp(al, nodes, np.eye(len(nodes))[k]) for k in range(len(nodes))])  # [n, V]
    north = (lat >= 0).astype(np.float64)
    return np.concatenate([hats * (1 - north), hats * north])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/memory_all/attractor_level.pt"))
    ap.add_argument("--geo", default=os.path.join(ROOT, "runs/topo/turnover"), help="directory of geo.npz")
    ap.add_argument("--collections", nargs="+", default=tp.COLLECTIONS)
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/law.arg"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--smooth", type=int, default=tp.SMOOTH)
    ap.add_argument("--floor", type=float, default=0.2, help="the level never falls under this share of its annual mean")
    a = ap.parse_args()
    g = tp.geometry(argparse.Namespace(out=a.geo, world=a.world, data=a.data))
    M = tp.Mesh(g)
    area = g["area"].astype(np.float64)
    W = classes(M.lat)  # [K, V]
    E_all, S_all = [], []
    Sbb = np.zeros((3, 3))
    SbE = None
    for c in a.collections:
        Z = np.load(os.path.join(ROOT, c, "residual.npz"), allow_pickle=True)
        X = np.load(os.path.join(ROOT, c, "state_reg.npy"), mmap_mode="r")
        inv = Z["inv"].astype(np.float64)
        days = [dt.date.fromisoformat(str(d)) - dt.timedelta(days=1) for d in Z["dates"]]  # the start days
        doy = np.array([(d - dt.date(d.year, 1, 1)).days for d in days])  # 0-based, as ``pifield.season_basis``
        ang = 2 * np.pi * doy / 365.25
        seas = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)  # [T, 3]
        x = np.asarray(X[:, 0], dtype=np.float64) @ inv  # the anomaly on the vertices [T, P, V]
        E = np.stack([M.band(x, lo, hi) ** 2 for lo, hi in BANDS], 1)  # [T, nb, P, V]
        Sbb += seas.T @ seas
        SbE = np.einsum("tc,tbpv->cbpv", seas, E) + (0 if SbE is None else SbE)
        E_all.append(np.einsum("kv,tbpv->tbpk", W * area, E).astype(np.float64))  # the class sums of the energy
        S_all.append(seas)
        print(os.path.basename(c.rstrip("/")), E.shape, flush=True)
        del x, E
    coef = np.einsum("cd,dbpv->cbpv", np.linalg.inv(Sbb), SbE)
    coef = M.smooth(coef, a.smooth)  # along the vertices
    coef[0] = np.maximum(coef[0], 1e-3 * coef[0].mean(-1, keepdims=True))
    # how much the class ratio wanders in ERA5 itself
    # the class ratios of ERA5 itself, with the level floored class by class as the controller does it
    levK = np.einsum("kv,cbpv->cbpk", W * area, coef)
    logs = [np.log(E_k / np.maximum(np.einsum("tc,cbpk->tbpk", seas, levK), a.floor * levK[0][None]))
            for E_k, seas in zip(E_all, S_all)]
    years = logs  # one array [T, nb, P, K] per collection (consecutive days)
    logs = np.concatenate(years)
    m, sd = logs.mean(0), logs.std(0)
    z = [(y - m) / sd for y in years]
    ar1 = sum((y[1:] * y[:-1]).sum(0) for y in z) / sum((y[:-1] ** 2).sum(0) for y in z)  # [nb, P, K]
    out = {"level": torch.as_tensor(coef, dtype=torch.float32), "bands": [list(b) for b in BANDS], "lat_nodes": LAT_NODES,
           "floor": a.floor, "mean_log": torch.as_tensor(m, dtype=torch.float32),
           "sd_log": torch.as_tensor(sd, dtype=torch.float32), "ar1": torch.as_tensor(ar1, dtype=torch.float32),
           "smooth": a.smooth, "collections": [os.path.basename(c.rstrip("/")) for c in a.collections]}
    torch.save(out, a.out)
    # is the return to the level a line? the day's change of the standardised ratio against the ratio, on a year
    # left out: the line a z and the cubic c₁ z + c₂ z² + c₃ z³ (pooled over rows and classes of a band and field)
    L = (coef.shape[2] - 1) // 2
    groups = {"zeta": slice(0, L), "temp": slice(L, 2 * L), "lnps": slice(2 * L, 2 * L + 1)}
    for bi, b in enumerate(BANDS):
        line = f"n{b[0]}-{b[1]}: "
        for f, rows in groups.items():
            r2 = np.zeros(2)
            for k in range(len(z)):
                fit = [np.stack([y[:-1, bi, rows].ravel(), (y[1:, bi, rows] - y[:-1, bi, rows]).ravel()]) for i, y in
                       enumerate(z) if i != k]
                x, d = np.concatenate([q[0] for q in fit]), np.concatenate([q[1] for q in fit])
                xt, dt_ = z[k][:-1, bi, rows].ravel(), (z[k][1:, bi, rows] - z[k][:-1, bi, rows]).ravel()
                for j, deg in enumerate((1, 3)):
                    A = np.stack([x ** q for q in range(1, deg + 1)], 1)
                    c = np.linalg.lstsq(A, d, rcond=None)[0]
                    r2[j] += (1 - ((dt_ - np.stack([xt ** q for q in range(1, deg + 1)], 1) @ c) ** 2).sum() / (dt_ ** 2).sum()) / len(z)
            line += (f"{f} sd {np.median(sd[bi, rows]):.2f} return in {-1 / np.log(np.median(ar1[bi, rows])):.1f} d "
                     f"(R² line {r2[0]:.3f} cubic {r2[1]:.3f}) | ")
        print(line)
    # the reference path against ERA5 itself: the standard score e of the ratio `lag` days after a start, which the
    # controller holds at mean 0 and variance 1 (eps: the tube's width at the start, as in AttractorControl)
    eps = 0.5
    for bi, b in enumerate(BANDS):
        line = f"n{b[0]}-{b[1]} score of ERA5 after 1/3/5/10 d, mean and variance: "
        for f, rows in groups.items():
            out = []
            for lag in (1, 3, 5, 10):
                at = ar1[bi, rows] ** lag
                e = np.concatenate([(y[lag:, bi, rows] - y[:-lag, bi, rows] * at) / np.sqrt(1 - (1 - eps**2) * at * at)
                                    for y in z])
                out.append(f"{e.mean():+.2f}/{e.var():.2f}")
            line += f"{f} " + " ".join(out) + " | "
        print(line)
    print("saved", a.out)


if __name__ == "__main__":
    main()
