"""Fit the heat field's ε table (ncore/physics/heat.py, design.md §23).

ε(φ, p, ↑/↓, land/sea) is the share of the vertical warming of eddies, (S_p ω)*, that diabatic heating cancels. Two
estimates, both from eddy (zonal-departure) parts on the 5.625° pressure levels:

  physical  (ERA5 2015–2017): the apparent heat source of the one-day budget, Q₁* = −ε (S_p ω)* + rest
            (Yanai et al. 1973). Error in ω enters Q₁ with the opposite sign, so this estimate leans towards 1.
  consistent (core v6, 2014): the core's one-day temperature error against ERA5, r* = T*_ERA5(d+1) − T*_core(d+1),
            regressed on the core's own vertical warming over that day, so ε is what the core is missing.

    python scripts/heat_field_fit.py --core-fit runs/kg3/fit_core/v6.mean.npy --out docs/results/heat/heat_field.pt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heat_flow as hf  # noqa: E402

P_FIT = [200, 250, 300, 400, 500, 600, 700, 850, 925]
EDGES = np.linspace(-90, 90, 17)  # 11.25° bins (two grid rows)


def accum(S, X, Y, ok, up, land):
    """Add sums of eddy X, Y [N, K, H, W] into S [nb, K, 2 sign, 2 surface, 6]."""
    for b in range(len(EDGES) - 1):
        rows = (hf.LAT >= EDGES[b]) & (hf.LAT < EDGES[b + 1])
        for k in range(X.shape[1]):
            for si, sel in enumerate((up[:, k], ~up[:, k])):
                for li, lm in enumerate((~land, land)):
                    m = ok[:, k] & sel & rows[:, None] & lm
                    x, y = X[:, k][m], Y[:, k][m]
                    S[b, k, si, li] += [m.sum(), x.sum(), y.sum(), (x * x).sum(), (x * y).sum(), (y * y).sum()]


def solve(S, prior=0.0, n_min=200):
    """ε = −cov(X, Y)/var(X) with shrinkage of thin cells to the band's sea value, and the correlation."""
    n, sx, sy, sxx, sxy, syy = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cxx = sxx / n - (sx / n) ** 2
        cxy = sxy / n - sx * sy / n ** 2
        cyy = syy / n - (sy / n) ** 2
        eps = -cxy / cxx
        r = -cxy / np.sqrt(cxx * cyy)
    eps = np.where(n >= n_min, eps, np.nan)
    return eps, r, n


def fill(eps):
    """Fill missing cells: land ← sea of the bin, then neighbouring bins; clip to [0, 1]."""
    e = eps.copy()
    e[..., 1] = np.where(np.isnan(e[..., 1]), e[..., 0], e[..., 1])
    for _ in range(4):
        for b in range(e.shape[0]):
            bad = np.isnan(e[b])
            if bad.any():
                nb = [e[j] for j in (b - 1, b + 1) if 0 <= j < e.shape[0]]
                e[b] = np.where(bad, np.nanmean(nb, 0), e[b])
    return np.clip(np.nan_to_num(e, nan=0.0), 0.0, 1.0)


def masks(x):
    lsm = np.load(os.path.join(hf.DATA, "static.npz"))["land_sea_mask"] > 0.5
    return lsm


def era5_estimate(years):
    ks = [list(hf.LEV).index(p) for p in P_FIT]
    S = np.zeros((len(EDGES) - 1, len(ks), 2, 2, 6))
    land = masks(None)
    for y in years:
        n = hf.load_year(y, "t").shape[0]
        for m0 in range(0, n - 1, 30):
            x = hf.era5_states(y, np.arange(m0, min(m0 + 31, n)))
            f = hf.fields(x[:-1], x[1:])
            X = hf.eddy(f["vert"][:, ks]) * hf.DAY
            Y = hf.eddy(f["q1"][:, ks]) * hf.DAY
            accum(S, X, Y, f["above"][:, ks], f["w"][:, ks] < 0, land)
        print("era5", y, flush=True)
    return S


def core_estimate(path, year=2014):
    """One-day residuals of a saved forecast (ensemble mean) [48, D, 66, 32, 64] from the 48 initial dates of ``year``."""
    fc = np.load(path, mmap_mode="r")
    ics = np.linspace(0, 354, fc.shape[0]).astype(int)
    ks = [list(hf.LEV).index(p) for p in P_FIT]
    S = np.zeros((len(EDGES) - 1, len(ks), 2, 2, 6))
    land = masks(None)
    for c in range(0, len(ics), 8):
        idx = ics[c:c + 8]
        x0 = hf.era5_states(year, idx)
        x1 = hf.era5_states(year, idx + 1)
        f1 = np.asarray(fc[c:c + 8, 0], np.float32)
        f = hf.fields(x0, f1)  # the core's day: from the analysis to its own day-1 state
        r = hf.unpack(x1.astype(np.float64))["t"] - hf.unpack(f1.astype(np.float64))["t"]  # K over the day
        X = hf.eddy(f["vert"][:, ks]) * hf.DAY
        Y = hf.eddy(r[:, ks])
        accum(S, X, Y, f["above"][:, ks], f["w"][:, ks] < 0, land)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=[2015, 2016, 2017])
    ap.add_argument("--core-fit", default=None, help="saved 2014 forecast means of the core (kg3 fit_core/v6.mean.npy)")
    ap.add_argument("--use", default="consistent", choices=["consistent", "physical"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--q1-only", action="store_true", help="only the seasonal Q1 climatology (saved to --out)")
    a = ap.parse_args()
    if a.q1_only:
        q1_climatology(a.years, a.out)
        return
    S_e = era5_estimate(a.years)
    eps_e, r_e, n_e = solve(S_e)
    rep = {"p_hpa": P_FIT, "lat_edges": EDGES.tolist(), "physical": {"eps": eps_e.tolist(), "r": r_e.tolist(),
                                                                       "n": n_e.tolist()}}
    tabs = {"physical": fill(eps_e)}
    if a.core_fit:
        S_c = core_estimate(a.core_fit)
        eps_c, r_c, n_c = solve(S_c, n_min=100)
        rep["consistent"] = {"eps": eps_c.tolist(), "r": r_c.tolist(), "n": n_c.tolist()}
        tabs["consistent"] = fill(eps_c)
    use = a.use if a.use in tabs else "physical"
    e = tabs[use]
    out = {"lat_edges": EDGES, "p_hpa": np.array(P_FIT, float), "eps_up": e[:, :, 0], "eps_dn": e[:, :, 1],
           "source": use, "physical": tabs["physical"], "consistent": tabs.get("consistent")}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)
    json.dump(rep, open(a.out.replace(".pt", ".json"), "w"))
    # summary: band means (sea, land), up/down, at 850/500/300
    for name, t in tabs.items():
        print(name)
        for p in (850, 700, 500, 300):
            k = P_FIT.index(p)
            row = []
            for lo, hi in ((-60, -30), (-20, 20), (30, 60)):
                bs = [(EDGES[b] + EDGES[b + 1]) / 2 for b in range(len(EDGES) - 1)]
                sel = [b for b, c in enumerate(bs) if lo <= c <= hi]
                row.append(f"{lo:+d}..{hi:+d} up {t[sel, k, 0, 0].mean():.2f}/{t[sel, k, 0, 1].mean():.2f} "
                           f"dn {t[sel, k, 1, 0].mean():.2f}/{t[sel, k, 1, 1].mean():.2f}")
            print(f"  {p} hPa  " + " | ".join(row))
    print("saved", a.out)



def q1_climatology(years, out, n_harm: int = 2):
    """Seasonal climatology of the apparent heat source Q₁/c_p (K/s) of ERA5 (Yanai et al. 1973) on the 5.625°
    pressure levels: per grid point and level a mean and ``n_harm`` annual harmonics, fitted to the one-day budgets of
    ``years``; zero below the ground."""
    rows, X = [], []
    for y in years:
        n = hf.load_year(y, "t").shape[0]
        for m0 in range(0, n - 1, 30):
            idx = np.arange(m0, min(m0 + 31, n))
            x = hf.era5_states(y, idx)
            f = hf.fields(x[:-1], x[1:])
            q = np.where(f["above"], f["q1"], 0.0).astype(np.float32)
            rows.append(q)
            doy = idx[:-1] + 0.5
            X.append(np.stack([np.ones_like(doy)] + sum([[np.cos(2 * np.pi * k * doy / 365.25),
                                                          np.sin(2 * np.pi * k * doy / 365.25)]
                                                         for k in range(1, n_harm + 1)], []), 1))
        print("q1", y, flush=True)
    Q = np.concatenate(rows)  # [N, 13, 32, 64]
    G = np.concatenate(X)  # [N, 1 + 2 n_harm]
    coef = np.linalg.lstsq(G, Q.reshape(len(G), -1), rcond=None)[0].reshape(G.shape[1], *Q.shape[1:])
    torch.save({"coef": torch.as_tensor(coef, dtype=torch.float32), "p_hpa": hf.LEV, "lat": hf.LAT,
                "lon": np.arange(64) * 5.625, "n_harm": n_harm, "years": list(years),
                "units": "K/s", "definition": "Q1/cp = dT/dt + V.grad T - S_p omega (daily pairs)"}, out)
    zm = coef[0].mean(-1) * hf.DAY
    print("annual zonal-mean Q1 (K/day) at 500 hPa by 11° bins:", np.round(zm[list(hf.LEV).index(500)][::2], 2))
    print("saved", out)


if __name__ == "__main__":
    main()
