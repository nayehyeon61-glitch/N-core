"""Do the forecast worlds create their structures at the same wave phase as ERA5? (design.md §65.15)

The signed birth model of ``phase_test.py`` (|lat| nodes + wave phase channels; no state cover, so that runs with only
z500 and t850 can be read) is fitted on ERA5 2015–2017. For every world its log-rate modulation η(x, t) is taken from
the world's own state on day t and the births of that world on day t+1 are fitted as λ = α λ_lat exp(β η'), λ_lat the
latitude-only rate and η' the modulation by the phase. α = births relative to ERA5, β = strength of the phase
dependence (1 = as ERA5, 0 = births blind to the phase). 90 % intervals from a bootstrap over the start dates.

    python -I scripts/topo/phase_worlds.py --worlds runs/topo/e12:truth runs/topo/e12:pure runs/topo/e12:ip8 runs/topo/e12cmap4:cmap4
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmap_calib import BANDS  # noqa: E402
from phase_test import WINDOW, Mesh, design, events, features, newton  # noqa: E402

PHASE = ("amp", "val", "quad", "cross")


def fit_ab(eta, y, base):
    """Poisson fit of log λ = log base + a + b·eta (two parameters)."""
    a, b = np.log(max(y.sum(), 1) / base.sum()), 0.0
    for _ in range(30):
        mu = base * np.exp(np.clip(a + b * eta, -30, 20))
        g = np.array([(y - mu).sum(), ((y - mu) * eta).sum()])
        H = np.array([[mu.sum(), (mu * eta).sum()], [(mu * eta).sum(), (mu * eta * eta).sum()]])
        s = np.linalg.solve(H, g)
        a, b = a + s[0], b + s[1]
        if np.abs(s).max() < 1e-6:
            break
    return a, b


def fit_era5(a, M, meta, lev, seven, keys):
    """The ERA5 laws (latitude only; latitude + phase) of the signed births, saved to ``a.coef``."""
    V = len(M.lat)
    parts = [seven(*(np.asarray(np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r")[:, lev[p]], np.float64)
                     for v, p in (("z", 500), ("t", 850)))) for y in a.train]
    F = np.concatenate(parts)
    doy = np.concatenate([np.arange(len(p)) for p in parts])
    G, clim, scale = features(M, F, doy)
    ev = events(M, F, meta["sigma"], meta["level"])
    dd = np.arange(WINDOW - 1, len(F) - 1)
    off = np.tile(M.area, len(dd)).astype(np.float32)
    lat_x = design(M, G, (), dd)
    X = np.concatenate([lat_x, design(M, G, PHASE, dd)], 1)
    out = {"clim0": clim[0], "clim1": clim[1], **{f"scale_{n}{b}": s for (n, b), s in scale.items()}}
    for key in keys:
        for sgn in (1, -1):
            r = ev[key]["birth"]
            r = r[np.isin(r[:, 0], dd) & (r[:, 2] == sgn)]
            y = np.zeros((len(dd), V), np.float32)
            np.add.at(y, (np.searchsorted(dd, r[:, 0]), r[:, 1]), 1)
            (bl, l0), (bp, p0) = (newton(x, y.ravel(), off, "poisson", a.ridge) for x in (lat_x, X))
            out.update({f"{key}{sgn}lat": bl, f"{key}{sgn}lat0": l0, f"{key}{sgn}ph": bp, f"{key}{sgn}ph0": p0})
    np.savez(a.coef, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--meta", default="runs/topo/cal17s/zigzag_measure.json")
    ap.add_argument("--train", type=int, nargs="+", default=[2015, 2016, 2017])
    ap.add_argument("--worlds", nargs="+", required=True)
    ap.add_argument("--leads", nargs="+", default=["1-4", "5-9"], help="ranges of the lead day t (births on t+1)")
    ap.add_argument("--coef", default="runs/topo/phase_worlds_era5.npz", help="the fitted ERA5 laws (made if missing)")
    ap.add_argument("--ridge", type=float, default=3.0)
    ap.add_argument("--out", default="runs/topo/phase_worlds.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    M = Mesh(a)
    meta = json.load(open(a.meta))["_meta"]
    lev = {int(l): i for i, l in enumerate(np.load(os.path.join(a.data, "static.npz"))["levels"])}
    V = len(M.lat)

    def seven(z, t):  # the state-cover channels are not used here
        o = np.zeros_like(z)
        return np.stack([z, t, o, o, np.full_like(z, 250.0), o, o], 1)

    keys = [f"{n} n{BANDS[0][0]}-{BANDS[0][1]}" for n in ("z500", "t850")]
    if not os.path.exists(a.coef):
        fit_era5(a, M, meta, lev, seven, keys)
    c = np.load(a.coef)
    clim, scale = [c["clim0"], c["clim1"]], {(n, b): c[f"scale_{n}{b}"] for n in "zt" for b in (0, 1)}
    coef = {(k, s): ((c[f"{k}{s}lat"], float(c[f"{k}{s}lat0"])), (c[f"{k}{s}ph"], float(c[f"{k}{s}ph0"]))) for k in keys for s in (1, -1)}
    rng = np.random.default_rng(0)
    out = {}
    for spec in a.worlds:
        run, v = spec.rsplit(":", 1)
        A = np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")
        A = A[:, None] if v == "truth" else A
        N, m, D = A.shape[:3]
        d0 = [dt.date.fromisoformat(d).timetuple().tm_yday for d in json.load(open(os.path.join(run, "result.json")))["meta"]["dates"]]
        rows = {}
        for i in range(N):
            for k in range(m):
                f = np.asarray(A[i, k], np.float64)
                f = seven(f[:, 0], f[:, 1])
                g, _, _ = features(M, f, d0[i] + np.arange(D), clim, scale)
                with open(os.devnull, "w") as nul:
                    so, sys.stdout = sys.stdout, nul
                    e = events(M, f, meta["sigma"], meta["level"])
                    sys.stdout = so
                for rg in a.leads:
                    lo, hi = map(int, rg.split("-"))
                    days = np.arange(lo - 1, hi)  # saved day index 0 = lead day 1
                    xl = design(M, g, (), days)
                    xp = np.concatenate([xl, design(M, g, PHASE, days)], 1)
                    for (key, sgn), ((bl, l0), (bp, p0)) in coef.items():
                        r = e[key]["birth"]
                        r = r[np.isin(r[:, 0], days) & (r[:, 2] == sgn)]
                        y = np.zeros((len(days), V))
                        np.add.at(y, (np.searchsorted(days, r[:, 0]), r[:, 1]), 1)
                        base = np.tile(M.area, len(days)) * np.exp(xl @ bl + l0)
                        rows.setdefault((key, rg), []).append((i, (xp @ bp + p0) - (xl @ bl + l0), y.ravel(), base))
        for (key, rg), rs in rows.items():
            def ab(pick):
                sel = [r for p in pick for r in rs if r[0] == p]
                return fit_ab(*(np.concatenate([r[j] for r in sel]) for j in (1, 2, 3)))
            al, be = ab(range(N))
            bs = np.array([ab(rng.integers(0, N, N)) for _ in range(100)])
            q = {"alpha": float(np.exp(al)), "beta": float(be), "alpha_ci": np.exp(np.percentile(bs[:, 0], [5, 95])).tolist(),
                 "beta_ci": np.percentile(bs[:, 1], [5, 95]).tolist()}
            out[f"{v} {key} d{rg}"] = q
            print(f"{v:6s} {key} t = {rg}: births/ERA5 law {q['alpha']:.2f} [{q['alpha_ci'][0]:.2f},{q['alpha_ci'][1]:.2f}] "
                  f"phase strength {q['beta']:.2f} [{q['beta_ci'][0]:.2f},{q['beta_ci'][1]:.2f}]", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
