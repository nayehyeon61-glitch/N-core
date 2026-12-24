"""The creation–annihilation balance of any forecast, with no core in the definition (design.md §65.18).

For the anomalies x_k (z500, t850) of day k, the one-day linear law of each total wavenumber n is fitted along the path:

    x_{k+1} = (A_n + i m R_n) x_k + e ,        E|x_{k+1}|² = E|law x_k|² + E|e|²      (e is orthogonal to the law)

    annihilation  E|x_k|² − E|law x_k|²   what was there yesterday and is gone from the law's forecast of today
    creation      E|e|²                   what is there today and does not follow linearly from yesterday

Their difference is exactly the change of the variance, so a stationary atmosphere has creation = annihilation. Both are
given as shares per day of the variance of ERA5 in the band. A forecast that smooths creates too little; one with too much
noise creates too much. The law of the reanalysis is fitted on all days, that of a forecast along its own path (each
member by itself) for groups of leads.

The amount can be right by noise alone, so a second score asks whether the right thing is created: with ERA5's k-day law
and the analysis of day 0, e = x_k − law_k x_0 is what was created in the first k days, in the forecast and in ERA5;
``placed`` is their correlation over all modes of the band, ``size`` the ratio of their rms, ``error`` the mean square
error of the forecast of day k as a share of ERA5's variance on the same days.

    python -I scripts/topo/balance.py --worlds runs/topo/e12:pure runs/topo/e12:law --wb2 runs/wb2_2018 pangu hres graphcast
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy.special import gammaln, lpmv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from law_ablation import FIELDS, climatology, harmonics  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
N = 30


class Harmonics:
    """Spherical harmonic coefficients up to n = 30 of fields on the grid (least squares in latitude for each m)."""

    def __init__(self, lat, nlon):
        mu = np.sin(np.deg2rad(lat))
        w = np.sqrt(np.cos(np.deg2rad(lat)))
        self.n = np.concatenate([np.arange(m, N + 1) for m in range(N + 1)])
        self.m = np.concatenate([np.full(N + 1 - m, m) for m in range(N + 1)])
        self.weight = np.where(self.m == 0, 1.0, 2.0)  # of |a_nm|² in the area-mean variance
        self.fit = []
        for m in range(N + 1):
            n = np.arange(m, N + 1)
            P = np.stack([lpmv(m, k, mu) * np.exp(0.5 * (np.log(2 * k + 1) + gammaln(k - m + 1) - gammaln(k + m + 1)))
                          for k in n], 1)
            self.fit.append(np.linalg.pinv(P * w[:, None]) * w[None])
        self.nlon = nlon

    def __call__(self, x):
        F = np.fft.rfft(x, axis=-1) / self.nlon  # [..., lat, m]
        return np.concatenate([np.einsum("kj,...j->...k", self.fit[m], F[..., m]) for m in range(N + 1)], -1)


def day_law(x, y, H, keep=None):
    """x, y [S, 2, K] complex: the law fitted per degree; returns the variances [2, N+1] of x, of the law's forecast and
    of the rest, summed over the degree's modes. ``keep``: a dict that receives the coefficients {n: [4, 2]}."""
    out = np.zeros((3, 2, N + 1))
    for n in range(1, N + 1):
        sel = H.n == n
        m, w = H.m[sel], np.sqrt(H.weight[sel])
        X = np.concatenate([x[:, :, sel], 1j * m * x[:, :, sel]], 1) * w  # (x, ∂_λx) of both fields
        Y = y[:, :, sel] * w
        R = np.moveaxis(X, 1, 2).reshape(-1, 4)
        T = np.moveaxis(Y, 1, 2).reshape(-1, 2)
        R, T = np.concatenate([R.real, R.imag]), np.concatenate([T.real, T.imag])
        C = np.linalg.lstsq(R, T, rcond=None)[0]
        if keep is not None:
            keep[n] = C
        P, S = R @ C, len(x)
        out[:, :, n] = (R[:, :2] ** 2).sum(0) / S, (P**2).sum(0) / S, ((T - P) ** 2).sum(0) / S
    return out


def created(x0, x1, H, law):
    """x_1 − law x_0 for coefficients [S, 2, K]."""
    e = np.array(x1)
    for n, C in law.items():
        sel = H.n == n
        X = np.concatenate([x0[:, :, sel], 1j * H.m[sel] * x0[:, :, sel]], 1)
        e[:, :, sel] -= np.einsum("srk,rp->spk", X, C)
    return e


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--data", default=os.path.join(root, "data/era5_5p625_daily"))
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--worlds", nargs="*", default=[], help="run_dir:variant")
    ap.add_argument("--truth", default="runs/topo/e12", help="run directory with the dates of the worlds")
    ap.add_argument("--wb2", nargs="*", default=[], help="DIR model ...: forecasts fetched by scripts/wb2_baselines.py")
    ap.add_argument("--groups", nargs="+", default=["1-3", "4-6", "7-8"], help="groups of leads k of the pairs (k, k+1)")
    ap.add_argument("--placed", type=int, nargs="+", default=[1, 2, 3], help="days k for the score of what is created")
    ap.add_argument("--out", default="runs/topo/balance.json")
    a = ap.parse_args()
    lat = np.load(os.path.join(a.data, "static.npz"))["lat"]
    clim = climatology(a.data)
    H = Harmonics(lat, 64)

    def anomalies(X, dates, first):
        """X [S, D, 2, lat, lon], one start date per row, day ``first`` in column 0 → coefficients [S, D, 2, K]."""
        doy = np.array([[(d + dt.timedelta(days=k + first)).timetuple().tm_yday - 1 for k in range(X.shape[1])] for d in dates])
        c = np.stack([np.einsum("ndk,khw->ndhw", harmonics(doy), clim[f]) for f in FIELDS], 2)
        return H(np.asarray(X, dtype=np.float64) - c)

    band = lambda v: np.array([v[..., lo:hi + 1].sum(-1) for lo, hi in BANDS.values()])  # noqa: E731
    out = {"bands": list(BANDS), "fields": list(FIELDS), "era5": {}, "worlds": {}}
    per_year, first, law = [], {}, {k: {} for k in a.placed}
    pairs = {k: [[], []] for k in a.placed}

    def year(y):
        """[T, 2, K]: the anomalies of every day of year ``y``, which are also kept by their date."""
        X = np.stack([np.asarray(np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r")[:, lev], dtype=np.float64)
                      for v, lev in FIELDS.values()], 1)
        days = [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(len(X))]
        c = anomalies(X[:, None], days, 0)[:, 0]
        first.update(zip(days, c))
        return c

    for y in a.years:
        c = year(y)
        per_year.append(day_law(c[:-1], c[1:], H))
        for k in a.placed:
            pairs[k][0].append(c[:-k]), pairs[k][1].append(c[k:])
    E = np.mean(per_year, 0)
    for k, (x, y) in pairs.items():
        day_law(np.concatenate(x), np.concatenate(y), H, law[k])
    ref = band(E[0])  # [band, field]: the variance of ERA5
    shares = lambda s: {"variance": band(s[0]) / ref, "annihilation": band(s[0] - s[1]) / ref, "creation": band(s[2]) / ref}  # noqa: E731
    ys = [shares(s) for s in per_year]
    out["era5"] = {k: v.tolist() for k, v in shares(E).items()}
    out["era5"]["range over years"] = {k: [np.min([q[k] for q in ys], 0).tolist(), np.max([q[k] for q in ys], 0).tolist()]
                                       for k in ys[0]}

    def show(name, g, s):
        for i, f in enumerate(FIELDS):
            print(f"  {name:10s} {g:8s} {f} " + " | ".join(
                f"{b} var {s['variance'][j, i]:.2f} lost {s['annihilation'][j, i]:.2f} made {s['creation'][j, i]:.2f}"
                for j, b in enumerate(BANDS)), flush=True)

    show("ERA5", "all days", shares(E))
    sets = {}
    if a.worlds:
        dates = [dt.date.fromisoformat(d) for d in json.load(open(os.path.join(a.truth, "result.json")))["meta"]["dates"]]
        sets["ERA5 dates"] = (np.load(os.path.join(a.truth, "truth.fields.npy"), mmap_mode="r")[:, None, :, :2], dates)
        for spec in a.worlds:
            run, v = spec.rsplit(":", 1)
            sets[v] = (np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")[:, :, :, :2], dates)
    for name in a.wb2[1:]:
        z = np.load(os.path.join(a.wb2[0], f"{name}.npz"))
        ok = np.isfinite(z["fc"]).all((1, 2, 3, 4))
        sets[name] = (z["fc"][ok][:, None], [dt.date.fromisoformat(str(d)) for d, o in zip(z["dates"], ok) if o])
    for y in {d.year for _, dates in sets.values() for d in dates} - set(a.years):
        year(y)
    for name, (X, dates) in sets.items():
        S, M = X.shape[:2]
        c = anomalies(np.asarray(X).reshape(S * M, *X.shape[2:]), [d for d in dates for _ in range(M)], 1)
        out["worlds"][name] = {}
        for g in a.groups:
            lo, hi = map(int, g.split("-"))
            ks = [k for k in range(lo, hi + 1) if k < c.shape[1]]
            if not ks:
                continue
            s = shares(day_law(np.concatenate([c[:, k - 1] for k in ks]), np.concatenate([c[:, k] for k in ks]), H))
            out["worlds"][name][g] = {k: v.tolist() for k, v in s.items()}
            show(name, f"d{g}", s)
        x0 = np.stack([first[d] for d in dates for _ in range(M)])
        for k in a.placed:
            t1 = np.stack([first[d + dt.timedelta(days=k)] for d in dates for _ in range(M)])
            e, t = created(x0, c[:, k - 1], H, law[k]), created(x0, t1, H, law[k])
            q = {}
            for b, (lo, hi) in BANDS.items():
                m = (H.n >= lo) & (H.n <= hi)
                ip = lambda u, v: ((u[:, :, m] * v[:, :, m].conj()).real * H.weight[m]).sum((0, 2))  # noqa: E731
                q[b] = {"placed": (ip(e, t) / np.sqrt(ip(e, e) * ip(t, t))).tolist(),
                        "size": np.sqrt(ip(e, e) / ip(t, t)).tolist(), "error": (ip(e - t, e - t) / ip(t1, t1)).tolist()}
            out["worlds"][name][f"created by day {k}"] = q
            for i, f in enumerate(FIELDS):
                print(f"  {name:10s} by day {k} {f} " + " | ".join(
                    f"{b} placed {q[b]['placed'][i]:.2f} size {q[b]['size'][i]:.2f} error {q[b]['error'][i]:.3f}"
                    for b in BANDS), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
