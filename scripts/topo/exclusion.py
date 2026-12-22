"""Inclusion and exclusion of states at radius r: the persistent homology of the trajectory and its dynamics (design.md §65.21)

The persistent homology used so far was that of one map (lows and highs of a day). Here the points are whole states: the
anomaly coefficients of z500 or of t850 in a band of wavenumbers on each day, and the filtration is the Vietoris–Rips
one with the distance r between states (r² = |a − b|² / (|a|² + |b|²): 0 the same state, 1 unrelated states).

  geometry   H0 of the cloud of ERA5 days: the lifetimes are the edges of the minimum spanning tree. Their quantiles say
             at which r states are joined at all; the PH dimension is fitted as in topology.py of Birdal et al. (2021),
             E(n) = sum of the lifetimes of random subsets of n points ~ n^((d − 1)/d). Both also for a surrogate with the
             same auto- and cross-spectra and random phases in time (a linear Gaussian process).
  dynamics   two states included at radius r today: how far apart are they tomorrow (exclusion), rate = ln(r'/r) per day
             analogues   pairs of ERA5 days at least --apart days apart, the closest ones (and of the surrogate)
             pairs       a forecast and its analysis, two models, the members of an ensemble, or two runs of one world
                         from slightly different states (twins): these reach the small r that analogues never do

    python -I scripts/topo/exclusion.py --pairs hres:era5 pangu:era5 hres:pangu pure:era5 pure:pure+ law:law+
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from balance import BANDS, Harmonics  # noqa: E402
from law_ablation import FIELDS, climatology, harmonics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def vectors(c, H, lo, hi):
    """Coefficients [T, K] of one field → real vectors [T, D] of the band whose squared norm is the band's variance."""
    s = (H.n >= lo) & (H.n <= hi)
    x = c[:, s] * np.sqrt(H.weight[s])
    return np.concatenate([x.real, x.imag[:, H.m[s] > 0]], 1)


def distances(x, own=True):
    """Pairwise r of the rows; ``own`` = False puts the mean square norm of the cloud in place of each pair's own."""
    g = x @ x.T
    q = np.diag(g)
    return np.sqrt(np.maximum(q[:, None] + q[None] - 2 * g, 0) / (q[:, None] + q[None] if own else 2 * q.mean()))


def ph_dimension(D, sizes, repeats, rng):
    """d = 1 / (1 − slope) of ln E against ln n, E the sum of the H0 lifetimes of n random points (α = 1)."""
    E = [np.mean([minimum_spanning_tree(D[np.ix_(i, i)]).data.sum()
                  for i in (rng.choice(len(D), n, replace=False) for _ in range(repeats))]) for n in sizes]
    return 1 / (1 - np.polyfit(np.log(sizes), np.log(E), 1)[0])


def surrogate(c, rng):
    """The same random phase for every series at each frequency in time: all auto- and cross-spectra are kept."""
    T = c.shape[0]
    ph = np.zeros(T)
    half = rng.uniform(0, 2 * np.pi, (T - 1) // 2)
    ph[1:1 + len(half)], ph[-len(half):] = half, -half[::-1]
    return np.fft.ifft(np.fft.fft(c, axis=0) * np.exp(1j * ph).reshape(-1, *[1] * (c.ndim - 1)), axis=0)


def analogues(D, apart, shares):
    """For the closest shares of the pairs (i, j), j − i ≥ apart: r today, r one day later, and the pairs leaving and
    entering the ball of that radius per pair in it."""
    n = len(D) - 1
    i, j = np.triu_indices(n, apart)
    r0, r1, out = D[i, j], D[i + 1, j + 1], []
    for s in shares:
        t = np.quantile(r0, s)
        inside = r0 < t
        out.append({"share": s, "radius": float(t), "r": float(np.sqrt((r0[inside] ** 2).mean())),
                    "r next day": float(np.sqrt((r1[inside] ** 2).mean())),
                    "excluded": float((r1[inside] >= t).mean()), "included": float(((r1 < t) & ~inside).sum() / inside.sum())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--apart", type=int, default=15, help="least number of days between the two states of an analogue pair")
    ap.add_argument("--shares", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 0.1, 0.5])
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 300, 450, 700, 1000, 1400])
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--worlds", nargs="*", default=[], help="name=run_dir:variant (all members), e.g. pure=runs/topo/e12:pure")
    ap.add_argument("--wb2", nargs="*", default=[], help="DIR model ...")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b of the names above or era5; a:a = the members of a among themselves")
    ap.add_argument("--no-geometry", action="store_true")
    ap.add_argument("--cloud-norm", action="store_true", help="geometry with the mean norm of the cloud instead of each pair's")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/exclusion.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    lat = np.load(os.path.join(a.data, "static.npz"))["lat"]
    H, clim = Harmonics(lat, 64), climatology(a.data)
    mean = np.stack([clim[f] for f in FIELDS], 1)  # [5, 2, lat, lon]

    def coefficients(X, days):
        """X [..., 2, lat, lon] of the dates ``days`` (same leading shape) → anomaly coefficients [..., 2, K]."""
        doy = np.vectorize(lambda d: d.timetuple().tm_yday - 1)(days)
        return H(np.asarray(X, dtype=np.float64) - np.einsum("...k,kvhw->...vhw", harmonics(doy.ravel()).reshape(*doy.shape, -1), mean))

    era, day = [], []
    for y in a.years:
        X = np.stack([np.asarray(np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r")[:, lev], dtype=np.float64)
                      for v, lev in FIELDS.values()], 1)
        day += [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(len(X))]
        era.append(coefficients(X, np.array(day[-len(X):])))
    era = np.concatenate(era)
    index = {d: i for i, d in enumerate(day)}
    out = {"bands": list(BANDS), "fields": list(FIELDS), "geometry": {}, "analogues": {}, "pairs": {}}

    if not a.no_geometry:
        print(f"geometry of {len(era)} ERA5 days | H0 lifetimes (5 %, median, 95 %) and PH dimension, ERA5 / same-spectrum surrogate")
        sur = surrogate(era, rng)
        for fi, f in enumerate(FIELDS):
            for b, (lo, hi) in BANDS.items():
                g, an = {}, {}
                for name, c in (("era5", era), ("surrogate", sur)):
                    x = vectors(c[:, fi], H, lo, hi)
                    D = distances(x, not a.cloud_norm)
                    life = minimum_spanning_tree(D).data
                    g[name] = {"dimensions": x.shape[1], "lifetimes": np.quantile(life, [0.05, 0.5, 0.95]).tolist(),
                               "ph dimension": float(ph_dimension(D, a.sizes, a.repeats, rng))}
                    an[name] = analogues(D, a.apart, a.shares)
                out["geometry"][f"{f} {b}"], out["analogues"][f"{f} {b}"] = g, an
                e, s = g["era5"], g["surrogate"]
                print(f"  {f} {b:7s} D {e['dimensions']:3d} | lifetimes " + " ".join(f"{v:.2f}" for v in e["lifetimes"]) + " / "
                      + " ".join(f"{v:.2f}" for v in s["lifetimes"]) + f" | PH dim {e['ph dimension']:.1f} / {s['ph dimension']:.1f}", flush=True)
        print("analogues: closest share of pairs | r today → r next day (surrogate) | pairs excluded = included per pair inside")
        for k, an in out["analogues"].items():
            print(f"  {k:12s} " + " | ".join(f"{p['share']:g}: {p['r']:.2f}→{p['r next day']:.2f} ({q['r']:.2f}→{q['r next day']:.2f}) "
                                             f"out {p['excluded']:.2f} in {p['included']:.2f}" for p, q in zip(an["era5"], an["surrogate"])), flush=True)

    # sets of forecasts: name → (coefficients [S, M, L, 2, K], start dates); lead l is day l + 1
    sets = {}
    for spec in a.worlds:
        name, path = spec.split("=")
        run, v = path.rsplit(":", 1)
        dates = [dt.date.fromisoformat(d) for d in json.load(open(os.path.join(run, "result.json")))["meta"]["dates"]]
        X = np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")[:, :, :, :2]
        valid = np.array([[[d + dt.timedelta(days=k + 1) for k in range(X.shape[2])] for _ in range(X.shape[1])] for d in dates])
        sets[name] = (coefficients(X, valid), dates)
    for name in a.wb2[1:]:
        z = np.load(os.path.join(a.wb2[0], f"{name}.npz"))
        ok = np.isfinite(z["fc"]).all((1, 2, 3, 4))
        dates = [dt.date.fromisoformat(str(d)) for d, o in zip(z["dates"], ok) if o]
        X = z["fc"][ok][:, None]
        valid = np.array([[[d + dt.timedelta(days=k + 1) for k in range(X.shape[2])]] for d in dates])
        sets[name] = (coefficients(X, valid), dates)

    def truth(dates, leads):
        ok = [d for d in dates if d + dt.timedelta(days=leads) in index]
        return np.stack([era[index[d] + 1:index[d] + 1 + leads] for d in ok])[:, None], ok

    targets = (0.1, 0.2, 0.4)
    print("pairs: r on days 1 2 3 5 7 10 | rate per day at r = " + ", ".join(map(str, targets)))
    for spec in a.pairs:
        na, nb = spec.split(":")
        A, da = sets[na]
        B, db = truth(da, A.shape[2]) if nb == "era5" else sets[nb]
        common = [d for d in da if d in db]
        A, B = A[[da.index(d) for d in common]], B[[db.index(d) for d in common]]
        L = min(A.shape[2], B.shape[2])
        if na == nb:  # the members of one set among themselves
            i, j = np.triu_indices(A.shape[1], 1)
            A, B = A[:, i, :L], B[:, j, :L]
        else:
            A, B = A[:, :, :L], B[:, :1, :L] if B.shape[1] != A.shape[1] else B[:, :, :L]
        res = {"dates": len(common), "r": {}, "rate": {}}
        for fi, f in enumerate(FIELDS):
            for b, (lo, hi) in BANDS.items():
                s = (H.n >= lo) & (H.n <= hi)
                sq = lambda z: (np.abs(z[:, :, :, fi][..., s]) ** 2 * H.weight[s]).sum((0, 1, 3))  # noqa: E731
                r = np.sqrt(sq(A - B) / (sq(A) + sq(np.broadcast_to(B, A.shape))))
                mid, rate = np.sqrt(r[1:] * r[:-1]), np.log(r[1:] / r[:-1])
                up = np.maximum.accumulate(mid)  # rates at the first time each radius is reached
                at = [float(np.interp(np.log(t), np.log(up), rate)) if up[0] <= t <= up[-1] else None for t in targets]
                res["r"][f"{f} {b}"], res["rate"][f"{f} {b}"] = r.tolist(), at
                print(f"  {spec:16s} {f} {b:7s} " + " ".join(f"{r[k - 1]:.3f}" if k <= L else "  -  " for k in (1, 2, 3, 5, 7, 10))
                      + " | " + " ".join("  -  " if v is None else f"{v:+.2f}" for v in at), flush=True)
        out["pairs"][spec] = res
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
