"""How much of what is "made" in a day has only moved? (design.md §65.18)

The balance of balance.py calls everything that does not follow from yesterday's field through a law per wavenumber
"created", which includes structures that the wind has carried somewhere else. Here the 12 UTC fields of ERA5 are carried
one day by the 6-hourly wind (backward trajectories from the grid points, the initial field evaluated from its spherical
harmonics at the departure points, so nothing is lost by interpolation) and offered to the regression beside yesterday's
field itself:

    x(t+1) = (A_n + i m R_n) x(t) + D_n [carried x(t)] + e

z500 is carried through its Laplacian (the geostrophic vorticity): the wind blows along the height lines, so height itself
is not carried by it. The variance that the carried fields explain beyond the law is "moved"; the rest is created.

    python -I scripts/topo/moved_or_made.py --year 2018 --stride 3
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
from balance import BANDS, N, Harmonics  # noqa: E402
from law_ablation import FIELDS, climatology, harmonics  # noqa: E402

RADIUS = 6.371e6


def cartesian(lat, lon):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


class Grid:
    def __init__(self, lat, lon):
        self.lat, self.lon = np.deg2rad(lat), np.deg2rad(lon)
        self.dlat, self.dlon = self.lat[1] - self.lat[0], self.lon[1] - self.lon[0]
        la, lo = np.meshgrid(self.lat, self.lon, indexing="ij")
        self.xyz = cartesian(la, lo).reshape(-1, 3)
        self.east = np.stack([-np.sin(lo), np.cos(lo), 0 * lo], -1)
        self.north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)

    def wind(self, u, v):
        """The wind as a Cartesian vector field with one extra row beyond each pole, [lat + 2, lon, 3]."""
        w = u[..., None] * self.east + v[..., None] * self.north
        half = len(self.lon) // 2
        return np.concatenate([np.roll(w[:1], half, 1), w, np.roll(w[-1:], half, 1)])

    def at(self, w, p):
        lat, lon = np.arcsin(np.clip(p[:, 2], -1, 1)), np.arctan2(p[:, 1], p[:, 0])
        i = (lat - self.lat[0]) / self.dlat + 1
        j = ((lon - self.lon[0]) / self.dlon) % len(self.lon)
        i0, j0 = np.clip(np.floor(i).astype(int), 0, len(self.lat)), np.floor(j).astype(int)
        a, b = (i - i0)[:, None], (j - j0)[:, None]
        j1 = (j0 + 1) % len(self.lon)
        j0 = j0 % len(self.lon)
        return (1 - a) * ((1 - b) * w[i0, j0] + b * w[i0, j1]) + a * ((1 - b) * w[i0 + 1, j0] + b * w[i0 + 1, j1])

    def departure(self, W, hours=6.0, sub=4):
        """Where the air at the grid points at the last time was at the first: W [T] winds ``hours`` apart."""
        p, h = self.xyz.copy(), hours * 3600.0 / sub
        for k in range(len(W) - 1, 0, -1):
            for s in range(sub):
                w = lambda q, f: (1 - f) * self.at(W[k], q) + f * self.at(W[k - 1], q)  # noqa: E731
                mid = p - 0.5 * h / RADIUS * w(p, s / sub)
                mid /= np.linalg.norm(mid, axis=1, keepdims=True)
                p = p - h / RADIUS * w(mid, (s + 0.5) / sub)
                p /= np.linalg.norm(p, axis=1, keepdims=True)
        return p


def synthesis(H, c, p):
    """The fields with coefficients c [K, F] at the points p [Q, 3]."""
    mu, lon = p[:, 2], np.arctan2(p[:, 1], p[:, 0])
    out = np.zeros((len(p), c.shape[1]))
    for m in range(N + 1):
        sel = np.flatnonzero(H.m == m)
        P = np.stack([lpmv(m, n, mu) * np.exp(0.5 * (np.log(2 * n + 1) + gammaln(n - m + 1) - gammaln(n + m + 1)))
                      for n in H.n[sel]], 1)
        out += (1 if m == 0 else 2) * ((P @ c[sel]) * np.exp(1j * m * lon)[:, None]).real
    return out


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--data", default=os.path.join(root, "data/era5_5p625_6h"))
    ap.add_argument("--daily", default=os.path.join(root, "data/era5_5p625_daily"))
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--levels", type=int, nargs=2, default=[500, 850], help="hPa of the wind that carries z500 and t850")
    ap.add_argument("--out", default="runs/topo/moved_or_made.json")
    a = ap.parse_args()
    st = np.load(os.path.join(a.data, "static.npz"))
    levels = list(st["levels"])
    grid, H, clim = Grid(st["lat"], st["lon"]), Harmonics(st["lat"], len(st["lon"])), climatology(a.daily)
    load = lambda v: np.load(os.path.join(a.data, str(a.year), f"{v}.npy"), mmap_mode="r")  # noqa: E731
    F = {f: (load(v), lev) for f, (v, lev) in FIELDS.items()}
    u, v = load("u"), load("v")
    days = np.arange(0, u.shape[0] // 4 - 1, a.stride)

    def anomaly(step, day):
        doy = dt.date(a.year, 1, 1) + dt.timedelta(days=int(day))
        h = harmonics([doy.timetuple().tm_yday - 1])[0]
        return np.stack([np.asarray(x[step, lev], dtype=np.float64) - np.einsum("k,khw->hw", h, clim[f])
                         for f, (x, lev) in F.items()])

    lap = np.where(H.n > 0, H.n * (H.n + 1.0), 1.0)
    X, C, Y = [], [], []
    for d in days:
        s = 4 * d + 2  # 12 UTC
        x0, x1 = H(anomaly(s, d)), H(anomaly(s + 4, d + 1))
        carried = []
        for p in a.levels:
            lev = levels.index(p)
            W = [grid.wind(np.asarray(u[s + k, lev], dtype=np.float64), np.asarray(v[s + k, lev], dtype=np.float64)) for k in range(5)]
            carried.append(synthesis(H, np.stack([lap * x0[0], x0[1]], 1), grid.departure(W)).T.reshape(2, len(grid.lat), -1))
        c = H(np.stack([carried[0][0], carried[1][1]]))
        X.append(x0), Y.append(x1), C.append(np.stack([c[0] / lap, c[1]]))
    X, C, Y = np.stack(X), np.stack(C), np.stack(Y)
    S = len(X)
    var = np.zeros((4, 2, N + 1))  # of today; explained by the law, by the law and the carried fields, by those alone
    for n in range(1, N + 1):
        sel = H.n == n
        m, w = H.m[sel], np.sqrt(H.weight[sel])
        flat = lambda z: np.moveaxis(z * w, 1, 2).reshape(-1, z.shape[1])  # noqa: E731
        T = flat(Y[:, :, sel])
        law, car = flat(np.concatenate([X[:, :, sel], 1j * m * X[:, :, sel]], 1)), flat(C[:, :, sel])
        ri = lambda z: np.concatenate([z.real, z.imag])  # noqa: E731
        T = ri(T)
        var[0, :, n] = (T**2).sum(0) / S
        for k, R in enumerate((law, np.concatenate([law, car], 1), car), 1):
            R = ri(R)
            var[k, :, n] = ((R @ np.linalg.lstsq(R, T, rcond=None)[0]) ** 2).sum(0) / S
    out = {"days": S, "bands": list(BANDS), "fields": list(FIELDS), "wind": a.levels}
    print(f"{S} days of {a.year}, share of the variance of today's 12 UTC field")
    for i, f in enumerate(FIELDS):
        q = {b: [float(var[k, i, lo:hi + 1].sum() / var[0, i, lo:hi + 1].sum()) for k in range(1, 4)] for b, (lo, hi) in BANDS.items()}
        out[f] = {b: {"stayed (law)": x[0], "moved": x[1] - x[0], "made": 1 - x[1], "carried alone": x[2]} for b, x in q.items()}
        print(f"  {f} " + " | ".join(f"{b} stayed {x[0]:.2f} moved {x[1] - x[0]:.2f} made {1 - x[1]:.2f}" for b, x in q.items()),
              flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
