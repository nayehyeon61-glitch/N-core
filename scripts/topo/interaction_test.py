"""Can the start state place what the forecast fails to create? (design.md §65.20)

The Π law is linear in the state: one wave grows or decays by itself. The next term is the meeting of two waves that makes
a third one, a product of two states. If the missing small structures followed from such products of the start state, the
error of the one-day forecast (ERA5 − core, ERA5 − core + Π law) would be explained by them. Per wavenumber n the error of
z500 and t850 is regressed on growing sets of predictors, all computed from the daily-mean ERA5 state of the start day:

    state         z500, t850 (and z250, z850, t500, t250), each with its ∂_λ (the form of the Π law)
    own forecast  the forecast that is being corrected
    advection     −v·∇(ζ + f) through Δ⁻¹ and −v·∇T at 250, 500, 850 hPa (rotational wind)
    sub-grid      the divergence of the gradient model of the unresolved flux, ∂_j(∂_k u_j ∂_k s), same fields and levels
    twice         the advection of the advection (the second order in time)

and scored out of sample (two folds of alternating 30-day blocks) on the 121 one-day forecasts of 2017 saved by
``ph_cover.py collect``.

    python -I scripts/topo/interaction_test.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from balance import BANDS, Harmonics  # noqa: E402
from law_ablation import FIELDS, climatology, harmonics  # noqa: E402
from moved_or_made import RADIUS, cartesian, synthesis  # noqa: E402

OMEGA = 7.292e-5
LEVELS = (250, 500, 850)


class Calculus:
    """Values and gradients on the grid of fields given by their coefficients up to n = 30."""

    def __init__(self, lat, lon, eps=1e-4):
        self.H = Harmonics(lat, len(lon))
        self.la, self.lo = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
        self.cos, self.eps = np.cos(self.la), eps
        one = np.eye(len(self.H.n))
        self.S = [[synthesis(self.H, k * one, cartesian(self.la + d, self.lo).reshape(-1, 3)) for k in (1.0 + 0j, 1j)]
                  for d in (0.0, eps, -eps)]
        self.lap = -(self.H.n * (self.H.n + 1.0)) / RADIUS**2
        self.inv = np.divide(1.0, self.lap, out=np.zeros_like(self.lap), where=self.H.n > 0)

    def _on(self, S, c):
        return (S[0] @ c.real.T + S[1] @ c.imag.T).T.reshape(*c.shape[:-1], *self.la.shape)

    def value(self, c):
        return self._on(self.S[0], c)

    def dlat(self, c):
        return (self._on(self.S[1], c) - self._on(self.S[2], c)) / (2 * self.eps)

    def grad(self, c):
        return self.value(1j * self.H.m * c) / (RADIUS * self.cos), self.dlat(c) / RADIUS

    def vorticity(self, u, v):
        """Coefficients of ζ = (∂_λ v − ∂_φ(u cos φ)) / (a cos φ); u cos φ and v cos φ are smooth at the poles."""
        cu, cv = self.H(u * self.cos), self.H(v * self.cos)
        return self.H((self.value(1j * self.H.m * cv) - self.cos * self.dlat(cu)) / (RADIUS * self.cos**2))


def interactions(K, zeta, temp):
    """The products of one level, as coefficients, vorticity ones through Δ⁻¹."""
    H, psi = K.H, K.inv * zeta
    dx, dy = K.grad(psi)
    wx, wy = K.grad(K.lap * psi)

    def carry(c):  # v·∇c by the rotational wind (−∂_y ψ, ∂_x ψ)
        x, y = K.grad(c)
        return -dy * x + dx * y

    def subgrid(c):  # ∂_j(∂_k u_j ∂_k c) = ½[∇²(v·∇c) − v·∇∇²c − (∇²v)·∇c]
        x, y = K.grad(c)
        return 0.5 * (K.value(K.lap * H(carry(c))) - carry(K.lap * c) - (-wy * x + wx * y))

    spin = H(np.broadcast_to(2 * OMEGA * np.sin(K.la), dx.shape))
    az, at = -H(carry(zeta + spin)), -H(carry(temp))
    return {"advection": [K.inv * az, at], "sub-grid": [K.inv * H(subgrid(zeta)), H(subgrid(temp))],
            "twice": [-K.inv * H(carry(az)), -H(carry(at))]}


def score(H, target, predictors, fold, ridge=1e-2):
    """Out-of-sample R² [band, field] of the per-degree regression of target [S, 2, K] on (p, ∂_λp) of the predictors."""
    out = np.zeros((len(BANDS), 2))
    real = lambda x: np.concatenate([x.real, x.imag]).reshape(-1, x.shape[-1])  # noqa: E731
    for b, (lo, hi) in enumerate(BANDS.values()):
        sse, sst = np.zeros(2), np.zeros(2)
        for n in range(lo, hi + 1):
            s = H.n == n
            m, w = H.m[s], np.sqrt(H.weight[s])
            X = np.stack([p[:, s] * w for p in predictors] + [1j * m * p[:, s] * w for p in predictors], -1)
            Y = np.moveaxis(target[:, :, s] * w, 1, 2)
            for k in (0, 1):
                A, B, V, T = real(X[fold == k]), real(Y[fold == k]), real(X[fold != k]), real(Y[fold != k])
                size = A.std(0) + 1e-300
                A, V = A / size, V / size
                C = np.linalg.solve(A.T @ A + ridge * len(A) * np.eye(A.shape[1]), A.T @ B)
                sse, sst = sse + ((T - V @ C) ** 2).sum(0), sst + (T**2).sum(0)
        out[b] = 1 - sse / sst
    return out


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--data", default=os.path.join(root, "data/era5_5p625_daily"))
    ap.add_argument("--fields", default=os.path.join(root, "runs/topo/cover/fields.npz"))
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(root, "runs/topo/interaction_test.json"))
    a = ap.parse_args()
    st, f = np.load(os.path.join(a.data, "static.npz")), np.load(a.fields)
    lev = {int(p): i for i, p in enumerate(st["levels"])}
    days = np.arange(0, 363, a.stride)
    K = Calculus(st["lat"], st["lon"])
    H, clim = K.H, climatology(a.data)
    year = lambda v, p, d: np.asarray(np.load(os.path.join(a.data, str(a.year), f"{v}.npy"), mmap_mode="r")[d, lev[p]],  # noqa: E731
                                      dtype=np.float64)
    if np.abs(f["truth"][:, 0] - year("z", 500, days + 1)).max() > 1:
        raise ValueError("the saved forecasts are not one-day forecasts from these days")
    mean = lambda d: np.einsum("nk,kvhw->nvhw", harmonics(d), np.stack([clim[k] for k in FIELDS], 1))  # noqa: E731
    season = harmonics(days)

    def anomaly(c):  # less its own annual cycle
        return c - (season @ np.linalg.lstsq(season, c.reshape(len(days), -1), rcond=None)[0]).reshape(c.shape)

    x0 = H(np.stack([year("z", 500, days), year("t", 850, days)], 1) - mean(days))
    truth = H(f["truth"].astype(np.float64) - mean(days + 1))
    state = [x0[:, 0], x0[:, 1]] + [anomaly(H(year(v, p, days))) for v, p in (("z", 250), ("z", 850), ("t", 500), ("t", 250))]
    more = {"advection": [], "sub-grid": [], "twice": []}
    for p in LEVELS:
        for k, v in interactions(K, K.vorticity(year("u", p, days), year("v", p, days)), H(year("t", p, days))).items():
            more[k] += [anomaly(c) for c in v]
    fold, out = days // 30 % 2, {"bands": list(BANDS), "fields": list(FIELDS)}
    print("out-of-sample R² of the one-day error, bands", *BANDS)
    for world in ("pure", "law"):
        fc = H(f[world].astype(np.float64) - mean(days + 1))
        P, out[world] = list(state), {}
        for name, extra in (("state", []), ("+ own forecast", [fc[:, 0], fc[:, 1]]), *((f"+ {k}", v) for k, v in more.items())):
            P += extra
            r = score(H, truth - fc, P, fold)
            out[world][name] = r.tolist()
            print(f"{world:4s} {name:15s} " + "  ".join(f"{k} " + " ".join(f"{x:+.3f}" for x in r[:, i])
                                                       for i, k in enumerate(FIELDS)), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
