"""Does the wave phase tell where structures are created and annihilated, beyond the state cover? (design.md §65.15)

감자 (12-22 09:35 KST, with DeepPhase, Starke et al. 2022): control the creation and annihilation by a combination of
topologies in time and space. Before anything is built: the phase must carry information about the events of ERA5 that
the present state cover (|lat| × Ro₅₀₀ × θe₅₀₀ − θe₈₅₀) does not have.

Events (``events``): for each pair of days X_t ⊂ X_t ∪ X_{t+1} ⊃ X_{t+1} of the band sublevel sets (as ``zigzag_h0``):
births and splits located at the minimum on day t+1, deaths and merges at the minimum on day t.
Phase channels, all known on day t (``features``): the environment waves n 1–5 and 6–12 of z500 and t850 as points
(A cos S, A sin S) on a circle (value and zonal quadrature of the eddy field), the z–t phase difference, and in time the
two slowest Fourier coefficients of the last six days (the FFT layer of DeepPhase on a causal window).

Creation is a Poisson process on area × days with log λ linear in the features (births, splits), annihilation a
logistic hazard per structure alive (deaths, merges). Fitted on 2015–2017, scored on 2018: gain in log-likelihood per
event over the state cover, 90 % interval from a bootstrap of 10-day blocks. Null: the phase of another year.

    python -I scripts/topo/phase_test.py --out runs/topo/phase_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncore.stochastic.creation_map import hat_weights  # noqa: E402
from cmap_calib import BANDS, grid_conditions  # noqa: E402
from cmap_zigzag import LAT_NODES, RO_NODES, ST_NODES  # noqa: E402

ENV = ((1, 5), (6, 12))
WINDOW = 6


def labels(mask, E):
    e = E[mask[E[:, 0]] & mask[E[:, 1]]]
    n = mask.shape[0]
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    return np.where(mask, lab, -1)


def pair_events(f0, f1, E, level):
    """Events between two days of a field: (births, splits, deaths, merges, alive on day 0) as vertex lists."""
    m0, m1 = f0 <= level, f1 <= level
    A, B = labels(m0, E), labels(m1, E)
    # the union of the two subcomplexes: an edge is in it when it is in X_t or in X_{t+1}
    e = E[(m0[E[:, 0]] & m0[E[:, 1]]) | (m1[E[:, 0]] & m1[E[:, 1]])]
    n = len(f0)
    _, U = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)

    def regions(lab, f):
        out = []
        for c in np.unique(lab[lab >= 0]):
            reg = np.where(lab == c)[0]
            out.append((int(reg[np.argmin(f[reg])]), reg))
        return out

    a_of, b_of = {}, {}
    alive = []
    for v, reg in regions(A, f0):
        a_of.setdefault(U[v], []).append((v, reg))
        alive.append(v)
    for v, reg in regions(B, f1):
        b_of.setdefault(U[v], []).append((v, reg))
    births, splits, deaths, merges = [], [], [], []
    for c, bs in b_of.items():
        if c not in a_of:
            births += [v for v, _ in bs]
        elif len(bs) > 1:
            regA = np.concatenate([r for _, r in a_of[c]])
            keep = max(range(len(bs)), key=lambda k: (np.isin(bs[k][1], regA).sum(), -f1[bs[k][0]]))
            splits += [v for k, (v, _) in enumerate(bs) if k != keep]
    for c, as_ in a_of.items():
        if c not in b_of:
            deaths += [v for v, _ in as_]
        elif len(as_) > 1:
            keep = min(range(len(as_)), key=lambda k: f0[as_[k][0]])
            merges += [v for k, (v, _) in enumerate(as_) if k != keep]
    return births, splits, deaths, merges, alive


class Mesh:
    def __init__(self, a):
        from ncore.forecast import Forecaster
        from ph_bands import law_kw
        fc = Forecaster(a.data, {"law": "core:" + json.dumps(law_kw(a.law))})
        model = fc.models["law"]
        self.pi, self.remap, mesh = model.core.pi, model.remap, model.mesh
        self.E = np.asarray(mesh.edges)
        xyz = np.asarray(mesh.xyz, dtype=float)
        self.lat = np.rad2deg(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
        ar = model.core.ops.mass.double().numpy()
        self.area = ar / ar.sum()
        self.glat = np.asarray(fc.lat)
        self.fwd, self.inv, self.deg = self.pi.fwd.double(), self.pi.inv.double(), self.pi.deg
        self.rdt = (self.remap.to_mesh_S if self.remap.sparse else self.remap.to_mesh_T).dtype
        self.w_lat = hat_weights(torch.as_tensor(np.abs(self.lat)), LAT_NODES).numpy()

    def coef(self, x):
        return self.remap.scalar_to_mesh(torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=self.rdt)).double() @ self.fwd

    def band(self, c, lo, hi):
        return ((c * ((self.deg >= lo) & (self.deg <= hi)).double()) @ self.inv).numpy().astype(np.float32)


def annual_basis(doy):
    w = 2 * np.pi * np.asarray(doy) / 365.25
    return np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1)


def quadrature(x):
    """Eddy part (zonal wavenumber ≥ 1) of grid fields [..., lon] and its zonal Hilbert transform."""
    f = np.fft.rfft(x, axis=-1)
    f[..., 0] = 0
    return np.fft.irfft(f, n=x.shape[-1], axis=-1), np.fft.irfft(-1j * f, n=x.shape[-1], axis=-1)


def features(M, F, doy, clim=None, scale=None, first=0):
    """Feature fields [D, V] by group from grid fields F [D, 7 channels, H, W] (order of cmap_zigzag.CH)."""
    ro, S = grid_conditions(F[:, 2], F[:, 3], F[:, 4], F[:, 1], M.glat, F[:, 5], F[:, 6])
    ro, S = M.band(M.coef(ro), 0, 12), M.band(M.coef(S), 0, 12)
    w_r = hat_weights(torch.as_tensor(ro), RO_NODES).numpy()
    w_s = hat_weights(torch.as_tensor(S), ST_NODES).numpy()
    cover = [M.w_lat[i][None] * w_r[j] * w_s[k] for i in range(4) for j in range(3) for k in range(3)]
    B = annual_basis(doy)
    if clim is None:
        clim = [np.linalg.lstsq(B[first:], F[first:, c].reshape(len(B) - first, -1), rcond=None)[0] for c in (0, 1)]
    waves, new_scale = {}, {}
    for ci, name in enumerate("zt"):
        an = F[:, ci] - (B @ clim[ci]).reshape(F[:, ci].shape)
        c, h = (M.coef(x) for x in quadrature(an))
        for bi, (lo, hi) in enumerate(ENV):
            waves[name, bi] = (M.band(c, lo, hi), M.band(h, lo, hi))
    belt = np.clip(np.abs(M.lat) // 10, 0, 8).astype(int)
    for k, (c, h) in waves.items():
        if scale is None:
            r = np.array([np.sqrt((c[:, belt == b] ** 2 + h[:, belt == b] ** 2).mean() / 2) for b in range(9)])
            new_scale[k] = r[belt].astype(np.float32)
        s = (scale or new_scale)[k]
        waves[k] = (c / s, h / s)
    amp, val, quad, cross, tim = [], [], [], [], []
    for bi in range(len(ENV)):
        (zc, zh), (tc, th) = waves["z", bi], waves["t", bi]
        amp += [np.hypot(zc, zh), np.hypot(tc, th)]
        val += [zc, tc]
        quad += [zh, th]
        cross += [(zc * tc + zh * th) / 2, (zc * th - zh * tc) / 2]  # in phase; quadrature (warm air ahead of the trough)
        for k in (1, 2):
            for fn in (np.cos, np.sin):
                w = fn(2 * np.pi * k * np.arange(WINDOW) / WINDOW) * 2 / WINDOW
                x = np.full_like(zc, np.nan)
                x[WINDOW - 1:] = sum(w[j] * zc[WINDOW - 1 - j:len(zc) - j] for j in range(WINDOW))
                tim.append(x)
    g = {"cover": cover, "amp": amp, "val": val, "quad": quad, "cross": cross, "time": tim}
    return {k: np.stack(v, -1).astype(np.float32) for k, v in g.items()}, clim, scale or new_scale


def events(M, F, sig, level):
    """Per band × field: lists of (day t, vertex, sign) for births, splits, deaths, merges, alive."""
    out = {}
    for fi, name in enumerate(("z500", "t850")):
        c = M.coef(F[:, fi])
        for bi, (lo, hi) in enumerate(BANDS):
            xb = M.band(c, lo, hi).astype(np.float64)
            key = f"{name} n{lo}-{hi}"
            ev = {k: [] for k in ("birth", "split", "death", "merge", "alive")}
            for t in range(len(xb) - 1):
                for sg in (1, -1):
                    for k, vs in zip(ev, pair_events(sg * xb[t], sg * xb[t + 1], M.E, -level * sig[name][bi])):
                        ev[k] += [(t, v, sg) for v in vs]
            out[key] = {k: np.array(v, dtype=int).reshape(-1, 3) for k, v in ev.items()}
            print(key, {k: round(len(v) / (len(xb) - 1), 2) for k, v in ev.items()}, flush=True)
    return out


MODELS = {"lat": (), "cover": ("cover",), "+amp": ("cover", "amp"), "+value": ("cover", "amp", "val"),
          "+phase": ("cover", "amp", "val", "quad", "cross"),
          "+phase+time": ("cover", "amp", "val", "quad", "cross", "time")}


def design(M, G, groups, days, verts=None):
    """Rows: all vertices of ``days`` (verts None) or the pairs (days, verts). Wave features interact with |lat| nodes."""
    cols = []
    if not groups:
        lat = M.w_lat.T.astype(np.float32)
        return np.tile(lat, (len(days), 1)) if verts is None else lat[verts]
    for g in groups:
        x = G[g][days] if verts is None else G[g][days, verts]
        x = x.reshape(-1, x.shape[-1])
        if g == "cover":
            cols.append(x)
        else:
            wl = np.tile(M.w_lat.T, (len(days), 1)) if verts is None else M.w_lat.T[verts]
            cols.append((x[:, :, None] * wl[:, None, :].astype(np.float32)).reshape(len(x), -1))
    return np.concatenate(cols, 1)


def newton(X, y, off, kind, ridge, iters=25):
    """Poisson (y counts, off exposure) or logistic fit with a ridge; X float32 [n, p]."""
    X = torch.as_tensor(X)
    y, off = torch.as_tensor(y, dtype=torch.float32), torch.as_tensor(off, dtype=torch.float32)
    p = X.shape[1]
    b = torch.zeros(p)
    mean = float(y.sum() / off.sum())
    b0 = np.log(mean) if kind == "poisson" else np.log(mean / (1 - mean))
    R = ridge * torch.eye(p)

    def nll(b):
        e = (X @ b + b0).clamp(-30, 20)
        ll = (y * e - off * e.exp()) if kind == "poisson" else (y * e - torch.nn.functional.softplus(e))
        return float(-ll.double().sum() + 0.5 * ridge * (b * b).sum())

    cur = nll(b)
    for _ in range(iters):
        e = (X @ b + b0).clamp(-30, 20)
        mu = off * e.exp() if kind == "poisson" else torch.sigmoid(e)
        w = mu if kind == "poisson" else mu * (1 - mu)
        g = X.T @ (y - mu) - ridge * b
        step = torch.linalg.solve((X * w[:, None]).T @ X + R, g)
        s = 1.0
        while (new := nll(b + s * step)) > cur and s > 1e-3:
            s /= 2
        if cur - new < 1e-3:
            break
        b, cur = b + s * step, new
    return b.numpy(), b0


def score(X, y, off, b, b0, kind, day, D):
    """Log-likelihood by day [D]."""
    e = np.clip(X @ b + b0, -30, 20).astype(np.float64)
    ll = y * e - off * np.exp(e) if kind == "poisson" else y * e - np.logaddexp(0, e)
    return np.bincount(day, ll, D), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--meta", default="runs/topo/cal17s/zigzag_measure.json", help="band thresholds")
    ap.add_argument("--train", type=int, nargs="+", default=[2015, 2016, 2017])
    ap.add_argument("--test", type=int, default=2018)
    ap.add_argument("--ridge", type=float, default=3.0)
    ap.add_argument("--out", default="runs/topo/phase_test.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    M = Mesh(a)
    meta = json.load(open(a.meta))["_meta"]
    lev = {int(l): i for i, l in enumerate(np.load(os.path.join(a.data, "static.npz"))["levels"])}

    def load(y):
        g = lambda v, l: np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r")[:, lev[l]]  # noqa: E731
        return np.stack([g("z", 500), g("t", 850), g("u", 500), g("v", 500), g("t", 500), g("q", 500), g("q", 850)], 1).astype(np.float64)

    yrs = a.train + [a.test]
    parts = [load(y) for y in yrs]
    F = np.concatenate(parts)
    doy = np.concatenate([np.arange(len(p)) for p in parts])
    ntr = sum(len(p) for p in parts[:-1])
    D = len(F)
    _, clim, scale = features(M, F[:ntr], doy[:ntr])
    G, _, _ = features(M, F, doy, clim, scale)
    print("features", {k: v.shape[-1] for k, v in G.items()}, "days", D, "train", ntr, flush=True)
    ev = events(M, F, meta["sigma"], meta["level"])
    np.savez(os.path.splitext(a.out)[0] + "_fit.npz", **{f"clim{i}": c for i, c in enumerate(clim)},
             **{f"scale_{n}{b}": s for (n, b), s in scale.items()})
    # null: the wave features of the same calendar day one year later (cyclic within train; 2018 takes 2017)
    shift = np.concatenate([np.arange(D)[365:ntr], np.arange(365)])
    shift = np.concatenate([shift, np.arange(ntr - 365, ntr)])[:D]
    Gn = {k: (v if k == "cover" else v[shift]) for k, v in G.items()}
    tr_days, te_days = np.arange(WINDOW - 1, ntr - 1), np.arange(ntr, D - 1)
    tr_days = tr_days[~np.isin(shift[tr_days], np.arange(WINDOW - 1))]
    rng = np.random.default_rng(0)
    nb = (len(te_days) + 9) // 10
    res = {}
    models = {**MODELS, "null(+phase+time)": MODELS["+phase+time"]}
    V = len(M.lat)
    for key, e in ev.items():
        for what in ("birth", "split", "death", "merge"):
            for sgn in (0, 1, -1):
                if what in ("split", "merge") and sgn:
                    continue
                rows = {}
                sel = lambda r, dd: r[np.isin(r[:, 0], dd) & ((r[:, 2] == sgn) | (sgn == 0))]  # noqa: E731
                n_te = len(sel(e[what], te_days))
                for name, gr in models.items():
                    g = Gn if name.startswith("null") else G
                    if what in ("birth", "split"):
                        kind = "poisson"

                        def make(dd):
                            r = sel(e[what], dd)
                            y = np.zeros((len(dd), V), np.float32)
                            np.add.at(y, (np.searchsorted(dd, r[:, 0]), r[:, 1]), 1)
                            return (design(M, g, gr, dd), y.ravel(), np.tile(M.area, len(dd)).astype(np.float32),
                                    np.repeat(np.arange(len(dd)), V))
                    else:
                        kind = "logit"

                        def make(dd):
                            r = sel(e["alive"], dd)
                            hit = {tuple(x) for x in sel(e[what], dd)}
                            y = np.array([tuple(x) in hit for x in r], np.float32)
                            return design(M, g, gr, r[:, 0], r[:, 1]), y, np.ones(len(r), np.float32), np.searchsorted(dd, r[:, 0])
                    X, y, off, _ = make(tr_days)
                    b, b0 = newton(X, y, off, kind, a.ridge)
                    del X
                    X, y, off, day = make(te_days)
                    ll, eta = score(X, y, off, b, b0, kind, day, len(te_days))
                    # share of the events in the tenth of the area (or of the structures) with the highest rate
                    o = np.argsort(-eta)
                    top = np.cumsum(off[o]) <= 0.1 * off.sum()
                    rows[name] = {"ll": ll, "top10": float(y[o][top].sum() / max(y.sum(), 1)), "p": X.shape[1]}
                    del X
                r = {"n_test": n_te, "per_day": n_te / len(te_days)}
                blk = np.arange(len(te_days)) // 10
                cnt = np.bincount(np.searchsorted(te_days, sel(e[what], te_days)[:, 0]), minlength=len(te_days))
                Cb = np.bincount(blk, cnt, nb)
                pick = rng.integers(0, nb, (2000, nb))
                for name in models:
                    base = "lat" if name == "cover" else "cover"
                    d = np.bincount(blk, rows[name]["ll"] - rows[base]["ll"], nb)
                    bs = d[pick].sum(1) / np.maximum(Cb[pick].sum(1), 1)
                    r[name] = {"gain": float(d.sum() / max(n_te, 1)), "ci": np.percentile(bs, [5, 95]).tolist(),
                               "top10": rows[name]["top10"], "p": rows[name]["p"]}
                d = np.bincount(blk, rows["+phase"]["ll"] - rows["+value"]["ll"], nb)
                bs = d[pick].sum(1) / np.maximum(Cb[pick].sum(1), 1)
                r["quadrature"] = {"gain": float(d.sum() / max(n_te, 1)), "ci": np.percentile(bs, [5, 95]).tolist()}
                tag = f"{key} {what}" + {0: "", 1: " low", -1: " high"}[sgn]
                res[tag] = r
                print(f"{tag:26s} n {n_te:5d} | " + " | ".join(
                    f"{k} {v['gain']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]" + (f" t10 {100 * v['top10']:.0f}%" if "top10" in v else "")
                    for k, v in r.items() if isinstance(v, dict) and k != "lat"), flush=True)
                json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
