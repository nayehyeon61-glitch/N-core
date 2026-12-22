"""How solid are the births, splits, merges and deaths of ERA5? Three tests (design.md §65.16).

``null``: does a linear Gaussian atmosphere with the same space-time covariance make the same events? The band fields
less their annual cycle are cut into 91-day segments; in each segment every frequency of all vertices is turned by the
same random phase (Prichard & Theiler 1994), which keeps all auto- and cross-spectra (spatial patterns, propagation,
seasonal and latitudinal variance) and removes everything else, and the annual cycle is put back. What ERA5 has beyond
the surrogates is not in the spectrum. In a Gaussian, zonally homogeneous process splits and merges are equally
frequent (time reversal = reflection in longitude), so splits − merges is an arrow of time.

``sampling``: is a birth between two days a new structure or one that moved? With 6-hourly fields the regions of 00 UTC
on day t and on day t + 1 are joined through the inclusions at 06, 12, 18 UTC (components of the space-time
complex). A day-to-day birth whose region is joined to a region of day t this way has moved, not been born.

``phase``: does the wave phase (``phase_test.py``) tell the sign of the births that are left when the moved ones are
taken out? Fields of 00 UTC, laws fitted on 2015–2017, gain per event over latitude alone on 2018.

    python -I scripts/topo/event_robust.py null --key "z500 n13-20"
    python -I scripts/topo/event_robust.py sampling --key "z500 n13-20"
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
from phase_test import WINDOW, Mesh, annual_basis, design, features, labels, newton, pair_events, score  # noqa: E402

BELTS = {"0-30": (0, 30), "30-60": (30, 60), "60-90": (60, 91)}
KINDS = ("birth", "split", "death", "merge", "alive")


def load(a, M, root, years):
    name, band = a.key.split()
    lo, hi = map(int, band[1:].split("-"))
    var, p = {"z500": ("z", 500), "t850": ("t", 850)}[name]
    lev = list(np.load(os.path.join(root, "static.npz"))["levels"]).index(p)
    X = [np.asarray(np.load(os.path.join(root, str(y), f"{var}.npy"), mmap_mode="r")[:, lev], np.float64) for y in years]
    sig = json.load(open(a.meta))["_meta"]["sigma"][name][0 if lo == 13 else 1]
    return [M.band(M.coef(x), lo, hi).astype(np.float64) for x in X], sig


def count(M, x, L, seg):
    """Events per day by segment, kind and sign [S, 5, 2]."""
    out = np.zeros((seg.max() + 1, len(KINDS), 2))
    days = np.zeros(seg.max() + 1)
    for t in range(len(x) - 1):
        if seg[t] != seg[t + 1]:
            continue
        days[seg[t]] += 1
        for j, sg in enumerate((1, -1)):
            for k, vs in enumerate(pair_events(sg * x[t], sg * x[t + 1], M.E, -L)):
                out[seg[t], k, j] += len(vs)
    return out / days[:, None, None]


def surrogate(an, n, rng):
    """Same-phase surrogate of the anomalies [T, V] in segments of n steps (Prichard & Theiler 1994)."""
    y = np.empty_like(an)
    for s in range(0, len(an), n):
        f = np.fft.rfft(an[s:s + n], axis=0)
        ph = np.exp(2j * np.pi * rng.random(len(f)))
        ph[0] = 1
        if len(an[s:s + n]) % 2 == 0:
            ph[-1] = 1
        y[s:s + n] = np.fft.irfft(f * ph[:, None], n=len(an[s:s + n]), axis=0)
    return y


def null(a, M):
    xs, sig = load(a, M, a.data, a.years)
    x = np.concatenate(xs)
    B = annual_basis(np.concatenate([np.arange(len(v)) for v in xs]))
    mean = B @ np.linalg.lstsq(B, x, rcond=None)[0]
    an = x - mean
    n = a.segment
    S = len(x) // n
    seg = np.repeat(np.arange(S), n)
    an, mean = an[: S * n], mean[: S * n]
    era = count(M, an + mean, a.level * sig, seg)
    rng = np.random.default_rng(a.seed)
    sur = []
    for _ in range(a.n):
        sur.append(count(M, surrogate(an, n, rng) + mean, a.level * sig, seg))
    sur = np.array(sur)  # [n, S, 5, 2]
    pick = rng.integers(0, S, (4000, S))

    def line(name, f):
        e, s = f(era), f(sur.mean(0))
        ci = lambda v: np.percentile(v[pick].mean(1), [5, 95])  # noqa: E731
        d = e - s
        r = {"era5": e.mean(), "era5_ci": ci(e).tolist(), "null": s.mean(), "null_runs": [float(f(v).mean()) for v in sur],
             "diff": d.mean(), "diff_ci": ci(d).tolist()}
        print(f"{a.key} {name:16s} ERA5 {r['era5']:7.3f} [{r['era5_ci'][0]:.3f},{r['era5_ci'][1]:.3f}] | same spectrum {r['null']:7.3f} "
              f"(runs {min(r['null_runs']):.3f}–{max(r['null_runs']):.3f}) | difference {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f},{r['diff_ci'][1]:+.3f}]",
              flush=True)
        return r

    tot = lambda k: (lambda v: v[:, k].sum(-1))  # noqa: E731
    out = {k: line(k, tot(i)) for i, k in enumerate(KINDS)}
    out["split share"] = line("split share", lambda v: v[:, 1].sum(-1) / (v[:, 0] + v[:, 1]).sum(-1))
    out["split - merge"] = line("split - merge", lambda v: (v[:, 1] - v[:, 3]).sum(-1))
    out["lifetime"] = line("lifetime (days)", lambda v: v[:, 4].sum(-1) / (v[:, 2] + v[:, 3]).sum(-1))
    out["low - high"] = line("births low - high", lambda v: v[:, 0, 0] - v[:, 0, 1])
    return out


def chain(M, xs, L):
    """Regions of the last snapshot and of the first joined through the inclusions of all snapshots xs [K, V]."""
    K, V = xs.shape
    mk = xs <= -L
    e = np.concatenate([M.E[mk[k][M.E[:, 0]] & mk[k][M.E[:, 1]]] + k * V for k in range(K)])
    v = np.concatenate([np.where(mk[k] & mk[k + 1])[0] + k * V for k in range(K - 1)])
    e = np.concatenate([e, np.stack([v, v + V], 1)])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(K * V, K * V)), directed=False)
    return lab.reshape(K, V)


def sampling(a, M):
    out = {}
    xs, sig = load(a, M, a.data6, a.years6)
    L = a.level * sig
    alat = np.abs(M.lat)
    belt = np.array([next(i for i, (lo, hi) in enumerate(BELTS.values()) if lo <= v < hi) for v in alat])
    c = {k: np.zeros(4) for k in ("pair_birth", "moved", "chain_birth", "missed", "pair_split", "chain_split",
                                  "pair_death", "gone_moved", "chain_death", "chain_merge", "regions")}
    step = {h: np.zeros(4) for h in (6, 12, 24)}
    days = 0

    def add(d, v):
        d[belt[v]] += 1
        d[3] += 1

    seg = 4 * a.segment
    if a.surrogate:
        rng = np.random.default_rng(a.seed)
        for i, x in enumerate(xs):
            B = annual_basis(np.arange(len(x)) / 4)
            mean = B @ np.linalg.lstsq(B, x, rcond=None)[0]
            xs[i] = surrogate(x - mean, seg, rng) + mean
    for x in xs:
        for t in range(0, len(x) - 4, 4 * a.stride):
            if t // seg != (t + 4) // seg:
                continue
            days += 1
            for sg in (1, -1):
                s = sg * x[t:t + 5]
                lab = chain(M, s, L)
                b, sp, d, m, _ = pair_events(s[0], s[4], M.E, -L)
                first, last = set(lab[0][s[0] <= -L]), set(lab[4][s[4] <= -L])
                pb = set(b)
                for v in b:
                    add(c["pair_birth"], v)
                    if lab[4, v] in first:
                        add(c["moved"], v)
                for v in sp:
                    add(c["pair_split"], v)
                for v in d:
                    add(c["pair_death"], v)
                    if lab[0, v] in last:
                        add(c["gone_moved"], v)
                # regions of the two ends and their space-time component
                ends = {}
                for k in (0, 4):
                    lb = labels(s[k] <= -L, M.E)
                    for r in np.unique(lb[lb >= 0]):
                        reg = np.where(lb == r)[0]
                        v = int(reg[np.argmin(s[k, reg])])
                        ends.setdefault(int(lab[k, v]), {0: [], 4: []})[k].append(v)
                for g in ends.values():
                    A, B = g[0], g[4]
                    for v in B:
                        add(c["regions"], v)
                    if not A:
                        for v in B:
                            add(c["chain_birth"], v)
                            if v not in pb:
                                add(c["missed"], v)
                    elif not B:
                        for v in A:
                            add(c["chain_death"], v)
                    else:
                        for v in sorted(B, key=lambda v: s[4, v])[1:]:
                            add(c["chain_split"], v)
                        for v in sorted(A, key=lambda v: s[0, v])[1:]:
                            add(c["chain_merge"], v)
                for h in step:
                    q = h // 6
                    for k in range(0, 4, q):
                        for v in pair_events(s[k], s[k + q], M.E, -L)[0]:
                            add(step[h], v)
    for i, bn in enumerate([*BELTS, "all"]):
        g = {k: v[i] / days for k, v in c.items()}
        r = {**g, "moved_share": g["moved"] / max(g["pair_birth"], 1e-9), "missed_share": g["missed"] / max(g["chain_birth"], 1e-9),
             "split_share_pair": g["pair_split"] / max(g["pair_split"] + g["pair_birth"], 1e-9),
             "split_share_chain": g["chain_split"] / max(g["chain_split"] + g["chain_birth"], 1e-9),
             "births_per_day_by_step": {h: v[i] / days for h, v in step.items()}}
        out[bn] = r
        print(f"{a.key} {bn:5s} births/day by daily pairs {g['pair_birth']:.2f}, of them moved {100 * r['moved_share']:.0f} % | through 6 h "
              f"{g['chain_birth']:.2f} (missed by daily pairs {100 * r['missed_share']:.0f} %) | split share {100 * r['split_share_pair']:.0f} % → "
              f"{100 * r['split_share_chain']:.0f} % | splits − merges {g['chain_split'] - g['chain_merge']:+.2f} | births/day at steps "
              + ", ".join(f"{h} h {v:.1f}" for h, v in r["births_per_day_by_step"].items()), flush=True)
    return out


def phase(a, M):
    years = a.years
    xs, sig = load(a, M, a.data6, years)
    L = a.level * sig
    lev = {int(v): i for i, v in enumerate(np.load(os.path.join(a.data6, "static.npz"))["levels"])}
    z, t = (np.concatenate([np.asarray(np.load(os.path.join(a.data6, str(y), f"{v}.npy"), mmap_mode="r")[::4, lev[p]], np.float64)
                            for y in years]) for v, p in (("z", 500), ("t", 850)))
    nd = [len(x) // 4 for x in xs]
    if a.surrogate:  # z500 and t850 of all degrees turned by the same phases: the linear relations between bands stay
        rng = np.random.default_rng(a.seed)
        name, band = a.key.split()
        lo, hi = map(int, band[1:].split("-"))
        zs, ts = [], []
        for i, y in enumerate(years):
            g = np.concatenate([np.asarray(np.load(os.path.join(a.data6, str(y), f"{v}.npy"), mmap_mode="r")[:, lev[p]],
                                           np.float64).reshape(len(xs[i]), -1) for v, p in (("z", 500), ("t", 850))], 1)
            B = annual_basis(np.arange(len(g)) / 4)
            mean = B @ np.linalg.lstsq(B, g, rcond=None)[0]
            g = (surrogate(g - mean, 4 * a.segment, rng) + mean).reshape(len(g), 2, *z.shape[1:])
            xs[i] = M.band(M.coef(g[:, 0 if name == "z500" else 1]), lo, hi).astype(np.float64)
            zs.append(g[::4, 0])
            ts.append(g[::4, 1])
        z, t = np.concatenate(zs), np.concatenate(ts)
    doy = np.concatenate([np.arange(n) for n in nd])
    o = np.zeros_like(z)
    F = np.stack([z, t, o, o, o + 250, o, o], 1)  # the state-cover channels are not used
    ntr = sum(nd[:-1])
    _, clim, scale = features(M, F[:ntr], doy[:ntr])
    G, _, _ = features(M, F, doy, clim, scale)
    ev = {k: [] for k in ("daily births", "new (6 h)", "moved or split off", "splits (6 h)")}
    d0 = 0
    for x in xs:
        for d in range(len(x) // 4 - 1):
            for sg in (1, -1):
                q = sg * x[4 * d:4 * d + 5]
                lab = chain(M, q, L)
                b = pair_events(q[0], q[4], M.E, -L)[0]
                first = set(lab[0][q[0] <= -L])
                ev["daily births"] += [(d0 + d, v, sg) for v in b]
                ev["moved or split off"] += [(d0 + d, v, sg) for v in b if lab[4, v] in first]
                lb, comp = labels(q[4] <= -L, M.E), {}
                for r in np.unique(lb[lb >= 0]):
                    reg = np.where(lb == r)[0]
                    v = int(reg[np.argmin(q[4, reg])])
                    comp.setdefault(int(lab[4, v]), []).append(v)
                for g, vs in comp.items():
                    if g not in first:
                        ev["new (6 h)"] += [(d0 + d, v, sg) for v in vs]
                    else:
                        ev["splits (6 h)"] += [(d0 + d, v, sg) for v in sorted(vs, key=lambda v: q[4, v])[1:]]
        d0 += len(x) // 4
    D, V = len(z), len(M.lat)
    tr, te = np.arange(WINDOW - 1, ntr - 1), np.arange(ntr, D - 1)
    Xl = {k: design(M, G, (), dd) for k, dd in (("tr", tr), ("te", te))}
    Xp = {k: np.concatenate([Xl[k], design(M, G, ("amp", "val", "quad", "cross"), dd)], 1) for k, dd in (("tr", tr), ("te", te))}
    off = {k: np.tile(M.area, len(dd)).astype(np.float32) for k, dd in (("tr", tr), ("te", te))}
    day = np.repeat(np.arange(len(te)), V)
    blk = np.arange(len(te)) // 10
    rng, out = np.random.default_rng(0), {}
    for name, e in ev.items():
        e = np.array(e, dtype=int).reshape(-1, 3)
        for sgn, sn in ((1, "low"), (-1, "high"), (0, "both signs")):
            y = {}
            for k, dd in (("tr", tr), ("te", te)):
                r = e[np.isin(e[:, 0], dd) & ((e[:, 2] == sgn) | (sgn == 0))]
                y[k] = np.zeros((len(dd), V), np.float32)
                np.add.at(y[k], (np.searchsorted(dd, r[:, 0]), r[:, 1]), 1)
            ll = []
            for X in (Xl, Xp):
                b, b0 = newton(X["tr"], y["tr"].ravel(), off["tr"], "poisson", 3.0)
                ll.append(score(X["te"], y["te"].ravel(), off["te"], b, b0, "poisson", day, len(te))[0])
            d, n = np.bincount(blk, ll[1] - ll[0]), np.bincount(blk, y["te"].sum(1))
            pick = rng.integers(0, len(d), (2000, len(d)))
            ci = np.percentile(d[pick].sum(1) / n[pick].sum(1), [5, 95])
            out[f"{name} {sn}"] = {"per_day": float(n.sum() / len(te)), "gain": float(d.sum() / n.sum()), "ci": ci.tolist()}
            print(f"{a.key} {name:19s} {sn:10s} {n.sum() / len(te):6.2f}/day | phase gain over latitude {d.sum() / n.sum():+.3f} "
                  f"[{ci[0]:+.3f},{ci[1]:+.3f}] nats per event", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["null", "sampling", "phase"])
    ap.add_argument("--key", required=True, help='e.g. "z500 n13-20"')
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--data6", default="data/era5_5p625_6h")
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--meta", default="runs/topo/cal17s/zigzag_measure.json", help="band thresholds")
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--years6", type=int, nargs="+", default=[2017])
    ap.add_argument("--stride", type=int, default=1, help="sampling: every k-th day")
    ap.add_argument("--surrogate", action="store_true", help="sampling: the same on a same-spectrum surrogate")
    ap.add_argument("--segment", type=int, default=91)
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=3, help="number of surrogates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    M = Mesh(a)
    r = {"null": null, "sampling": sampling, "phase": phase}[a.mode](a, M)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
