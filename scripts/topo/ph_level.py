"""The level of the attractor in persistent homology: how much persistence ERA5 holds in the pairs of every depth,
layer, place and season (design.md §65.24)

The controller of ``ncore/stochastic/persistence_control.py`` does not compare energies but persistence diagrams. For
every controlled row p of the Π field's state (ζ and T on the 13 layers) the anomaly x′_p on the vertices is a field;
its lows are minimum–saddle pairs and its highs maximum–saddle pairs (``ncore.manifold.persistence.MergeForest``),
each with a persistence (the depth of the structure in its surroundings). This script finds them in the start states
of the collections of ``residual_memory.py collect --state`` (ERA5 after the model's own initialisation, three years)
and makes the reference of the controller:

    scale[p, v]          the standard deviation of x′_p at the vertex v (smoothed): the unit of a persistence there
    nodes[p, C]          the logarithms of the persistence in that unit at which the hats of the C depth classes sit
                         (quantiles of ERA5's pairs of that row: a partition of unity along the depth)
    level[s, g, p, v]    the mean (s = 0) and the annual cycle (cos, sin) of the persistence that is born at v, per
                         unit of area (the areas sum to 1), smoothed; group g = (low | high) × depth class
    count[g, p]          the mean number of pairs per field (their class weights summed)
    mean_log, sd_log, ar1 [g, p, k]   the reference model as in ``attractor_level.py``: the logarithm u of the ratio
                         (Σ_pairs q_c w_k pers + δ) / (level of the class + δ) of a class k of the cover (hats over
                         |latitude| × hemisphere) wanders about its mean with this deviation and returns with this
                         day-to-day correlation; δ = floor × the annual mean level (a class may hold no deep pair on
                         a day)

    python -I scripts/topo/ph_level.py --out runs/topo/memory_all/ph_level.pt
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
from attractor_level import LAT_NODES, classes  # noqa: E402
from ncore.manifold.persistence import MergeForest  # noqa: E402
from ncore.stochastic.creation_map import hat_weights  # noqa: E402

SIGNS = ["low", "high"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/memory_all/ph_level.pt"))
    ap.add_argument("--geo", default=os.path.join(ROOT, "runs/topo/turnover"), help="directory of geo.npz")
    ap.add_argument("--collections", nargs="+", default=tp.COLLECTIONS)
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/law.arg"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--smooth", type=int, default=tp.SMOOTH)
    ap.add_argument("--floor", type=float, default=0.2)
    ap.add_argument("--quantiles", type=float, nargs="+", default=[0.5, 0.8, 0.95],
                    help="the depth classes sit at these quantiles of the persistence of ERA5's pairs")
    ap.add_argument("--days", type=int, default=16, help="days per batch of fields")
    a = ap.parse_args()
    torch.set_num_threads(max(1, int(os.environ.get("NCORE_THREADS", "1"))))
    g = tp.geometry(argparse.Namespace(out=a.geo, world=a.world, data=a.data))
    M = tp.Mesh(g)
    area = g["area"].astype(np.float64)
    area = area / area.sum()
    V = len(area)
    W = classes(M.lat)  # [K, V]
    forest = MergeForest(g["edges"], V)
    C = len(a.quantiles)
    G = 2 * C
    # the unit of persistence: the standard deviation of the anomaly at every vertex
    xs, seasons = [], []
    for c in a.collections:
        Z = np.load(os.path.join(ROOT, c, "residual.npz"), allow_pickle=True)
        X = np.load(os.path.join(ROOT, c, "state_reg.npy"), mmap_mode="r")
        days = [dt.date.fromisoformat(str(d)) - dt.timedelta(days=1) for d in Z["dates"]]  # the start days
        doy = np.array([(d - dt.date(d.year, 1, 1)).days for d in days])  # 0-based, as ``pifield.season_basis``
        ang = 2 * np.pi * doy / 365.25
        seasons.append(np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1))
        xs.append((np.asarray(X[:, 0], dtype=np.float64) @ Z["inv"].astype(np.float64)).astype(np.float32))  # [T, P, V]
        print(os.path.basename(c.rstrip("/")), xs[-1].shape, flush=True)
    P = xs[0].shape[1]
    rows = np.arange(P - 1)  # ζ and T on the layers; ln pₛ (the last row) follows the terrain and is left out
    var = sum((x.astype(np.float64) ** 2).sum(0) for x in xs) / sum(len(x) for x in xs)  # [P, V]
    var = M.smooth(var, a.smooth)
    scale = np.sqrt(np.maximum(var, 0.09 * var.mean(-1, keepdims=True)))
    # the pairs of every day, row and sign
    rec = {k: [] for k in ("t", "p", "s", "v", "pers")}
    t0 = 0
    for x in xs:
        for i in range(0, len(x), a.days):
            f = torch.as_tensor(x[i:i + a.days][:, rows].astype(np.float64))  # [n, R, V]
            n, R = f.shape[:2]
            for s, sign in enumerate((1.0, -1.0)):
                tr = forest.lows(sign * f.reshape(n * R, V))
                keep = ~tr.alive & (tr.pers > 0)
                fi = tr.field[keep].numpy()
                rec["t"].append((t0 + i + fi // R).astype(np.int32))
                rec["p"].append(rows[fi % R].astype(np.int16))
                rec["s"].append(np.full(len(fi), s, dtype=np.int8))
                rec["v"].append(tr.vertex[keep].numpy().astype(np.int32))
                rec["pers"].append(tr.pers[keep].numpy().astype(np.float32))
        t0 += len(x)
        print("pairs so far", sum(len(q) for q in rec["t"]), flush=True)
    rec = {k: np.concatenate(v) for k, v in rec.items()}
    T = t0
    seas = np.concatenate(seasons)  # [T, 3]
    lp = np.log(rec["pers"].astype(np.float64) / scale[rec["p"], rec["v"]])  # the persistence in its local unit
    nodes = np.zeros((P, C))
    for p in rows:
        nodes[p] = np.quantile(lp[rec["p"] == p], a.quantiles)
    # the depth classes (hats over the logarithm) and the sums
    q = np.zeros((len(lp), C))
    for p in rows:
        m = rec["p"] == p
        q[m] = hat_weights(torch.as_tensor(lp[m]), nodes[p]).numpy().T
    grp = rec["s"].astype(np.int64)[:, None] * C + np.arange(C)[None]  # [N, C]
    wp = q * rec["pers"][:, None].astype(np.float64)  # the persistence a pair gives to every class
    idx_t = (rec["t"].astype(np.int64)[:, None] * G + grp) * P + rec["p"].astype(np.int64)[:, None]  # (t, g, p)
    num = torch.zeros(T * G * P, W.shape[0], dtype=torch.float64)
    cnt = torch.zeros(T * G * P, dtype=torch.float64)
    Wv = torch.as_tensor(W.T[rec["v"]])  # [N, K]
    idx_v = (grp * P + rec["p"].astype(np.int64)[:, None]) * V + rec["v"].astype(np.int64)[:, None]  # (g, p, v)
    SbE = torch.zeros(G * P * V, 3, dtype=torch.float64)
    seas_n = torch.as_tensor(seas[rec["t"]])  # [N, 3]
    for c in range(C):
        w = torch.as_tensor(wp[:, c:c + 1])
        num.index_add_(0, torch.as_tensor(idx_t[:, c]), w * Wv)
        cnt.index_add_(0, torch.as_tensor(idx_t[:, c]), torch.as_tensor(q[:, c]))
        SbE.index_add_(0, torch.as_tensor(idx_v[:, c]), w * seas_n)
    num = num.numpy().reshape(T, G, P, -1)
    count = cnt.numpy().reshape(T, G, P).mean(0)
    coef = np.einsum("cd,xd->cx", np.linalg.inv(seas.T @ seas), SbE.numpy()).reshape(3, G, P, V) / area
    coef = M.smooth(coef, a.smooth)
    coef[0] = np.maximum(coef[0], 1e-3 * coef[0].mean(-1, keepdims=True))
    coef[:, :, P - 1] = 0.0
    coef[0, :, P - 1] = 1.0  # the row that is not measured
    levK = np.einsum("kv,cgpv->cgpk", W * area, coef)
    delta = a.floor * np.maximum(levK[0], 1e-3 * levK[0].mean(-1, keepdims=True))  # as PersistenceControl.log_ratio
    lev_t = np.maximum(np.einsum("tc,cgpk->tgpk", seas, levK), delta[None])
    logs = np.log((num + delta[None]) / (lev_t + delta[None]))
    logs[:, :, P - 1] = 0.0
    m, sd = logs.mean(0), logs.std(0)
    sd[:, P - 1] = 1.0
    bounds = np.cumsum([0] + [len(x) for x in xs])
    z = [((logs[i:j] - m) / sd) for i, j in zip(bounds[:-1], bounds[1:])]
    ar1 = sum((y[1:] * y[:-1]).sum(0) for y in z) / np.maximum(sum((y[:-1] ** 2).sum(0) for y in z), 1e-30)
    ar1[:, P - 1] = 0.0
    groups = [[s, c] for s in SIGNS for c in range(C)]
    out = {"kind": "persistence", "level": torch.as_tensor(coef, dtype=torch.float32), "groups": groups,
           "signs": SIGNS, "classes": C, "quantiles": list(a.quantiles),
           "nodes": torch.as_tensor(nodes, dtype=torch.float32), "scale": torch.as_tensor(scale, dtype=torch.float32),
           "count": torch.as_tensor(count, dtype=torch.float32), "lat_nodes": LAT_NODES, "floor": a.floor,
           "mean_log": torch.as_tensor(m, dtype=torch.float32), "sd_log": torch.as_tensor(sd, dtype=torch.float32),
           "ar1": torch.as_tensor(ar1, dtype=torch.float32), "smooth": a.smooth,
           "collections": [os.path.basename(c.rstrip("/")) for c in a.collections]}
    torch.save(out, a.out)
    # what the diagrams of ERA5 look like
    L = (P - 1) // 2
    fields = {"zeta": slice(0, L), "temp": slice(L, 2 * L)}
    share = wp.sum(0) / wp.sum()
    print(f"pairs {len(lp)} in {T} days; share of all persistence by depth class: " + " ".join(f"{v:.2f}" for v in share))
    for f, r in fields.items():
        sel = (rec["p"] >= r.start) & (rec["p"] < r.stop)
        per_field = sel.sum() / (T * L * 2)
        qs = np.exp(np.quantile(lp[sel], [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))
        sh = wp[sel].sum(0) / wp[sel].sum()
        print(f"{f}: {per_field:.0f} lows and as many highs per field; persistence / local deviation at the 10/25/50/"
              f"75/90/95/99 % quantiles: " + " ".join(f"{v:.2f}" for v in qs) + "; share of persistence by class: "
              + " ".join(f"{v:.2f}" for v in sh))
        for l in (0, 3, 7, 10, 12):
            p = r.start + l
            line = f"   layer {l}: nodes " + " ".join(f"{np.exp(v):.2f}" for v in nodes[p]) + "; pairs per field by class "
            line += " | ".join(" ".join(f"{count[s * C + c, p]:.0f}" for c in range(C)) for s in range(2))
            print(line)
    for f, r in fields.items():
        line = f"{f}: sd of the log ratio and return time by group: "
        for gi, (s, c) in enumerate(groups):
            a1 = np.clip(np.median(ar1[gi, r]), 1e-6, 0.999)
            line += f"{s}{c} {np.median(sd[gi, r]):.2f} / {-1 / np.log(a1):.1f} d | "
        print(line)
    # the reference path against ERA5 itself: mean and variance of the score after 1/3/5/10 days (eps as the control)
    eps = 0.5
    for f, r in fields.items():
        line = f"{f} score of ERA5 after 1/3/5/10 d (mean/variance): "
        for gi, (s, c) in enumerate(groups):
            res = []
            for lag in (1, 3, 5, 10):
                at = np.clip(ar1[gi, r], 0, 0.999) ** lag
                e = np.concatenate([(y[lag:, gi, r] - y[:-lag, gi, r] * at) / np.sqrt(1 - (1 - eps**2) * at * at)
                                    for y in z])
                res.append(f"{e.mean():+.2f}/{e.var():.2f}")
            line += f"{s}{c} " + " ".join(res) + " | "
        print(line)
    print("saved", a.out)


if __name__ == "__main__":
    main()
