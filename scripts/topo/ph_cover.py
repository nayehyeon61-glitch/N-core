"""Topological events of the Π field and the cover of their conditions (design.md §65.9–65.10).

감자 (12-21 18:05 KST): not a distance relation, but the topological distance relation that arises at creation and
annihilation in the creation/annihilation field, connected to a topology over the parameter conditions, so that a
topological covering of the annihilation situations measures the topological change.

Reading implemented here:
1. Events by topological distance. For one day from an analysis x₀: F₀ = the core alone, F₁ = the core with the Π law
   (deterministic), T = ERA5. The diagrams (lows and highs of z500, cold and warm centres of t850) are matched by the
   optimal partial (Wasserstein-2) matching with the diagonal (``diagram_matching``): no geographic distance enters,
   a structure that only moved is not an event (no double penalty).
     needed:  F₀ → T   (what the creation/annihilation field should do: features of T from the diagonal = creation
                        needed, features of F₀ to the diagonal = annihilation needed)
     done:    F₀ → F₁  (what the Π law did)
   The weight of an event is its distance to the diagonal (half its persistence), the topological size of the change.
2. Conditions. Each event gets the conditions of x₀ at its critical vertex (the centre that is born or dies): |lat|,
   Eady growth rate 850–300 hPa, Brunt–Väisälä N, q700, z500 and t850 anomalies, local winter-ness.
3. Cover and nerve (Mapper; Singh, Mémoli, Carlsson 2007). The lens (|lat|, Eady) is covered by overlapping
   rectangles; the events in each are clustered (single linkage in the standardised conditions); clusters are nodes,
   two nodes are joined when they share events. The same cover is built for the needed and for the done events; the
   topological change is read as (a) per node the done/needed ratio of creation and annihilation (persistence
   weighted), (b) the Betti numbers of the two nerves, (c) the event mass the two disagree on.

    python -I scripts/topo/ph_cover.py collect --out runs/topo/cover --year 2017 --stride 3
    python -I scripts/topo/ph_cover.py analyse --out runs/topo/cover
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
from ncore.manifold.persistence import diagram, diagram_matching, grid_edges  # noqa: E402

OMEGA, G = 7.292e-5, 9.80665
FIELDS = (("z", 500, 1000.0), ("t", 850, 1.0))  # channel, level, persistence unit for the threshold below
THR = {"z500": 200.0, "t850": 1.0}  # an event counts when its feature's persistence is above this
COND = ("abslat", "eady", "N", "q700", "z500a", "t850a", "winter")


def world_specs(args):
    from ncore.forecast import CORE_E2
    specs = {}
    for name, path in (("pure", args.pure), ("law", args.law)):
        js = json.loads(open(path).read().partition("=")[2])
        kw = json.loads(json.dumps(CORE_E2))
        kw.update(structure_preserving=True, conservation=[])
        kw.update({k: v for k, v in js.items() if k not in ("warm_start", "equation")})
        specs[name] = "core:" + json.dumps(kw)
    return specs


def collect(a):
    from ncore.forecast import VARS, Forecaster
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    fc = Forecaster(a.data, world_specs(a))
    L, lev = fc.L, list(fc.levels)
    ch = {f"{v}{p}": VARS.index(v) * L + lev.index(p) for v, p, _ in FIELDS}
    days = [dt.date(a.year, 1, 1) + dt.timedelta(days=i) for i in range(0, 363, a.stride)]
    out = {k: [] for k in ("pure", "law", "truth", "cond")}
    lat = np.deg2rad(fc.lat)[:, None]
    for i0 in range(0, len(days), 12):
        dd = [d.isoformat() for d in days[i0:i0 + 12]]
        x0, t0 = fc.initial_state(dd)
        y = fc.run(x0, t0, days=1)
        tr = fc.truth(t0, 1)
        for w in ("pure", "law"):
            out[w].append(np.stack([y[w][:, 0, c] for c in ch.values()], 1))
        out["truth"].append(np.stack([tr[:, 0, c] for c in ch.values()], 1))
        # conditions of the analysis
        u, v, t, z, q = (x0[k].numpy().astype(np.float64) for k in ("u", "v", "t", "z", "q"))
        k3, k8, k5, k7 = lev.index(300), lev.index(850), lev.index(500), lev.index(700)
        dz = (z[:, k3] - z[:, k8]) / G
        th3, th8 = t[:, k3] * (1000 / 300) ** 0.2857, t[:, k8] * (1000 / 850) ** 0.2857
        N2 = G * (th3 - th8) / (0.5 * (th3 + th8)) / dz
        Nf = np.sqrt(np.clip(N2, 1e-6, None))
        shear = np.hypot(u[:, k3] - u[:, k8], v[:, k3] - v[:, k8]) / dz
        f = 2 * OMEGA * np.abs(np.sin(lat))
        eady = 0.31 * f * shear / Nf * 86400.0  # 1/day
        cl = fc.climatology(t0.tolist()).numpy()
        za = z[:, k5] - cl[:, VARS.index("z") * L + k5]
        ta = t[:, k8] - cl[:, VARS.index("t") * L + k8]
        doy = np.array([dt.date.fromisoformat(d).timetuple().tm_yday for d in dd])
        winter = np.cos(2 * np.pi * (doy - 15) / 365.25)[:, None, None] * np.sign(np.sin(lat))[None]
        abslat = np.broadcast_to(np.abs(np.rad2deg(lat))[None], za.shape)
        out["cond"].append(np.stack([abslat, eady, Nf, q[:, k7] * 1e3, za / G, ta,
                                     np.broadcast_to(winter, za.shape)], 1))
        print(f"{i0 + len(dd)}/{len(days)} days", flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "fields.npz"), dates=np.array([d.isoformat() for d in days]),
             lat=fc.lat, lon=fc.lon, names=np.array(list(ch)), cond_names=np.array(COND),
             **{k: np.concatenate(v).astype(np.float32) for k, v in out.items()})


# ---------------------------------------------------------------------------------------------------- events
def events(F0, F1, T, cond, E):
    """Lists of events (dict) of one day: kind (birth/death), source (needed/done), field, sign, persistence,
    conditions at the critical vertex."""
    rows = []
    for fi, name in enumerate(("z500", "t850")):
        for sign, sname in ((1.0, "low"), (-1.0, "high")):
            dg = {}
            for key, X in (("F0", F0), ("F1", F1), ("T", T)):
                D, pairs = diagram(torch.as_tensor(X[fi].reshape(-1).astype(np.float64)), E, sign)
                dg[key] = (D.numpy(), pairs)
            for src, (A, B) in (("needed", ("F0", "T")), ("done", ("F0", "F1"))):
                (DA, pa), (DB, pb) = dg[A], dg[B]
                _, died, born, _ = diagram_matching(DA, DB)
                for kind, D, pr, idx in (("death", DA, pa, died), ("birth", DB, pb, born)):
                    for i in idx:
                        p = float(D[i, 1] - D[i, 0])
                        if p <= THR[name]:
                            continue
                        v = int(pr[i, 0])
                        rows.append({"src": src, "kind": kind, "field": name, "struct": sname,
                                     "pers": p / THR[name], "cond": cond[:, v].tolist()})
    return rows


# ---------------------------------------------------------------------------------------------------- the cover
def mapper(X, lens, n_int=5, overlap=0.3, eps=1.2, min_size=3):
    """Nodes (lists of row indices) and edges of the Mapper graph of points X [n, d] (standardised) with the 2-D lens
    [n, 2] covered by n_int × n_int overlapping rectangles; single-linkage clusters with cut ``eps`` in each."""
    from scipy.cluster.hierarchy import fcluster, linkage
    lo, hi = lens.min(0), lens.max(0)
    w = (hi - lo) / (n_int - (n_int - 1) * overlap)
    nodes, cells = [], []
    for i in range(n_int):
        for j in range(n_int):
            a0 = lo + np.array([i, j]) * w * (1 - overlap)
            inside = np.where(((lens >= a0) & (lens <= a0 + w)).all(1))[0]
            if len(inside) < min_size:
                continue
            if len(inside) == 1:
                lab = np.ones(1, int)
            else:
                lab = fcluster(linkage(X[inside], "single"), eps, criterion="distance")
            for c in np.unique(lab):
                m = inside[lab == c]
                if len(m) >= min_size:
                    nodes.append(m)
                    cells.append((i, j))
    sets = [set(m.tolist()) for m in nodes]
    edges = [(a, b) for a in range(len(nodes)) for b in range(a + 1, len(nodes)) if sets[a] & sets[b]]
    return nodes, edges, cells


def betti(n_nodes, edges):
    parent = list(range(n_nodes))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    b0 = len({find(i) for i in range(n_nodes)})
    return b0, len(edges) - n_nodes + b0  # graph: β1 = E − V + β0


def analyse(a):
    d = np.load(os.path.join(a.out, "fields.npz"))
    pure, law, truth, cond = d["pure"], d["law"], d["truth"], d["cond"]  # [N, 2, H, W], cond [N, 7, H, W]
    N, _, H, W = pure.shape
    E = grid_edges(H, W)
    rows = []
    for i in range(N):
        for r in events(pure[i], law[i], truth[i], cond[i].reshape(len(COND), -1), E):
            r["day"] = i
            rows.append(r)
    json.dump(rows, open(os.path.join(a.out, "events.json"), "w"))
    res = {"n_days": N, "counts": {}}
    # totals per field, structure, kind, source (events per day and persistence-weighted)
    print("events per day (mass = Σ persistence / threshold per day)")
    for f in ("z500", "t850"):
        for s in ("low", "high"):
            for k in ("birth", "death"):
                nd = [r for r in rows if (r["field"], r["struct"], r["kind"]) == (f, s, k)]
                c = {src: (sum(r["src"] == src for r in nd) / N, sum(r["pers"] for r in nd if r["src"] == src) / N)
                     for src in ("needed", "done")}
                res["counts"][f"{f} {s} {k}"] = c
                print(f"  {f} {s:4s} {k:5s}: needed {c['needed'][0]:.2f} ({c['needed'][1]:.1f})  done {c['done'][0]:.2f} "
                      f"({c['done'][1]:.1f})")
    # the cover: all events of a field in one standardised condition space
    res["cover"] = {}
    for f in ("z500", "t850"):
        sub = [r for r in rows if r["field"] == f]
        X = np.array([r["cond"] for r in sub])
        mu, sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - mu) / sd
        lens = Z[:, [COND.index("abslat"), COND.index("eady")]]
        nodes, edges, cells = mapper(Z, lens, a.n_int, a.overlap, a.eps, a.min_size)
        src = np.array([r["src"] for r in sub])
        kind = np.array([r["kind"] for r in sub])
        pers = np.array([r["pers"] for r in sub])
        info = []
        for m in nodes:
            q = {}
            for k in ("birth", "death"):
                need = pers[m][(src[m] == "needed") & (kind[m] == k)].sum() / N
                done = pers[m][(src[m] == "done") & (kind[m] == k)].sum() / N
                q[k] = (need, done)
            info.append({"size": len(m), "cond_mean": (X[m].mean(0)).round(3).tolist(),
                         "birth_needed": q["birth"][0], "birth_done": q["birth"][1],
                         "death_needed": q["death"][0], "death_done": q["death"][1]})
        # the nerves of the needed and the done events alone, on the same cover
        nerve = {}
        for s in ("needed", "done"):
            for k in ("birth", "death"):
                sel = np.where((src == s) & (kind == k))[0]
                if len(sel) < a.min_size:
                    nerve[f"{s} {k}"] = {"nodes": 0, "edges": 0, "b0": 0, "b1": 0}
                    continue
                nn, ee, _ = mapper(Z[sel], lens[sel], a.n_int, a.overlap, a.eps, a.min_size)
                b0, b1 = betti(len(nn), ee)
                nerve[f"{s} {k}"] = {"nodes": len(nn), "edges": len(ee), "b0": b0, "b1": b1}
        # disagreement: Σ over nodes of |done − needed| (each event counted once by dividing by its node count)
        cnt = np.zeros(len(sub))
        for m in nodes:
            cnt[m] += 1
        mis = {}
        for k in ("birth", "death"):
            tot_need = pers[(src == "needed") & (kind == k)].sum() / N
            dis = 0.0
            for m in nodes:
                wgt = 1 / np.maximum(cnt[m], 1)
                need = (pers[m] * wgt)[(src[m] == "needed") & (kind[m] == k)].sum() / N
                done = (pers[m] * wgt)[(src[m] == "done") & (kind[m] == k)].sum() / N
                dis += abs(done - need)
            mis[k] = {"disagreement": dis, "needed_total": tot_need, "relative": dis / max(tot_need, 1e-12)}
        res["cover"][f] = {"nodes": info, "edges": edges, "nerve": nerve, "mismatch": mis,
                           "cond_mu": mu.tolist(), "cond_sd": sd.tolist()}
        print(f"\n{f}: Mapper of all events {len(nodes)} nodes, {len(edges)} edges, β = {betti(len(nodes), edges)}")
        for k, v in nerve.items():
            print(f"  nerve of {k:13s}: {v['nodes']} nodes {v['edges']} edges β0 {v['b0']} β1 {v['b1']}")
        for k, v in mis.items():
            print(f"  {k}: done vs needed disagreement over the cover {v['disagreement']:.2f} of needed "
                  f"{v['needed_total']:.2f} per day ({100 * v['relative']:.0f} %)")
        figure(a.out, f, info, edges, mu, sd)
    json.dump(res, open(os.path.join(a.out, "cover.json"), "w"), indent=1)


def figure(out, f, info, edges, mu, sd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos = np.array([[n["cond_mean"][0], n["cond_mean"][1]] for n in info])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, k, title in ((axs[0], "birth", "creation"), (axs[1], "death", "annihilation")):
        need = np.array([n[f"{k}_needed"] for n in info])
        done = np.array([n[f"{k}_done"] for n in info])
        ratio = np.log2((done + 0.05) / (need + 0.05))
        for a_, b_ in edges:
            ax.plot(pos[[a_, b_], 0], pos[[a_, b_], 1], color="#bbbbbb", lw=0.8, zorder=1)
        sc = ax.scatter(pos[:, 0], pos[:, 1], s=20 + 400 * need / max(need.max(), 1e-9), c=ratio, cmap="RdBu_r",
                        vmin=-2, vmax=2, edgecolor="#333333", lw=0.5, zorder=2)
        ax.set_xlabel("|latitude| (°)")
        ax.set_ylabel("Eady growth rate (1/day)")
        ax.set_title(f"{f} {title}: Π done / needed (log2); size = needed")
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.savefig(os.path.join(out, f"cover_{f}.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "analyse"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--pure", default="runs/topo/pure.arg")
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--n-int", type=int, default=5)
    ap.add_argument("--overlap", type=float, default=0.3)
    ap.add_argument("--eps", type=float, default=1.2)
    ap.add_argument("--min-size", type=int, default=3)
    a = ap.parse_args()
    collect(a) if a.mode == "collect" else analyse(a)


if __name__ == "__main__":
    main()
