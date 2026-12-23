"""What a day asks of every pair: the training target of the operator of the topology (design.md §65.25).

감자 (12-23): the topology is the board and a generative model (flow matching) is its operator: it turns the board's
knobs, creation and annihilation, so that the forecast arrives at the future, which is known in the training data.

The board has one knob per pair of the persistence diagrams of a row of the Π field's state (ζ or T on a layer):
turning it changes that pair's persistence and nothing else of the diagram (``Triplets.tendency``). This script
reads from the past what the turns should have been. A day of the collections of
``residual_memory.py collect --state`` gives the one-day forecast f of the law world (the kind of state the operator
will see in a run) and the residual δ = truth − forecast, here without its standing part (mean and annual cycle at
every vertex: the business of the source). Two readings of δ for a pair a of f:

  direct   the change of the pair's persistence had the truth the same pairing, to first order:
           δ(saddle) − δ(minimum) for a low, δ(maximum) − δ(saddle) for a high
  fitted   the turns of all knobs of a field together that bring the forecast closest to the truth,
           δ ≈ Σ_a c_a B_a with B_a = ∓D_a / persistence_a (the shape of the part of its component that pair a
           owns: 1 at its extremum, 0 at its saddle and outside), by least squares with the areas as weights and a
           ridge of ``--ridge`` times the mean diagonal

both divided by the local standard deviation of the row in ERA5: a change of depth Δπ per day. How much of δ the
knobs carry at all is the share of its variance the fit explains, next to the share the same knobs explain of the
residual of another day of the same row (what any basis of that many functions of that size finds by chance).

    python -I scripts/topo/pair_target.py build --out runs/topo/pairs
    python -I scripts/topo/pair_target.py table --out runs/topo/pairs
    python -I scripts/topo/pair_target.py moves --out runs/topo/pairs      (knobs that also move a pair)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import types

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
COLLECTIONS = ["runs/topo/memory_15", "runs/topo/memory_16", "runs/topo/memory_all"]
SMOOTH = 8  # the local energy of the small scales: their square under a heat kernel of this degree
# one line per pair; the first block says where and what it is, the second is what the operator may look at
COLUMNS = ["day", "row", "sign", "vertex", "alive",
           "depth", "height", "parent_depth", "parent_step", "basin", "area", "log_ratio", "large", "small",
           "above", "below", "other", "direct", "fitted"]


def board(a):
    """The mesh and the measurement of ``PersistenceControl`` without a core: (geometry, the control)."""
    from ncore.stochastic.persistence_control import PersistenceControl
    g = dict(np.load(os.path.join(ROOT, a.geo), allow_pickle=True))
    fwd, inv = torch.as_tensor(g["fwd"]).double(), torch.as_tensor(g["inv"]).double()
    P = 2 * len(g["sigma"]) + 1
    L = len(g["sigma"])
    xyz = torch.as_tensor(g["xyz"]).double()
    xyz = xyz / xyz.norm(dim=1, keepdim=True)
    core = types.SimpleNamespace(sigma=g["sigma"], ops=types.SimpleNamespace(
        unit_xyz=xyz, mass=torch.as_tensor(g["area"]).double(), mesh=types.SimpleNamespace(edges=g["edges"])))
    pi = types.SimpleNamespace(inv=inv, fwd=fwd, deg=torch.as_tensor(g["deg"]).long(), P=P,
                               rows={"zeta": slice(0, L), "temp": slice(L, 2 * L), "lnps": slice(2 * L, P)})
    table = torch.load(os.path.join(ROOT, a.tables), weights_only=False)
    pc = PersistenceControl(core, pi, {"measure": "persistence", "tables": table, "reference": "level",
                                       "chunk": 10 ** 9})
    return g, pc


def collection(c):
    """(the residual of every day in its own modes, the start states, the modes on the vertices, the days, the
    samples i whose next sample is the next day: then X[i + 1, 0] is the truth on the day of residual i)."""
    Z = np.load(os.path.join(ROOT, c, "residual.npz"), allow_pickle=True)
    X = np.load(os.path.join(ROOT, c, "state_reg.npy"), mmap_mode="r")
    days = [dt.date.fromisoformat(str(d)) for d in Z["dates"]]
    ok = [i for i in range(len(days) - 1) if days[i + 1] - days[i] == dt.timedelta(days=1)]
    return Z["y"], X, Z["inv"].astype(np.float64), days, np.array(ok)


def season(days):
    doy = np.array([(d - dt.date(d.year, 1, 1)).days for d in days], dtype=np.float64)  # 0-based
    ang = 2 * np.pi * doy / 365.25
    return doy, np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)


def standing(a, R):
    """[3, R, V]: mean and annual cycle of the residual at every vertex, over all collections."""
    S, rhs = np.zeros((3, 3)), None
    for c in a.collections:
        y, _, inv, days, _ = collection(c)
        _, b = season(days)
        yv = y[:, :R].astype(np.float64) @ inv  # [T, R, V]
        S += b.T @ b
        rhs = np.einsum("ts,trv->srv", b, yv) + (0 if rhs is None else rhs)
    return np.linalg.solve(S, rhs.reshape(3, -1)).reshape(rhs.shape)


def fit_fields(lo, hi, dg_lo, V, w, ridge, shift):
    """The least squares of every field of a batch. ``lo`` / ``hi``: (triplets, direct change per entry) of the lows
    of f and of −f; ``dg_lo`` [F, V] the residual δ. → (fitted change per entry for lows and highs, per field: the
    share of δ's variance the fit explains, the same for the residual of the field ``shift`` fields on, the squared
    cosine between δ and the field that the direct changes make, and the gain that field would need)."""
    F = dg_lo.shape[0]
    ids, rows, cols, vals, fields, direct = [], [], [], [], [], []
    for s, (t, d_dir) in enumerate((lo, hi)):
        fin = (~t.alive).numpy()
        a, v, depth = (x.numpy() for x in t.ownership())
        key = np.full(len(t), -1, dtype=np.int64)
        key[fin] = np.arange(int(fin.sum()))
        ids.append(np.nonzero(fin)[0])
        fields.append(t.field.numpy()[fin] * 2 + s)
        direct.append(d_dir.numpy()[fin])
        rows.append(key[a])
        cols.append(v)
        vals.append((-1.0 if s == 0 else 1.0) * depth / t.pers.numpy()[a])  # B_a in the space of f
    n_lo = len(ids[0])
    order = np.argsort(np.concatenate(fields), kind="stable")  # the knobs of a field next to each other
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    n = len(order)
    S = sp.csr_matrix((np.concatenate(vals), (rank[np.concatenate([rows[0], rows[1] + n_lo])],
                                              np.concatenate(cols))), shape=(n, F * V))
    wv = np.tile(w, F)
    SW = S.multiply(wv[None, :]).tocsr()
    G = (SW @ S.T).tocsr()
    d = dg_lo.reshape(-1)
    d0 = np.roll(dg_lo, -shift, axis=0).reshape(-1)  # the residual of another day of the same row
    rhs, rhs0 = SW @ d, SW @ d0
    cdir = np.concatenate(direct)[order]
    start = np.searchsorted(np.concatenate(fields)[order] // 2, np.arange(F + 1))
    c, c0 = np.zeros(n), np.zeros(n)
    for f in range(F):
        sl = slice(start[f], start[f + 1])
        if sl.stop == sl.start:
            continue
        Gf = G[sl, sl].toarray()
        Gf[np.diag_indices_from(Gf)] += ridge * np.trace(Gf) / len(Gf)
        sol = np.linalg.solve(Gf, np.stack([rhs[sl], rhs0[sl]], 1))
        c[sl], c0[sl] = sol[:, 0], sol[:, 1]
    tot = (wv * d * d).reshape(F, V).sum(1)
    tot0 = (wv * d0 * d0).reshape(F, V).sum(1)
    part = lambda coef, x: (wv * (x - S.T @ coef) ** 2).reshape(F, V).sum(1)  # noqa: E731
    r2 = 1 - part(c, d) / np.maximum(tot, 1e-300)
    r2_0 = 1 - part(c0, d0) / np.maximum(tot0, 1e-300)
    made = S.T @ cdir
    dot = (wv * d * made).reshape(F, V).sum(1)
    mm = np.maximum((wv * made * made).reshape(F, V).sum(1), 1e-300)
    fitted = c[rank]  # back to lows, then highs
    return fitted[:n_lo], fitted[n_lo:], ids, r2, r2_0, dot * dot / (mm * np.maximum(tot, 1e-300)), dot / mm


@torch.no_grad()
def build(a):
    torch.set_num_threads(a.threads)
    g, pc = board(a)
    fwd, inv, deg = pc.fwd, pc.inv, torch.as_tensor(g["deg"]).long()
    V, K, C = inv.shape[1], pc.W.shape[0], pc.C
    rows = pc.row_idx
    R = len(rows)
    if not torch.equal(rows, torch.arange(R)):
        raise SystemExit("the rows of the board are expected to be the first rows of the state")
    L = R // 2
    w = g["area"] / g["area"].sum()
    large = (deg <= 12).double()
    small = (deg >= 13).double()
    heat = torch.exp(-(deg * (deg + 1)).double() / (SMOOTH * (SMOOTH + 1)))
    lat = np.arcsin(np.clip(g["xyz"][:, 2] / np.linalg.norm(g["xyz"], axis=1), -1, 1))
    north = torch.as_tensor(np.where(lat >= 0, 1.0, -1.0))
    stand = standing(a, R)
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    Wt = pc.W.t()
    area_t = torch.as_tensor(w)
    for c in a.collections:
        t0 = time.time()
        y, X, inv_c, days, ok = collection(c)
        doy, basis = season(days)
        cols = {k: [] for k in COLUMNS}
        stats = []
        for i0 in range(0, len(ok) if a.limit <= 0 else min(len(ok), a.limit * a.days), a.days):
            ii = ok[i0:i0 + a.days]
            B = len(ii)
            fc = torch.as_tensor((np.asarray(X[ii + 1, 0], dtype=np.float64) - y[ii].astype(np.float64)) @ inv_c)
            dl = torch.as_tensor(y[ii, :R].astype(np.float64) @ inv_c - np.einsum("ts,srv->trv", basis[ii], stand))
            cx = fc @ fwd                      # the forecast in the modes of the board [B, P, M]
            x = cx @ inv                       # … and as the board sees it on the vertices
            dl = (dl @ fwd) @ inv              # the residual, in the same modes
            num, parts = pc.measure(cx)
            u = pc.log_ratio(num, doy[ii])     # [B, G, P, K]
            xl = (cx * large) @ inv
            es = ((((cx * small) @ inv) ** 2 @ fwd) * heat) @ inv
            es = 0.5 * torch.log(es.clamp_min(1e-300)) - torch.log(pc.scale)
            xn = x / pc.scale                  # every row in units of its own local standard deviation
            both = []
            for t, q, b, p, depth, s, _ in parts:
                sgn = 1.0 if s == 0 else -1.0
                fin = ~t.alive
                flat = (sgn * dl).reshape(-1)
                sv = t.saddles()
                fV = t.field * V
                d_dir = torch.where(fin, flat[fV + sv.clamp_min(0)] - flat[fV + t.vertex], torch.zeros_like(t.pers))
                both.append((t, d_dir))
                scale = pc.scale[p, t.vertex]
                par = t.parent
                a_, v_, dep = t.ownership()
                comp = torch.zeros(len(t), dtype=torch.float64).index_add_(0, a_, area_t[v_ % V])
                basin = torch.bincount(t.node, minlength=len(t))
                ua = torch.einsum("nc,nck,nk->n", q, u[b, s * C:(s + 1) * C, p], Wt[t.vertex])
                layer = p % L
                same = lambda dl_: torch.where((layer + dl_ >= 0) & (layer + dl_ < L),  # noqa: E731
                                               -sgn * xn[b, (p + dl_).clamp(0, R - 1), t.vertex], torch.zeros_like(scale))
                is_zeta = p < L
                other = torch.where(is_zeta, xn[b, (p + L).clamp_max(R - 1), t.vertex],
                                    xn[b, (p - L).clamp_min(0), t.vertex] * north[t.vertex])
                new = {"day": ii[b.numpy()], "row": p.numpy(), "sign": np.full(len(t), s), "vertex": t.vertex.numpy(),
                       "alive": t.alive.numpy(), "depth": depth.numpy(), "height": (-t.birth / scale).numpy(),
                       "parent_depth": torch.where(t.alive[par], torch.full_like(depth, float("inf")), depth[par]).numpy(),
                       "parent_step": ((t.death[par] - t.death) / scale).numpy(), "basin": basin.numpy(),
                       "area": comp.numpy(), "log_ratio": ua.numpy(), "large": (-sgn * xl[b, p, t.vertex] / scale).numpy(),
                       "small": es[b, p, t.vertex].numpy(), "above": same(-1).numpy(), "below": same(1).numpy(),
                       "other": other.numpy(), "direct": (d_dir / scale).numpy(), "fitted": np.zeros(len(t))}
                for k in COLUMNS:
                    cols[k].append(new[k])
            f_lo, f_hi, ids, r2, r2_0, cos2, gain = fit_fields(both[0], both[1], dl.reshape(B * R, V).numpy(), V, w,
                                                               a.ridge, R * max(1, B // 2))
            for (t, _), fit, idx, block in zip(both, (f_lo, f_hi), ids, (-2, -1)):
                p = parts[block][3]
                cols["fitted"][block][idx] = fit / pc.scale[p, t.vertex].numpy()[idx]
            stats.append(np.stack([np.repeat(ii, R), np.tile(np.arange(R), B), r2, r2_0, cos2, gain], 1))
            if a.verbose:
                print(f"{c} {i0 + B}/{len(ok)} days {time.time() - t0:.0f} s  share fitted {r2.mean():.3f} "
                      f"another day {r2_0.mean():.3f}", flush=True)
        out = {k: np.concatenate(v) for k, v in cols.items()}
        small_int = {"day": np.int16, "row": np.int8, "sign": np.int8, "vertex": np.int16, "alive": np.bool_,
                     "basin": np.int16}
        out = {k: v.astype(small_int.get(k, np.float32)) for k, v in out.items()}
        name = os.path.basename(c.rstrip("/"))
        np.savez(os.path.join(ROOT, a.out, f"pairs_{name}.npz"), fields=np.concatenate(stats).astype(np.float32),
                 dates=np.array([str(d) for d in days]), doy=doy.astype(np.float32), **out)
        print(f"{name}: {len(out['day'])} pairs of {len(ok)} days in {time.time() - t0:.0f} s", flush=True)


def gradient_operator(xyz, edges):
    """[3V, V] sparse: the tangent gradient of a field on the vertices (per unit of the sphere's radius), by least
    squares over every vertex's neighbours in its tangent plane; rows k·V + v hold its Cartesian component k."""
    x = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    V = len(x)
    nb = [[] for _ in range(V)]
    for i, j in np.asarray(edges):
        nb[i].append(j)
        nb[j].append(i)
    r, c, d = [], [], []
    for i in range(V):
        j = np.array(nb[i])
        t = x[j] - x[i]
        t = t - np.outer(t @ x[i], x[i])              # the neighbours in the tangent plane of i
        w = np.linalg.pinv(t.T @ t) @ t.T              # [3, n]: g = w (f_j − f_i)
        for k in range(3):
            r += [k * V + i] * (len(j) + 1)
            c += list(j) + [i]
            d += list(w[k]) + [-w[k].sum()]
    return sp.csr_matrix((d, (r, c)), shape=(3 * V, V)), x


@torch.no_grad()
def moves(a):
    """Do the knobs carry more of a day's residual when a pair can also be moved? Every pair of depth ≥ ``--move-from``
    gets three more knobs: a small rigid rotation ω of its component (a shift of the structure and a turn about
    itself), δf = −ω · (x × ∇f) under the weight min(1, depth of the vertex below the pair's saddle / persistence).
    All basis functions are scaled to unit norm; shares of the residual's variance, next to those of another day."""
    torch.set_num_threads(a.threads)
    g, pc = board(a)
    fwd, inv = pc.fwd, pc.inv
    V, R = inv.shape[1], len(pc.row_idx)
    L = R // 2
    w = g["area"] / g["area"].sum()
    Gop, xs = gradient_operator(g["xyz"], g["edges"])
    stand = standing(a, R)
    res = {}
    for c in a.collections:
        y, X, inv_c, days, ok = collection(c)
        _, basis = season(days)
        acc = []
        for i0 in range(0, len(ok), a.days * a.every):
            ii = ok[i0:i0 + a.days]
            B = len(ii)
            F = B * R
            fc = torch.as_tensor((np.asarray(X[ii + 1, 0], dtype=np.float64) - y[ii].astype(np.float64)) @ inv_c)
            dl = torch.as_tensor(y[ii, :R].astype(np.float64) @ inv_c - np.einsum("ts,srv->trv", basis[ii], stand))
            cx = fc @ fwd
            dl = ((dl @ fwd) @ inv).reshape(F, V).numpy()
            _, parts = pc.measure(cx)
            f = (cx @ inv)[:, :R].reshape(F, V).numpy()
            grad = (Gop @ f.T).T.reshape(F, 3, V)                       # [F, 3, V]
            rot = np.cross(xs[None], grad.transpose(0, 2, 1))           # x × ∇f  [F, V, 3]
            rr, cc, vv, fld, kind = [], [], [], [], []
            n = 0
            for t, q, b, p, depth, s, _ in parts:
                a_, v_, dep = (z.numpy() for z in t.ownership())
                fin = (~t.alive).numpy()
                key = np.full(len(t), -1, dtype=np.int64)
                key[fin] = n + np.arange(int(fin.sum()))
                rr.append(key[a_])
                cc.append(v_)
                vv.append((-1.0 if s == 0 else 1.0) * dep / t.pers.numpy()[a_])
                fld.append(t.field.numpy()[fin])
                kind.append(np.zeros(int(fin.sum()), dtype=np.int64))
                n += int(fin.sum())
                big = (depth.numpy() >= a.move_from) & fin
                gv = (1.0 if s == 0 else -1.0) * f.reshape(-1)[v_]
                wgt = np.clip((t.death.numpy()[a_] - gv) / t.pers.numpy()[a_], 0.0, 1.0)
                use = big[a_]
                key3 = np.full(len(t), -1, dtype=np.int64)
                key3[big] = np.arange(int(big.sum()))
                for k in range(3):
                    rr.append(n + 3 * key3[a_[use]] + k)
                    cc.append(v_[use])
                    vv.append(wgt[use] * rot.reshape(-1, 3)[v_[use], k])
                fld.append(np.repeat(t.field.numpy()[big], 3))
                kind.append(np.ones(3 * int(big.sum()), dtype=np.int64))
                n += 3 * int(big.sum())
            fld, kind = np.concatenate(fld), np.concatenate(kind)
            S = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, F * V))
            wv = np.tile(w, F)
            norm = np.sqrt(np.asarray(S.multiply(S).multiply(wv[None, :]).sum(1)).ravel())
            S = sp.diags(1.0 / np.maximum(norm, 1e-300)) @ S
            d = dl.reshape(-1)
            d0 = np.roll(dl, -R * max(1, B // 2), axis=0).reshape(-1)
            tot, tot0 = (wv * d * d).reshape(F, V).sum(1), (wv * d0 * d0).reshape(F, V).sum(1)
            out = [np.repeat(ii, R), np.tile(np.arange(R), B)]
            for sel in (kind == 0, kind >= 0, kind == 1):
                idx = np.nonzero(sel)[0]
                order = idx[np.argsort(fld[idx], kind="stable")]
                Ss = S[order]
                SW = Ss.multiply(wv[None, :]).tocsr()
                G = (SW @ Ss.T).tocsr()
                rhs, rhs0 = SW @ d, SW @ d0
                start = np.searchsorted(fld[order], np.arange(F + 1))
                c1, c0 = np.zeros(len(order)), np.zeros(len(order))
                for fi in range(F):
                    sl = slice(start[fi], start[fi + 1])
                    if sl.stop > sl.start:
                        Gf = G[sl, sl].toarray()
                        Gf[np.diag_indices_from(Gf)] += a.ridge
                        sol = np.linalg.solve(Gf, np.stack([rhs[sl], rhs0[sl]], 1))
                        c1[sl], c0[sl] = sol[:, 0], sol[:, 1]
                out.append(1 - (wv * (d - Ss.T @ c1) ** 2).reshape(F, V).sum(1) / np.maximum(tot, 1e-300))
                out.append(1 - (wv * (d0 - Ss.T @ c0) ** 2).reshape(F, V).sum(1) / np.maximum(tot0, 1e-300))
                out.append(np.diff(start).astype(np.float64))
            acc.append(np.stack(out, 1))
            if a.verbose:
                m = acc[-1].mean(0)
                print(f"{c} {i0 + B}/{len(ok)}: depth {m[2]:.3f} ({m[3]:.3f}, {m[4]:.0f} knobs)  depth + move "
                      f"{m[5]:.3f} ({m[6]:.3f}, {m[7]:.0f})  move {m[8]:.3f} ({m[9]:.3f}, {m[10]:.0f})", flush=True)
        A = np.concatenate(acc)
        name = os.path.basename(c.rstrip("/"))
        res[name] = {}
        for fn, sl in (("zeta", slice(0, L)), ("temp", slice(L, 2 * L))):
            m = (A[:, 1] >= sl.start) & (A[:, 1] < sl.stop)
            lay = lambda col: [round(float(A[A[:, 1] == p, col].mean()), 3) for p in range(sl.start, sl.stop)]  # noqa: E731
            res[name][fn] = {k: {"share": float(A[m, c0].mean()), "another_day": float(A[m, c0 + 1].mean()),
                                 "knobs": float(A[m, c0 + 2].mean()), "share_by_layer": lay(c0),
                                 "another_day_by_layer": lay(c0 + 1)}
                             for k, c0 in (("depth", 2), ("depth_and_move", 5), ("move", 8))}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(os.path.join(ROOT, a.out, "pair_moves.json"), "w"), indent=1)


def table(a):
    g, pc = board(a)
    nodes = pc.nodes.numpy()  # [P, C] log depth
    L = len(g["sigma"])
    res = {}
    for c in a.collections:
        name = os.path.basename(c.rstrip("/"))
        path = os.path.join(ROOT, a.out, f"pairs_{name}.npz")
        if not os.path.exists(path):
            continue
        D = np.load(path)
        F = D["fields"]
        r = {"pairs": int(len(D["day"])), "fields": {}}
        for fn, sl in (("zeta", slice(0, L)), ("temp", slice(L, 2 * L))):
            m = (F[:, 1] >= sl.start) & (F[:, 1] < sl.stop)
            r["fields"][fn] = {"share_fitted": float(F[m, 2].mean()), "share_another_day": float(F[m, 3].mean()),
                               "cos2_direct": float(F[m, 4].mean()), "gain_direct": float(np.median(F[m, 5])),
                               "share_fitted_by_layer": [round(float(F[F[:, 1] == p, 2].mean()), 3) for p in range(sl.start, sl.stop)],
                               "share_another_day_by_layer": [round(float(F[F[:, 1] == p, 3].mean()), 3) for p in range(sl.start, sl.stop)]}
            rows, live = D["row"], ~D["alive"]
            cls = np.argmin(np.stack([np.abs(np.log(np.maximum(D["depth"], 1e-30)) - nodes[rows, k]) for k in range(nodes.shape[1])]), 0)
            per = {}
            for s, sn in enumerate(("low", "high")):
                for k in range(nodes.shape[1]):
                    m = live & (rows >= sl.start) & (rows < sl.stop) & (D["sign"] == s) & (cls == k)
                    dd, ff, pi_ = D["direct"][m].astype(np.float64), D["fitted"][m].astype(np.float64), D["depth"][m].astype(np.float64)
                    per[f"{sn}{k}"] = {"n": int(m.sum()), "depth_median": float(np.median(pi_)),
                                       "direct_mean": float(dd.mean()), "direct_sd": float(dd.std()),
                                       "fitted_mean": float(ff.mean()), "fitted_sd": float(ff.std()),
                                       "corr": float(np.corrcoef(dd, ff)[0, 1]),
                                       "gone_direct": float((dd <= -pi_).mean()), "gone_fitted": float((ff <= -pi_).mean()),
                                       "doubled_direct": float((dd >= pi_).mean())}
            r["fields"][fn]["classes"] = per
        res[name] = r
        print(name, json.dumps(r, indent=1), flush=True)
    json.dump(res, open(os.path.join(ROOT, a.out, "pair_target.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "table", "moves"])
    ap.add_argument("--out", default="runs/topo/pairs")
    ap.add_argument("--collections", nargs="+", default=COLLECTIONS)
    ap.add_argument("--geo", default="runs/topo/turnover/geo.npz")
    ap.add_argument("--tables", default="runs/topo/memory_all/ph_level.pt")
    ap.add_argument("--days", type=int, default=8, help="days per batch")
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="batches per collection (0: all); for a first look")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--every", type=int, default=6, help="moves: every this many batches")
    ap.add_argument("--move-from", type=float, default=0.4, help="moves: pairs of at least this depth can be moved")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    {"build": build, "table": table, "moves": moves}[a.cmd](a)


if __name__ == "__main__":
    main()
