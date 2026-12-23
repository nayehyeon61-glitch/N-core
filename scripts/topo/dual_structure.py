#!/usr/bin/env python
"""The two layers of the board, checked on ERA5 (design.md §65.26).

Layer 1 is a probability. The state is split by scale, X = P†X_L + (I − P†P)Z: the large scales X_L (the degrees
below ``--cut``) are kept as they are, and what the core smears (the degrees from ``--cut`` on) is a random field Z
that changes nothing of X_L, P(I − P†P)Z = 0. Layer 2 is the topology on that probability: the pairs of X_L + Z.

`surrogate` asks whether the pairs of the atmosphere are the pairs of its large scales plus a noise of the right
SHAPE. The small scales of ERA5's anomaly are replaced by

  large      nothing (what a board on a smeared state sees)
  spectrum   a stationary isotropic Gaussian field with the spectrum of ERA5's small scales
  place      … with the amplitude of every place and season (mean and annual cycle of the local variance)
  envelope   … with the amplitude ERA5's own small scales have around every vertex on that day
  other      ERA5's small scales of the same season of another year (all of their structure, none of today's)
  warp       the large scales moved by a random small displacement ξ, −ξ·∇X_L kept to the small scales: a noise
             that sits on the gradients of today's large scales and (to first order) makes no new pair
  mixNN      NN % of the variance as warp, the rest as "place"

and the pairs of every row are counted by depth (persistence over the local standard deviation of the row).
What "place" already gives is the part of the topology that the shape of a Gaussian noise fixes; what only
"envelope" gives is the part a state-dependent amplitude adds; what only "other" gives is structure a Gaussian
noise does not have; and what none gives is tied to today's large scales in another way.

  python scripts/topo/dual_structure.py surrogate --out runs/topo/dual
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import pair_target as pt  # noqa: E402

VARIANTS = ["truth", "large", "spectrum", "place", "envelope", "other"]
EDGES = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, float("inf")]
SMOOTH = 8  # the envelope: the square of the small scales under a heat kernel of this degree


def era5(a, pc):
    """ERA5's anomaly of every day of every collection in the modes of the board, float32 [T, R, M], with the
    0-based day of the year of every day."""
    R = len(pc.row_idx)
    out = []
    for c in a.collections:
        _, X, inv_c, days, _ = pt.collection(c)
        to_board = torch.as_tensor(inv_c) @ pc.fwd  # the collection's modes → the board's
        cx = torch.as_tensor(np.asarray(X[:, 0, :R], dtype=np.float64)) @ to_board
        doy, basis = pt.season(days)
        out.append((cx.float(), doy, torch.as_tensor(basis)))
    return out


def shape_of_small(data, pc, small, deg):
    """(variance of a small-scale coefficient by row and mode, isotropic [R, M]; mean and annual cycle of the local
    variance of the small scales [3, R, V]; the local variance of the stationary surrogate [R, V])."""
    R, M = data[0][0].shape[1:]
    n_max = int(deg.max()) + 1
    sq, S, rhs = torch.zeros(R, M, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64), 0
    T = 0
    for cx, _, basis in data:
        z = cx.double() * small
        sq += z.square().sum(0)
        T += len(z)
        for i in range(0, len(z), 64):
            f2 = (z[i:i + 64] @ pc.inv).square()  # [t, R, V]
            rhs = rhs + torch.einsum("ts,trv->srv", basis[i:i + 64], f2)
        S += basis.T @ basis
    by_deg = torch.zeros(R, n_max, dtype=torch.float64).index_add_(1, deg, sq / T)
    by_deg = by_deg / torch.bincount(deg, minlength=n_max).clamp_min(1)
    var_m = by_deg[:, deg] * small
    place = torch.linalg.solve(S, rhs.reshape(3, -1)).reshape(rhs.shape)
    return var_m, place, var_m @ pc.inv.square()


def count(pc, f, hist, daily, k, j0):
    """Add the pairs of the fields ``f`` [B, R, V] to variant ``k``: by sign, row and depth (number and depth sum),
    and the number of pairs deeper than one standard deviation of every day and row."""
    B, R, V = f.shape
    edges = torch.tensor(EDGES[1:-1], dtype=torch.float64)
    for s, sign in enumerate((1.0, -1.0)):
        t = pc.forest.lows(sign * f.reshape(B * R, V))
        fin = ~t.alive
        p = pc.row_idx[t.field % R][fin]
        depth = (t.pers / pc.scale[pc.row_idx[t.field % R], t.vertex])[fin]
        cell = (s * R + p) * (len(EDGES) - 1) + torch.bucketize(depth, edges, right=True)
        n = 2 * R * (len(EDGES) - 1)
        hist[k, 0] += torch.bincount(cell, minlength=n).view(2, R, -1)
        hist[k, 1] += torch.bincount(cell, weights=depth, minlength=n).view(2, R, -1)
        day = torch.div(t.field, R, rounding_mode="floor")[fin] + j0
        deep = depth >= 1.0
        daily[k, s].view(-1).index_add_(0, (day * R + p)[deep], torch.ones(int(deep.sum()), dtype=torch.float64))


def report(a, VARIANTS, hist, daily, kept, n_days, R):
    """Print and save the pairs per field by depth of every variant, by group of rows."""
    draws = torch.tensor([a.draws if is_random(v) else 1 for v in VARIANTS], dtype=torch.float64)
    hist = hist / (draws.view(-1, 1, 1, 1, 1) * n_days)
    daily = daily / draws.view(-1, 1, 1, 1)
    kept = kept / (draws.view(-1, 1) * n_days)
    L = R // 2
    groups = {"zeta top": range(0, 3), "zeta troposphere": range(3, 10), "zeta near ground": range(10, L),
              "T top": range(L, L + 3), "T troposphere": range(L + 3, L + 10), "T near ground": range(L + 10, R)}
    out = {"what": a.cmd, "cut": a.cut, "top": a.top, "edges": EDGES[:-1], "days": n_days, "draws": a.draws, "variants": VARIANTS,
           "groups": {}}
    for name, rows in groups.items():
        rows = list(rows)
        h = hist[:, :, :, rows].mean(3)  # [variant, number | depth, sign, bin] per field
        both = h[:, 0].sum(1)
        d = daily[:, :, :, rows].sum(1)  # [variant, day, row]: lows + highs deeper than 1
        track = [float(np.mean([np.corrcoef(d[k, :, r].numpy(), d[0, :, r].numpy())[0, 1] for r in range(len(rows))]))
                 for k in range(len(VARIANTS))]
        out["groups"][name] = {
            "pairs_per_field": {v: both[k].tolist() for k, v in enumerate(VARIANTS)},
            "lows_over_highs": {v: (h[k, 0, 0] / h[k, 0, 1].clamp_min(1e-9)).tolist() for k, v in enumerate(VARIANTS)},
            "depth_sum": {v: float(h[k, 1].sum()) for k, v in enumerate(VARIANTS)},
            "deeper_than_1": {v: float(both[k, 4:].sum()) for k, v in enumerate(VARIANTS)},
            "day_to_day": {v: track[k] for k, v in enumerate(VARIANTS)},
            "small_variance_kept": {v: float(kept[k, rows].mean()) for k, v in enumerate(VARIANTS)}}
        print(f"\n{name}: pairs per field by depth (from {EDGES[:-1]}), then deeper than 1 | lows/highs deeper than 1 "
              "| day-to-day correlation with ERA5 | small variance kept")
        for k, v in enumerate(VARIANTS):
            lh = float(h[k, 0, 0, 4:].sum() / h[k, 0, 1, 4:].sum().clamp_min(1e-9))
            print(f"  {v:9s} " + " ".join(f"{float(c):6.1f}" for c in both[k]) + f" | {float(both[k, 4:].sum()):6.2f} "
                  f"({float(both[k, 4:].sum() / both[0, 4:].sum()):.2f}) | {lh:.2f} | {track[k]:.2f} | "
                  f"{float(kept[k, rows].mean()):.2f}")
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    with open(os.path.join(ROOT, a.out, a.name + ".json"), "w") as f:
        json.dump(out, f, indent=1)


def is_random(name: str) -> bool:
    return name in ("spectrum", "place", "envelope", "warp", "tied") or name.startswith("mix")


def surrogate(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    VARIANTS = a.variants
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    small = ((deg >= a.cut) & (deg <= a.top)).double()
    G, xhat = pt.gradient_operator(g["xyz"], g["edges"])
    xhat = torch.as_tensor(xhat)
    # the potentials of the displacement: every mode of degrees 4 … 30 moves the field by the same amount
    pot = torch.where(deg >= 4, 1.0 / (deg * (deg + 1)).clamp_min(1).double().sqrt(), torch.zeros(len(deg), dtype=torch.float64))

    def grad(f):  # [N, V] → [N, V, 3]
        return torch.as_tensor(G @ f.numpy().T).view(3, f.shape[1], -1).permute(2, 1, 0)

    def warp(xl, like):
        """−ξ·∇X_L in the small scales, with the variance of ``like`` in every row (ξ = ∇a + k×∇b, random)."""
        B, R, V = xl.shape
        ab = (torch.randn(2, B * R, len(deg), dtype=torch.float64) * pot) @ pc.inv
        xi = grad(ab[0]) + torch.cross(xhat.expand(B * R, V, 3), grad(ab[1]), dim=-1)
        w = -(xi * grad(xl.reshape(B * R, V))).sum(-1).view(B, R, V)
        w = ((w @ pc.fwd) * small) @ pc.inv
        return w * (like.square().mean((0, 2), keepdim=True) / w.square().mean((0, 2), keepdim=True)).sqrt()
    heat = torch.exp(-(deg * (deg + 1)).double() / (SMOOTH * (SMOOTH + 1)))
    R = len(pc.row_idx)
    data = era5(a, pc)
    var_m, place, var_s0 = shape_of_small(data, pc, small, deg)
    env_s0 = ((var_s0 @ pc.fwd) * heat) @ pc.inv
    print(f"ERA5: {sum(len(d[0]) for d in data)} days; small scales hold "
          f"{float((var_m.sum(1) / torch.stack([d[0].double().square().mean(0).sum(1) for d in data]).mean(0)).mean()):.2f}"
          " of the variance of the coefficients", flush=True)

    days = [np.arange(0, len(d[0]), a.every) for d in data]
    n_days = sum(len(d) for d in days)
    hist = torch.zeros(len(VARIANTS), 2, 2, R, len(EDGES) - 1, dtype=torch.float64)  # variant, number | depth, sign
    daily = torch.zeros(len(VARIANTS), 2, n_days, R, dtype=torch.float64)
    kept = torch.zeros(len(VARIANTS), R, dtype=torch.float64)  # variance of the small scales put in, over ERA5's
    t0, j0 = time.time(), 0
    for ci, (cx, doy, basis) in enumerate(data):
        other, doy_o, _ = data[(ci + 1) % len(data)]
        for i0 in range(0, len(days[ci]), a.days):
            ii = days[ci][i0:i0 + a.days]
            x = cx[ii].double()
            xl, xs = (x * (1 - small)) @ pc.inv, (x * small) @ pc.inv
            env = (((xs.square() @ pc.fwd) * heat) @ pc.inv).clamp_min(0)
            var_here = torch.maximum(torch.einsum("ts,srv->trv", basis[ii], place), 0.1 * place[0])
            near = [int(np.argmin(np.abs((doy_o - doy[i] - np.random.randint(-10, 11) + 182.6) % 365.25 - 182.6)))
                    for i in ii]
            for k, name in enumerate(VARIANTS):
                for _ in range(a.draws if is_random(name) else 1):
                    if name == "truth":
                        s = xs
                    elif name == "large":
                        s = torch.zeros_like(xs)
                    elif name == "other":
                        s = (other[near].double() * small) @ pc.inv
                    elif name == "warp":
                        s = warp(xl, xs)
                    else:
                        s = (torch.randn(len(ii), R, len(deg), dtype=torch.float64) * var_m.sqrt()) @ pc.inv
                        if name == "envelope":
                            s = s * (env / env_s0).sqrt()
                        elif name != "spectrum":
                            s = s * (var_here / var_s0).sqrt()
                        if name != "spectrum":  # back into the small scales alone: P(I − P†P)Z = 0
                            s = ((s @ pc.fwd) * small) @ pc.inv
                        if name.startswith("mix"):
                            th = float(name[3:]) / 100.0
                            s = th ** 0.5 * warp(xl, xs) + (1 - th) ** 0.5 * s
                    kept[k] += s.square().mean((0, 2)) / xs.square().mean((0, 2)) * len(ii)
                    count(pc, xl + s, hist, daily, k, j0)
            j0 += len(ii)
            if a.verbose:
                print(f"collection {ci}: {i0 + len(ii)}/{len(days[ci])} days, {time.time() - t0:.0f} s", flush=True)

    report(a, VARIANTS, hist, daily, kept, n_days, R)


def increment(a):
    """The same question for the NOISE: the one-day residual δ of the law world is what the random force stands for,
    and the truth is the forecast f plus δ. δ (without its standing part) is replaced by

      none       nothing (the pairs of the forecast)
      spectrum   a stationary isotropic Gaussian field with δ's spectrum (what a random force with a covariance
                 per degree is)
      place      … with δ's amplitude of every place and season
      other      the residual of the same season of another year: a real residual that knows nothing of today
      analog     in every part of the cover of the sphere, the residual of the day of another year (same season)
                 whose forecast resembles today's most in the large scales there: a real residual chosen by the
                 state (the parts are blended with the weights of the cover)
      analog3    the same, a random one of the three most alike
      tied       −β f + a Gaussian noise ("place") of the variance that is left: β is the regression of δ on the
                 forecast itself, one number per row and degree (what a day takes back of the forecast's own
                 structure of that scale)
      tied_other −β f + the same innovation of another year's residual, δ_j + β f_j

    and the pairs of f + δ are counted by depth. ``--cut 0`` replaces all scales, ``--cut 13`` only the small ones."""
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    VARIANTS = a.variants
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    part = ((deg >= a.cut) & (deg <= a.top)).double()  # the scales that are replaced
    R = len(pc.row_idx)
    stand = pt.standing(a, R)
    data = []  # per collection: the forecast and the residual in the modes of the board, the day of the year
    for c in a.collections:
        f, d, doy = [], [], []
        for ii, cx, dl, dy in pt.batches(a, c, pc, stand):
            f.append(cx[:, :R].float())
            d.append((dl @ pc.fwd).float())
            doy.append(dy)
        doy = np.concatenate(doy)
        ang = 2 * np.pi * doy / 365.25
        data.append((torch.cat(f), torch.cat(d), doy, torch.as_tensor(np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1))))
    var_m, place, var_s0 = shape_of_small([(d, doy, b) for _, d, doy, b in data], pc, part, deg)
    # the regression of the residual on the forecast, per row and degree
    n_max = int(deg.max()) + 1
    cov, var_f, var_d = (torch.zeros(R, n_max, dtype=torch.float64) for _ in range(3))
    for f, d, _, _ in data:
        cov.index_add_(1, deg, (f.double() * d.double()).sum(0))
        var_f.index_add_(1, deg, f.double().square().sum(0))
        var_d.index_add_(1, deg, d.double().square().sum(0))
    beta = (-cov / var_f.clamp_min(1e-300))[:, deg] * part  # [R, M]: δ ≈ −β f
    corr = cov / (var_f * var_d).sqrt().clamp_min(1e-300)
    bands = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
    print("correlation of the residual with the forecast, by band: " + "; ".join(
        f"{nm} zeta {float(corr[:R // 2, lo:hi + 1].mean()):+.2f} T {float(corr[R // 2:, lo:hi + 1].mean()):+.2f}"
        for nm, (lo, hi) in bands.items()), flush=True)
    left = (1 - corr.square()).clamp_min(0).sqrt()[:, deg]  # the innovation's share of the amplitude
    choose = None
    if any(v.startswith("analog") for v in VARIANTS):  # per part of the cover: the days of the other years by likeness
        L = R // 2
        rows = [3, 7, 11, L + 3, L + 7, L + 11]
        wk = (pc.W * torch.as_tensor(g["area"])).sqrt()  # [K, V]
        big = (deg <= 12).float()
        F = [((f[:, rows] * big) @ pc.inv.float()) / pc.scale[rows].float() for f, _, _, _ in data]
        choose, like = [], []
        for ci in range(len(data)):
            oth = [c for c in range(len(data)) if c != ci]
            Fo = torch.cat([F[c] for c in oth])
            who = np.concatenate([np.full(len(F[c]), c) for c in oth])
            idx = np.concatenate([np.arange(len(F[c])) for c in oth])
            season = np.abs((np.concatenate([data[c][2] for c in oth])[None] - data[ci][2][:, None] + 182.6) % 365.25 - 182.6)
            far = torch.as_tensor(season > 30)
            best, corr = [], []
            for k in range(wk.shape[0]):
                a_, b_ = (F[ci] * wk[k]).flatten(1), (Fo * wk[k]).flatten(1)
                c_ = (a_ @ b_.t()) / (a_.norm(dim=1, keepdim=True) * b_.norm(dim=1)[None]).clamp_min(1e-30)
                d2 = a_.square().sum(1, keepdim=True) + b_.square().sum(1)[None] - 2 * (a_ @ b_.t())
                top = torch.topk(d2.masked_fill(far, float("inf")), 3, dim=1, largest=False).indices  # [T, 3]
                best.append(top)
                corr.append(torch.gather(c_, 1, top[:, :1]).mean())
            choose.append((torch.stack(best, 1).numpy(), who, idx))  # [T, K, 3] into the other years' days
            like.append(float(torch.stack(corr).mean()))
        print(f"analogs: pattern correlation of the best one with today's forecast in a part of the cover {np.mean(like):.2f}",
              flush=True)
        blend = pc.W / pc.W.square().sum(0, keepdim=True).sqrt()  # [K, V]: independent parts keep the variance

    days = [np.arange(0, len(d[0]), a.every) for d in data]
    n_days = sum(len(d) for d in days)
    hist = torch.zeros(len(VARIANTS), 2, 2, R, len(EDGES) - 1, dtype=torch.float64)
    daily = torch.zeros(len(VARIANTS), 2, n_days, R, dtype=torch.float64)
    kept = torch.zeros(len(VARIANTS), R, dtype=torch.float64)
    t0, j0 = time.time(), 0
    for ci, (f, d, doy, basis) in enumerate(data):
        _, d_o, doy_o, _ = data[(ci + 1) % len(data)]
        for i0 in range(0, len(days[ci]), a.days):
            ii = days[ci][i0:i0 + a.days]
            x = f[ii].double() @ pc.inv
            dd = d[ii].double()
            keep, xs = x + (dd * (1 - part)) @ pc.inv, (dd * part) @ pc.inv
            var_here = torch.maximum(torch.einsum("ts,srv->trv", basis[ii], place), 0.1 * place[0])
            near = [int(np.argmin(np.abs((doy_o - doy[i] - np.random.randint(-10, 11) + 182.6) % 365.25 - 182.6)))
                    for i in ii]
            f_o = data[(ci + 1) % len(data)][0]
            for k, name in enumerate(VARIANTS):
                for _ in range(a.draws if is_random(name) else 1):
                    if name == "truth":
                        s = xs
                    elif name == "none":
                        s = torch.zeros_like(xs)
                    elif name == "other":
                        s = (d_o[near].double() * part) @ pc.inv
                    elif name == "tied_other":
                        s = (-beta * f[ii].double() + (d_o[near].double() * part + beta * f_o[near].double())) @ pc.inv
                    elif name == "tied":
                        s = (torch.randn(len(ii), R, len(deg), dtype=torch.float64) * var_m.sqrt() * left) @ pc.inv
                        s = (((s * (var_here / var_s0).sqrt()) @ pc.fwd) * part) @ pc.inv + (-beta * f[ii].double()) @ pc.inv
                    elif name.startswith("analog"):
                        top, who, idx = choose[ci]
                        s = torch.zeros_like(xs)
                        for kk in range(blend.shape[0]):
                            pick = top[ii, kk, np.random.randint(0, 3, len(ii)) if name == "analog3" else 0]
                            dk = torch.stack([data[who[j]][1][idx[j]] for j in pick]).double()
                            s = s + ((dk * part) @ pc.inv) * blend[kk]
                        s = ((s @ pc.fwd) * part) @ pc.inv
                    else:
                        s = (torch.randn(len(ii), R, len(deg), dtype=torch.float64) * var_m.sqrt()) @ pc.inv
                        if name == "place":
                            s = (((s * (var_here / var_s0).sqrt()) @ pc.fwd) * part) @ pc.inv
                    kept[k] += s.square().mean((0, 2)) / xs.square().mean((0, 2)) * len(ii)
                    count(pc, keep + s, hist, daily, k, j0)
            j0 += len(ii)
            if a.verbose:
                print(f"collection {ci}: {i0 + len(ii)}/{len(days[ci])} days, {time.time() - t0:.0f} s", flush=True)
    report(a, VARIANTS, hist, daily, kept, n_days, R)


def displace(a):
    """How much of the one-day residual δ is a smooth DISPLACEMENT of the forecast's own structures: δ ≈ −ξ·∇f with
    ξ = ∇a + k×∇b and the potentials a, b in the degrees 1 … ``--n-xi``, by area-weighted least squares, with

      field    a displacement of its own for every row
      layer    one displacement for ζ and T of a layer
      column   one displacement for all rows (each row in units of its standard deviation)

    Beside every share stands the share the same fit finds in the residual of another day (what the number of
    its free parameters gives by itself). f is the anomaly: the gradients of the climate are not in it."""
    torch.set_num_threads(a.threads)
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    R, V = len(pc.row_idx), pc.inv.shape[1]
    L = R // 2
    G, xhat = pt.gradient_operator(g["xyz"], g["edges"])
    xhat = torch.as_tensor(xhat)
    w = torch.as_tensor(g["area"] / g["area"].sum())

    def grad(f):
        return torch.as_tensor(G @ f.numpy().T).view(3, V, -1).permute(2, 1, 0)

    low = (deg >= 1) & (deg <= a.n_xi)
    gY = grad(pc.inv[low])  # [Mx, V, 3]
    gY = torch.cat([gY, torch.cross(xhat.expand_as(gY), gY, dim=-1)])  # the gradients and the rotated gradients
    n_par = gY.shape[0]
    stand = pt.standing(a, R)
    sd_row = None
    kinds = ["field", "layer", "column"]
    acc = torch.zeros(len(kinds), 2, R, 2, dtype=torch.float64)  # kind, today | another day, row, (Σ residual², Σ δ²)
    t0 = time.time()
    for c in a.collections:
        for bi, (ii, cx, dl, _) in enumerate(pt.batches(a, c, pc, stand, a.every)):
            B = len(ii)
            f = (cx @ pc.inv)[:, :R]
            if sd_row is None:
                sd_row = (dl.square() * w).sum(-1).mean(0).sqrt()  # [R]
            A = -torch.einsum("mvk,brvk->brvm", gY, grad(f.reshape(B * R, V)).view(B, R, V, 3))  # [B, R, V, n_par]
            A = A / sd_row.view(1, R, 1, 1)
            for j, y in enumerate((dl / sd_row.view(1, R, 1), torch.roll(dl, B // 2, 0) / sd_row.view(1, R, 1))):
                AtA = torch.einsum("brvm,v,brvn->brmn", A, w, A)
                Aty = torch.einsum("brvm,v,brv->brm", A, w, y)
                eye = torch.eye(n_par, dtype=torch.float64)
                for k, kind in enumerate(kinds):
                    if kind == "field":
                        N, r = AtA, Aty
                    elif kind == "layer":
                        N, r = AtA[:, :L] + AtA[:, L:], Aty[:, :L] + Aty[:, L:]
                        N, r = torch.cat([N, N], 1), torch.cat([r, r], 1)
                    else:
                        N, r = AtA.sum(1, keepdim=True).expand_as(AtA), Aty.sum(1, keepdim=True).expand_as(Aty)
                    ridge = a.ridge * torch.diagonal(N, dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye
                    coef = torch.linalg.solve(N + ridge, r.unsqueeze(-1)).squeeze(-1)
                    res = y - torch.einsum("brvm,brm->brv", A, coef)
                    acc[k, j, :, 0] += (res.square() * w).sum(-1).sum(0)
                    acc[k, j, :, 1] += (y.square() * w).sum(-1).sum(0)
            if a.verbose:
                print(f"{c} batch {bi}: {time.time() - t0:.0f} s", flush=True)
    share = 1 - acc[..., 0] / acc[..., 1]  # [kind, today | another, row]
    groups = {"zeta top": range(0, 3), "zeta troposphere": range(3, 10), "zeta near ground": range(10, L),
              "T top": range(L, L + 3), "T troposphere": range(L + 3, L + 10), "T near ground": range(L + 10, R)}
    out = {"n_xi": a.n_xi, "parameters": n_par, "ridge": a.ridge, "groups": {}}
    print(f"displacement potentials of degrees 1 … {a.n_xi}: {n_par} parameters; share of δ's variance, today (another day)")
    for name, rows in groups.items():
        rows = list(rows)
        out["groups"][name] = {kind: [float(share[k, 0, rows].mean()), float(share[k, 1, rows].mean())]
                               for k, kind in enumerate(kinds)}
        print(f"  {name:17s} " + "   ".join(f"{kind} {share[k, 0, rows].mean():.3f} ({share[k, 1, rows].mean():.3f})"
                                           for k, kind in enumerate(kinds)))
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    with open(os.path.join(ROOT, a.out, f"displace_{a.n_xi}.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def coupling(a):
    """What ties the small scales to today's large scales, in ERA5 and (as the check that must give nothing) with
    the small scales of another year:

      deepening  the change of the depth of every pair of the LARGE scales that the small scales make to first
                 order (at its saddle minus at its extremum, in the sense of the pair), by the depth of the pair
      phase      the small scales at the extremum of the pair in the sense of the extremum, in units of their
                 local standard deviation
      along      the share of the squared gradient of the small scales that lies along the gradient of the large
                 scales of the same row (½ without a tie), by the strength of that gradient (terciles)
      flow       the same along the large-scale rotational wind of the layer (below ½: elongated along the flow)
    """
    torch.set_num_threads(a.threads)
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    small = ((deg >= a.cut) & (deg <= a.top)).double()
    R, V = len(pc.row_idx), pc.inv.shape[1]
    L = R // 2
    data = era5(a, pc)
    _, place, _ = shape_of_small(data, pc, small, deg)
    G, xhat = pt.gradient_operator(g["xyz"], g["edges"])
    xhat = torch.as_tensor(xhat)
    w = torch.as_tensor(g["area"] / g["area"].sum())
    inv_lap = torch.where(deg > 0, -1.0 / (deg * (deg + 1)).clamp_min(1).double(), torch.zeros(len(deg), dtype=torch.float64))

    def grad(f):  # [N, V] → [N, V, 3]
        return torch.as_tensor(G @ f.numpy().T).view(3, V, -1).permute(2, 1, 0)

    edges = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float64)
    nb = len(edges) + 1
    kinds = ["truth", "other"]
    deep = torch.zeros(len(kinds), R, nb, 4, dtype=torch.float64)  # count, Σ deepening, Σ deepening², Σ phase
    along = torch.zeros(len(kinds), R, 3, 3, dtype=torch.float64)  # by tercile: Σ|g|², Σ along the gradient, Σ along the flow
    t0 = time.time()
    for ci, (cx, doy, basis) in enumerate(data):
        other, doy_o, _ = data[(ci + 1) % len(data)]
        days = np.arange(0, len(cx), a.every)
        for i0 in range(0, len(days), a.days):
            ii = days[i0:i0 + a.days]
            B = len(ii)
            x = cx[ii].double()
            xl = (x * (1 - small)) @ pc.inv
            near = [int(np.argmin(np.abs((doy_o - doy[i] + 182.6) % 365.25 - 182.6))) for i in ii]
            sd = torch.maximum(torch.einsum("ts,srv->trv", basis[ii], place), 0.1 * place[0]).sqrt()
            gl = grad(xl.reshape(B * R, V))
            psi = ((x[:, :L] * (1 - small) * inv_lap) @ pc.inv).reshape(B * L, V)
            u = torch.cross(xhat.expand(B * L, V, 3), grad(psi), dim=-1).view(B, L, V, 3)
            u = torch.cat([u, u], 1).reshape(B * R, V, 3)  # the wind of the layer for ζ and for T
            n_l = gl.norm(dim=-1)
            third = torch.quantile(n_l, torch.tensor([1 / 3, 2 / 3], dtype=torch.float64), dim=1).t()  # [N, 2]
            tier = (n_l > third[:, :1]).long() + (n_l > third[:, 1:]).long()
            row = pc.row_idx.repeat(B)
            for k, xs in enumerate(((x * small) @ pc.inv, (other[near].double() * small) @ pc.inv)):
                for s, sign in enumerate((1.0, -1.0)):
                    t = pc.forest.lows(sign * xl.reshape(B * R, V))
                    fin = ~t.alive
                    p = pc.row_idx[t.field % R]
                    d_l = (t.pers / pc.scale[p, t.vertex])[fin]
                    turn = (pt.direct_turn(t, s, xs, V) / pc.scale[p, t.vertex])[fin]
                    b = torch.div(t.field, R, rounding_mode="floor")
                    ph = (-sign * xs[b, t.field % R, t.vertex] / sd[b, t.field % R, t.vertex])[fin]
                    cell = (p[fin] * nb + torch.bucketize(d_l, edges, right=True))
                    for j, val in enumerate((torch.ones_like(turn), turn, turn.square(), ph)):
                        deep[k, :, :, j].view(-1).index_add_(0, cell, val)
                gs = grad(xs.reshape(B * R, V))
                g2 = gs.square().sum(-1) * w
                al = (gs * gl).sum(-1).square() / n_l.square().clamp_min(1e-300) * w
                fl = (gs * u).sum(-1).square() / u.square().sum(-1).clamp_min(1e-300) * w
                cell = (row.unsqueeze(1) * 3 + tier).reshape(-1)
                for j, val in enumerate((g2, al, fl)):
                    along[k, :, :, j].view(-1).index_add_(0, cell, val.reshape(-1))
            if a.verbose:
                print(f"collection {ci}: {i0 + B}/{len(days)} days, {time.time() - t0:.0f} s", flush=True)

    groups = {"zeta top": range(0, 3), "zeta troposphere": range(3, 10), "zeta near ground": range(10, L),
              "T top": range(L, L + 3), "T troposphere": range(L + 3, L + 10), "T near ground": range(L + 10, R)}
    out = {"cut": a.cut, "depth_edges": [0.0] + edges.tolist(), "groups": {}}
    for name, rows in groups.items():
        rows = list(rows)
        d = deep[:, rows].sum(1)  # [kind, bin, 4]
        al = along[:, rows].sum(1)  # [kind, tercile, 3]
        mean = d[..., 1] / d[..., 0].clamp_min(1)
        sdv = (d[..., 2] / d[..., 0].clamp_min(1) - mean.square()).clamp_min(0).sqrt()
        out["groups"][name] = {
            k: {"pairs": d[i, :, 0].tolist(), "deepening": mean[i].tolist(), "deepening_sd": sdv[i].tolist(),
                "phase": (d[i, :, 3] / d[i, :, 0].clamp_min(1)).tolist(),
                "along_gradient": (al[i, :, 1] / al[i, :, 0]).tolist(), "along_flow": (al[i, :, 2] / al[i, :, 0]).tolist()}
            for i, k in enumerate(kinds)}
        print(f"\n{name}: by the depth of the large pair (from {[0.0] + edges.tolist()})")
        for i, k in enumerate(kinds):
            o = out["groups"][name][k]
            print(f"  {k:6s} deepening " + " ".join(f"{v:+.3f}" for v in o["deepening"]) + "  (sd "
                  + " ".join(f"{v:.2f}" for v in o["deepening_sd"]) + ")  phase " + " ".join(f"{v:+.3f}" for v in o["phase"])
                  + "  | along the gradient (weak, middle, strong) " + " ".join(f"{v:.3f}" for v in o["along_gradient"])
                  + "  along the flow " + " ".join(f"{v:.3f}" for v in o["along_flow"]))
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    with open(os.path.join(ROOT, a.out, "coupling.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["surrogate", "increment", "coupling", "displace"])
    ap.add_argument("--n-xi", type=int, default=8, help="displace: the highest degree of the displacement")
    ap.add_argument("--ridge", type=float, default=0.02, help="displace: ridge, as a share of the mean diagonal")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--out", default="runs/topo/dual")
    ap.add_argument("--collections", nargs="+", default=pt.COLLECTIONS)
    ap.add_argument("--geo", default="runs/topo/turnover/geo.npz")
    ap.add_argument("--tables", default="runs/topo/memory_all/ph_level.pt")
    ap.add_argument("--cut", type=int, default=13, help="the first degree of the small scales")
    ap.add_argument("--top", type=int, default=10 ** 6, help="the last degree of the small scales (default: all above --cut)")
    ap.add_argument("--every", type=int, default=3, help="every this many days of a collection")
    ap.add_argument("--days", type=int, default=8, help="days per batch")
    ap.add_argument("--draws", type=int, default=2, help="draws of every random surrogate")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, help="surrogate: truth first, then what replaces the small scales")
    ap.add_argument("--name", default="surrogate", help="surrogate: the name of the result file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    np.random.seed(a.seed)
    {"surrogate": surrogate, "increment": increment, "coupling": coupling, "displace": displace}[a.cmd](a)


if __name__ == "__main__":
    main()
