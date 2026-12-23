"""The memory of the Π field's random force, component by component (design.md §65.22)

The random force of the Π field starts every forecast from yesterday's residual (``Forecaster.pi_warm_start``): what the
deterministic law leaves unexplained of the one-day forecast from the day before, y_d [components, modes]. Its mean then
decays with one day-to-day correlation per degree n, pooled over all components (ζ and T of every layer, ln pₛ).

  collect   y_d of consecutive days, exactly as the warm start reads it (one deterministic one-day forecast per day)
  analyse   the correlation of y_d with y_{d+1}, y_{d+2}, y_{d+3} per component and band of degrees, as it is and without
            its standing part (mean and annual cycle), beside the pooled value of the tables; and out of sample
            (alternating blocks of days) the share of the variance of y_d removed by: the tables' pooled value times
            y_{d−1} (what the warm start does), one value per component and degree, the standing part alone, and the
            standing part with a memory of the rest (per degree, per component, a matrix across the components, the
            matrix on two days)
  source    tables whose seasonal source has the standing part added (shrunk by its sampling noise), and the world
            with them
  compare   the residual of that world against the first one on their common days: how much of the standing part was
            realised
  moisture  tables with a standing source of water vapour (``src_q``), fitted like ``source`` to the one-day residual
            of q on the model's layers (``collect --moisture``): the law's tables hold no moisture component, and the
            world's largest standing error is its moisture's (§65.22 (13)); with ``--other`` what is left of it

The residual is kept as mode coefficients together with the modes themselves (``inv``): the modes of one degree span a
degenerate eigenspace, and a process with another number of threads computes another basis of it.

    python scripts/topo/residual_memory.py collect --world runs/topo/ip8.arg --start 2017-01-02 --days 363 --out runs/topo/memory
    python -I scripts/topo/residual_memory.py analyse --out runs/topo/memory
    python scripts/topo/residual_memory.py source --world runs/topo/law.arg --out runs/topo/memory --spec-out runs/topo/lawJ.arg
    python scripts/topo/residual_memory.py source --after --world runs/topo/law.arg --out runs/topo/memory \
        --tables-out runs/topo/memory/pi_standing_after.pt --spec-out runs/topo/lawA.arg
    python scripts/topo/residual_memory.py collect --world runs/topo/ip8J.arg --days 60 --stride 6 --out runs/topo/memory_J
    python -I scripts/topo/residual_memory.py compare --out runs/topo/memory --other runs/topo/memory_J
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def world(a):
    """The forecaster of the world of ``--world`` and its Π field."""
    import torch
    from ncore.forecast import CORE_E2, Forecaster
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    js = json.loads(open(a.world).read().partition("=")[2])
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[])
    kw.update({k: v for k, v in js.items() if k not in ("warm_start", "equation")})
    fc = Forecaster(a.data, {"w": "core:" + json.dumps(kw)})
    return fc, fc.models["w"].pi, js


def collect(a):
    import torch
    from ncore.forecast import day_of_year
    fc, pi, _ = world(a)
    days = [(dt.date.fromisoformat(f) + dt.timedelta(days=i * a.stride)).isoformat() for f in a.start
            for i in range(a.days)]  # one run of days from every start
    kinds = [i for i, k in enumerate(pi.kinds) if k in ("x", "dx")]
    Y, X, Q = [], [], []
    m = fc.models["w"]
    view = lambda s: pi.view(s) if pi.view is not None and not hasattr(s, "zeta") else s  # noqa: E731
    for i0 in range(0, len(days), a.batch):
        x0, t0 = fc.initial_state(days[i0:i0 + a.batch])
        assert fc.pi_warm_start(x0, t0, members=1), "the world needs a Π field with a random force"
        Y.append(pi._warm.float().cpu().numpy())  # [B, P, M]: yesterday's residual in mode space
        if a.moisture:  # the water vapour of the same forecast on the model's layers and cells [B, L, V] (kg/kg): the
            # tables hold no moisture component, so the warm start does not read it (design.md §65.22 (13))
            assert getattr(m, "continuous_mesh", False) and m._last is not None, "needs a continuous-mesh world"
            Q.append((view(m.encode(x0)).q - view(m._last[1]).q).float().cpu().numpy())
        pi._warm = None
        pi.reset()
        if a.state:  # what the law's linear part read at the start of that day: x′ and ∂_λx′ in the same mode basis
            start = [(dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat() for d in days[i0:i0 + a.batch]]
            xs, ts = fc.initial_state(start)
            doy = torch.tensor([day_of_year(t) for t in ts.tolist()])
            r = pi.regressors(fc.models["w"], pi.pack_state(fc.models["w"].encode(xs)) - pi.seasonal(pi.xbar, doy))
            X.append(r.view(r.shape[0], len(pi.kinds), pi.P, -1)[:, kinds].float().cpu().numpy())  # [B, 2, P, M]
        print(f"{i0 + len(Y[-1])}/{len(days)} days", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.moisture:
        np.save(os.path.join(a.out, "q_res.npy"), np.concatenate(Q))
        np.save(os.path.join(a.out, "fwd.npy"), pi.fwd.float().cpu().numpy())  # [V, M]: cells → the modes of ``inv``
    if a.state:
        np.save(os.path.join(a.out, "state_reg.npy"), np.concatenate(X))
        json.dump({"kinds": [pi.kinds[i] for i in kinds]}, open(os.path.join(a.out, "state_reg.json"), "w"))
    # the modes of a degree are a basis of a degenerate eigenspace: another process (another number of threads) may
    # compute another basis, so the coefficients are kept with the basis that made them
    np.savez(os.path.join(a.out, "residual.npz"), y=np.concatenate(Y), dates=np.array(days), deg=pi.deg.cpu().numpy(),
             inv=pi.inv.float().cpu().numpy(),
             sd=np.asarray(pi.sd.cpu() if hasattr(pi, "sd") else torch.ones(pi.P)), lag1=pi.lag1.cpu().numpy(),
             rows=json.dumps({f: [r.start, r.stop] for f, r in pi.rows.items()}), levels=np.array(fc.levels))


def standing_fit(y, doy, days):
    """Least squares of y [T, P, M] on 1, cos, sin of the annual cycle over the day indices ``days`` → [3, P, M]."""
    return np.tensordot(np.linalg.pinv(season(doy)[days]), y[days], 1)


def season(doy):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.25
    return np.stack([np.ones_like(a), np.cos(a), np.sin(a)], -1)  # the basis of the tables' seasonal source


def analyse(a):
    z = np.load(os.path.join(a.out, "residual.npz"), allow_pickle=True)
    y, deg, lag1 = z["y"].astype(np.float64), z["deg"], z["lag1"]
    rows, levels = json.loads(str(z["rows"])), list(z["levels"])
    doy = np.array([dt.date.fromisoformat(str(d)).timetuple().tm_yday - 1 for d in z["dates"]])
    T, P, M = y.shape
    y = y / np.sqrt((y**2).mean((0, 2)))[:, None]  # per component: the results are in each component's own variance
    S = season(doy)
    names = [f"{f}{levels[k]}" if f != "lnps" else "lnps" for f, (r0, r1) in rows.items() for k in range(r1 - r0)]
    groups = {f: list(range(r0, r1)) for f, (r0, r1) in rows.items()}
    out = {"days": T, "components": names, "bands": list(BANDS), "correlation": {}, "removed": {}}
    u = y - np.tensordot(S, standing_fit(y, doy, np.arange(T)), 1)  # without the standing part (fitted on all days)
    bsel = {b: (deg >= lo) & (deg <= hi) for b, (lo, hi) in BANDS.items()}

    def corr(x, k, comp, s):
        p, q = x[k:, comp][..., s], x[:-k, comp][..., s]
        return float((p * q).sum() / np.sqrt((p**2).sum() * (q**2).sum()))

    # ---- correlation of the residual with that of the days after, as it is and without its standing part
    print(f"{T} consecutive days, {P} components | correlation of the residual with that of 1, 2, 3 days later, as it is | without its "
          f"standing part (mean and annual cycle) | share of the standing part")
    print("  pooled over the components (the tables' value of the degrees in brackets):")
    for b, (lo, hi) in BANDS.items():
        c = [corr(y, k, slice(None), bsel[b]) for k in (1, 2, 3)]
        cu = [corr(u, k, slice(None), bsel[b]) for k in (1, 2, 3)]
        st = float(1 - (u[..., bsel[b]] ** 2).sum() / (y[..., bsel[b]] ** 2).sum())
        out["correlation"][f"pooled {b}"] = {"as it is": c, "without standing": cu, "standing share": st}
        print(f"    {b:7s} " + " ".join(f"{v:+.2f}" for v in c) + "  |  " + " ".join(f"{v:+.2f}" for v in cu) + f"  |  {st:.2f}"
              f"   [{lag1[lo]:.2f} … {lag1[hi]:.2f}]")
    print("  per component by band (" + ", ".join(BANDS) + "): lag 1 as it is | lag 1 without the standing part | standing share")
    for p, nm in enumerate(names):
        c1 = [corr(y, 1, p, bsel[b]) for b in BANDS]
        cu = [corr(u, 1, p, bsel[b]) for b in BANDS]
        st = [float(1 - (u[:, p][:, bsel[b]] ** 2).sum() / (y[:, p][:, bsel[b]] ** 2).sum()) for b in BANDS]
        out["correlation"][nm] = {"lag 1": c1, "lag 1 without standing": cu, "standing share": st}
        print(f"    {nm:8s} " + " ".join(f"{v:+.2f}" for v in c1) + "  |  " + " ".join(f"{v:+.2f}" for v in cu) + "  |  "
              + " ".join(f"{v:.2f}" for v in st))

    # ---- out of sample (alternating blocks of days): the share of the variance of the residual of a day removed by
    # what the tables do now, by a standing part, and by a memory of the rest
    block = np.arange(T) // a.block
    inner = np.arange(T) % a.block >= 2  # the two days before are in the same block
    kinds = ("tables", "per component", "standing", "standing + per degree", "standing + per component", "standing + matrix",
             "standing + matrix, two days")
    err = {k: np.zeros((P, M)) for k in kinds}
    tot = np.zeros((P, M))
    N = int(deg.max())
    for fold in (0, 1):
        fit, test = np.where((block % 2 == fold) & inner)[0], np.where((block % 2 != fold) & inner)[0]
        C = standing_fit(y, doy, np.where(block % 2 == fold)[0])
        st = np.tensordot(S, C, 1)  # [T, P, M]
        v = y - st
        tot += (y[test] ** 2).sum(0)
        err["tables"] += ((y[test] - lag1[deg][None, None] * y[test - 1]) ** 2).sum(0)
        err["standing"] += (v[test] ** 2).sum(0)
        g_raw = np.zeros((N + 1, P))
        g_deg, g_comp = np.zeros(N + 1), np.zeros((N + 1, P))
        for n in range(1, N + 1):
            s = deg == n
            g_raw[n] = (y[fit][:, :, s] * y[fit - 1][:, :, s]).sum((0, 2)) / (y[fit - 1][:, :, s] ** 2).sum((0, 2))
            g_deg[n] = (v[fit][:, :, s] * v[fit - 1][:, :, s]).sum() / (v[fit - 1][:, :, s] ** 2).sum()
            g_comp[n] = (v[fit][:, :, s] * v[fit - 1][:, :, s]).sum((0, 2)) / (v[fit - 1][:, :, s] ** 2).sum((0, 2))
            X = v[fit - 1][:, :, s].transpose(0, 2, 1).reshape(-1, P)
            X2 = np.concatenate([X, v[fit - 2][:, :, s].transpose(0, 2, 1).reshape(-1, P)], 1)
            Yn = v[fit][:, :, s].transpose(0, 2, 1).reshape(-1, P)
            Xt = v[test - 1][:, :, s].transpose(0, 2, 1)  # [T', m, P]
            Xt2 = np.concatenate([Xt, v[test - 2][:, :, s].transpose(0, 2, 1)], 2)
            for XX, XXt, k in ((X, Xt, "standing + matrix"), (X2, Xt2, "standing + matrix, two days")):
                G = XX.T @ XX
                A = np.linalg.solve(G + a.ridge * np.trace(G) / len(G) * np.eye(len(G)), XX.T @ Yn)  # [k·P, P]
                err[k][:, s] += ((v[test][:, :, s].transpose(0, 2, 1) - XXt @ A) ** 2).sum(0).T
        err["per component"] += ((y[test] - g_raw[deg].T[None] * y[test - 1]) ** 2).sum(0)
        err["standing + per degree"] += ((v[test] - g_deg[deg][None, None] * v[test - 1]) ** 2).sum(0)
        err["standing + per component"] += ((v[test] - g_comp[deg].T[None] * v[test - 1]) ** 2).sum(0)
    print("share of the variance of a day's residual removed out of sample | " + " | ".join(kinds))
    sets = {"all": list(range(P)), **groups}
    for extra in a.show:
        if extra in names:
            sets[extra] = [names.index(extra)]
    for gname, comp in sets.items():
        for b in BANDS:
            r = {k: float(1 - err[k][comp][:, bsel[b]].sum() / tot[comp][:, bsel[b]].sum()) for k in kinds}
            out["removed"][f"{gname} {b}"] = r
            print(f"  {gname:8s} {b:7s} " + " | ".join(f"{r[k]:+.3f}" for k in kinds))
    json.dump(out, open(os.path.join(a.out, "memory.json"), "w"), indent=1)


def source(a):
    """Tables whose seasonal source has the standing part of the residual added (one Picard step: the residual is what
    the world, with its present source, still misses after one day). Each coefficient (mean, cos, sin) of a component
    and degree is shrunk by its sampling noise, 1 − Σ se² / Σ c² over the modes of the degree (se from the variance of
    the rest and its day-to-day correlation)."""
    import torch
    z = np.load(os.path.join(a.out, "residual.npz"), allow_pickle=True)
    y, deg = z["y"].astype(np.float64), z["deg"]
    doy = np.array([dt.date.fromisoformat(str(d)).timetuple().tm_yday - 1 for d in z["dates"]])
    T, P, M = y.shape
    S = season(doy)
    C = standing_fit(y, doy, np.arange(T))  # [3, P, M]
    u = y - np.tensordot(S, C, 1)
    lev = np.diag(np.linalg.inv(S.T @ S))  # [3]
    keep = np.zeros((3, P, int(deg.max()) + 1))
    for n in range(1, int(deg.max()) + 1):
        s = deg == n
        var = (u[:, :, s] ** 2).mean(0)  # [P, m]
        rho = ((u[1:, :, s] * u[:-1, :, s]).sum((0, 2)) / (u[:, :, s] ** 2).sum((0, 2))).clip(0, 0.95)  # [P]
        se2 = lev[:, None, None] * (var * ((1 + rho) / (1 - rho))[:, None])[None]  # [3, P, m]
        keep[:, :, n] = (1 - se2.sum(-1) / (C[:, :, s] ** 2).sum(-1).clip(1e-300)).clip(0, 1)
    Cs = C * keep[:, :, deg] * (deg > 0)
    if a.mean_only:
        Cs[1:] = 0
    js = json.loads(open(a.world).read().partition("=")[2])
    tables = torch.load(js["pi_field"]["tables"], map_location="cpu", weights_only=False)
    d = torch.tensor(Cs) @ torch.tensor(z["inv"], dtype=torch.float64)  # [3, P, V], with the basis of the coefficients
    print(f"{T} days | the standing part of the residual, share of its variance by band (as fitted | kept after the shrinking) "
          f"and the size of the added source against the present one")
    rows = json.loads(str(z["rows"]))
    sc = (y**2).mean((0, 2))
    for f, (r0, r1) in rows.items():
        for bname, (lo, hi) in BANDS.items():
            s = (deg >= lo) & (deg <= hi)
            w = 1 / sc[r0:r1, None]
            full = ((np.tensordot(S, C[:, r0:r1][:, :, s], 1) ** 2).mean(0) * w).sum() / ((y[:, r0:r1][:, :, s] ** 2).mean(0) * w).sum()
            kept = ((np.tensordot(S, Cs[:, r0:r1][:, :, s], 1) ** 2).mean(0) * w).sum() / ((y[:, r0:r1][:, :, s] ** 2).mean(0) * w).sum()
            print(f"  {f:5s} {bname:7s} {full:.3f} | {kept:.3f}")
        old = tables["src"][:, r0:r1].double()
        print(f"  {f:5s} added source rms / present source rms: {float(d[:, r0:r1].double().pow(2).mean().sqrt() / old.pow(2).mean().sqrt()):.3f}")
    if a.after:  # as a source of its own, added after the transfer (PiField ``src_after``)
        tables["src_after"] = d.to(tables["src"].dtype) + (tables["src_after"] if tables.get("src_after") is not None else 0)
    else:
        tables["src"] = tables["src"] + d.to(tables["src"].dtype)
    tables["src_standing"] = {"residual": os.path.join(a.out, "residual.npz"), "days": T, "mean_only": bool(a.mean_only),
                              "after": bool(a.after)}
    torch.save(tables, a.tables_out)
    js["pi_field"]["tables"] = a.tables_out
    name = os.path.splitext(os.path.basename(a.spec_out))[0]
    open(a.spec_out, "w").write(f"{name}={json.dumps(js)}")
    print(f"tables → {a.tables_out}\nworld → {a.spec_out}")


def moisture(a):
    """Tables with a standing source of water vapour, ``src_q`` [3, L, V] (kg/kg per day; ``PiField``): the mean and
    annual cycle of the one-day residual of q on the model's layers (``collect --moisture``), in the modes of the
    collection. The area mean (degree 0) counts: most of the residual is a vertical exchange the world lacks. Each
    coefficient of a layer and degree is shrunk by its sampling noise as in ``source``. ``--other``: the collection
    of a world that already has the source, to see what is left of the standing part."""
    import torch
    z = np.load(os.path.join(a.out, "residual.npz"), allow_pickle=True)
    q = np.load(os.path.join(a.out, "q_res.npy")).astype(np.float64)  # [T, L, V]
    fwd, inv, deg = np.load(os.path.join(a.out, "fwd.npy")).astype(np.float64), z["inv"].astype(np.float64), z["deg"]
    doy = np.array([dt.date.fromisoformat(str(d)).timetuple().tm_yday - 1 for d in z["dates"]])
    T, L, V = q.shape
    y = q @ fwd  # [T, L, M]
    S = season(doy)
    C = standing_fit(y, doy, np.arange(T))  # [3, L, M]
    u = y - np.tensordot(S, C, 1)
    lev = np.diag(np.linalg.inv(S.T @ S))
    keep = np.zeros((3, L, int(deg.max()) + 1))
    for n in range(int(deg.max()) + 1):
        s = deg == n
        var = (u[:, :, s] ** 2).mean(0)  # [L, m]
        rho = ((u[1:, :, s] * u[:-1, :, s]).sum((0, 2)) / (u[:, :, s] ** 2).sum((0, 2)).clip(1e-300)).clip(0, 0.95)  # [L]
        se2 = lev[:, None, None] * (var * ((1 + rho) / (1 - rho))[:, None])[None]  # [3, L, m]
        keep[:, :, n] = (1 - se2.sum(-1) / (C[:, :, s] ** 2).sum(-1).clip(1e-300)).clip(0, 1)
    Cs = C * keep[:, :, deg]
    if a.mean_only:
        Cs[1:] = 0
    d = Cs @ inv  # [3, L, V]
    fit = np.tensordot(S, Cs, 1)  # [T, L, M]
    print(f"{T} days, {L} layers (0 = top) | one-day residual of q, g/kg per day\n"
          f"layer | rms of the residual (cells) | in the modes | standing share of the modes' variance, as fitted / kept | "
          f"mean source (cell mean) | its rms over the cells")
    out = {"days": int(T), "layers": []}
    for k in range(L):
        tot_cells = (q[:, k] ** 2).mean()
        full = (np.tensordot(S, C[:, k], 1) ** 2).sum(-1).mean() / (y[:, k] ** 2).sum(-1).mean()
        kept = (fit[:, k] ** 2).sum(-1).mean() / (y[:, k] ** 2).sum(-1).mean()
        in_modes = ((y[:, k] @ inv) ** 2).mean() / tot_cells
        row = {"layer": k, "rms": float(1e3 * np.sqrt(tot_cells)), "in_modes": float(in_modes), "standing": float(full),
               "kept": float(kept), "mean_source": float(1e3 * d[0, k].mean()), "source_rms": float(1e3 * np.sqrt((d[0, k] ** 2).mean()))}
        out["layers"].append(row)
        print(f"  {k:2d}  | {row['rms']:.4f} | {in_modes:.3f} | {full:.3f} / {kept:.3f} | {row['mean_source']:+.4f} | {row['source_rms']:.4f}")
    if a.other:  # what a world with the source still misses: the standing part of its residual against this one's
        q2 = np.load(os.path.join(a.other, "q_res.npy")).astype(np.float64)
        z2 = np.load(os.path.join(a.other, "residual.npz"), allow_pickle=True)
        doy2 = np.array([dt.date.fromisoformat(str(x)).timetuple().tm_yday - 1 for x in z2["dates"]])
        common = [(i, list(z2["dates"]).index(x)) for i, x in enumerate(z["dates"]) if x in set(z2["dates"])]
        i1, i2 = np.array([c[0] for c in common]), np.array([c[1] for c in common])
        print(f"{len(common)} common days | mean residual over them (cell rms, g/kg per day): without | with the source | "
              f"rms of the daily residual: without | with")
        for k in range(L):
            m1, m2 = q[i1, k].mean(0), q2[i2, k].mean(0)
            print(f"  {k:2d}  | {1e3 * np.sqrt((m1 ** 2).mean()):.4f} | {1e3 * np.sqrt((m2 ** 2).mean()):.4f} | "
                  f"{1e3 * np.sqrt((q[i1, k] ** 2).mean()):.4f} | {1e3 * np.sqrt((q2[i2, k] ** 2).mean()):.4f}")
        return
    js = json.loads(open(a.world).read().partition("=")[2])
    tables = torch.load(js["pi_field"]["tables"], map_location="cpu", weights_only=False)
    tables["src_q"] = torch.tensor(d, dtype=tables["src"].dtype)
    tables["src_q_fit"] = {"residual": os.path.join(a.out, "q_res.npy"), "days": int(T), "mean_only": bool(a.mean_only)}
    torch.save(tables, a.tables_out)
    js["pi_field"]["tables"] = a.tables_out
    name = os.path.splitext(os.path.basename(a.spec_out))[0]
    open(a.spec_out, "w").write(f"{name}={json.dumps(js)}")
    json.dump(out, open(os.path.splitext(a.tables_out)[0] + "_fit.json", "w"), indent=1)
    print(f"tables → {a.tables_out}\nworld → {a.spec_out}")


def compare(a):
    """What a changed source did: the residual of the world of ``--other`` against that of ``--out`` on their common
    days. Per field and band, in each component's own variance: the realised fraction of the standing part (the change
    of the one-day forecast projected on the standing part of the first residual), the variance of the new residual
    over the old one, and the share of the mean over the days in each."""
    z0, z1 = (np.load(os.path.join(d, "residual.npz"), allow_pickle=True) for d in (a.out, a.other))
    if np.abs(z0["inv"] - z1["inv"]).max() > 1e-4 * np.abs(z0["inv"]).max():
        raise SystemExit("the two residuals were collected with different mode bases (another number of threads?)")
    where = {str(d): i for i, d in enumerate(z0["dates"])}
    i0 = np.array([where[str(d)] for d in z1["dates"]])
    y, y0, y1, deg = z0["y"].astype(np.float64), z0["y"][i0].astype(np.float64), z1["y"].astype(np.float64), z0["deg"]
    doy = np.array([dt.date.fromisoformat(str(d)).timetuple().tm_yday - 1 for d in z0["dates"]])
    A = np.tensordot(season(doy)[i0], standing_fit(y, doy, np.arange(len(y))), 1)  # the standing part on those days
    R = y0 - y1  # the change of the one-day forecast
    sc = (y**2).mean((0, 2))
    out = {}
    print(f"{len(i0)} common days | realised fraction of the standing part | variance new / old | share of the mean over the days old → new")
    for f, (r0, r1) in json.loads(str(z0["rows"])).items():
        for b, (lo, hi) in BANDS.items():
            s = (deg >= lo) & (deg <= hi)
            w = (1 / sc[r0:r1])[None, :, None]
            A_, R_, D0, D1 = (x[:, r0:r1][:, :, s] for x in (A, R, y0, y1))
            mean = [float((D.mean(0) ** 2 * w[0]).sum() / ((D**2).mean(0) * w[0]).sum()) for D in (D0, D1)]
            out[f"{f} {b}"] = {"realised": float((R_ * A_ * w).sum() / (A_**2 * w).sum()),
                               "variance ratio": float((D1**2 * w).sum() / (D0**2 * w).sum()), "mean share": mean}
            o = out[f"{f} {b}"]
            print(f"  {f:5s} {b:7s} {o['realised']:+.2f} | {o['variance ratio']:.3f} | {mean[0]:.3f} → {mean[1]:.3f}")
    json.dump(out, open(os.path.join(a.other, "compare.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "analyse", "source", "moisture", "compare"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/memory"))
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", os.path.join(ROOT, "data/era5_5p625_daily")))
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/ip8.arg"))
    ap.add_argument("--start", nargs="+", default=["2017-01-02"], help="collect: the first day (several: a run of "
                    "--days from each)")
    ap.add_argument("--days", type=int, default=240)
    ap.add_argument("--stride", type=int, default=1, help="collect: days between the collected days (1 for analyse)")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--state", action="store_true", help="collect: also save the start state's regressors x′, ∂_λx′ "
                    "(state_reg.npy, for column_probe.py)")
    ap.add_argument("--moisture", action="store_true", help="collect: also save the one-day residual of the water "
                    "vapour on the model's layers and cells (q_res.npy [days, L, V], kg/kg) and the cells → modes map")
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--block", type=int, default=20, help="days per block of the out-of-sample split (alternating)")
    ap.add_argument("--show", nargs="*", default=["zeta500", "zeta850", "temp500", "temp850", "temp1000"])
    ap.add_argument("--tables-out", default=os.path.join(ROOT, "runs/topo/memory/pi_standing.pt"))
    ap.add_argument("--spec-out", default=os.path.join(ROOT, "runs/topo/lawJ.arg"), help="the world of --world with the new tables")
    ap.add_argument("--mean-only", action="store_true", help="source: add the mean of the residual only, not its annual cycle")
    ap.add_argument("--after", action="store_true", help="source: add it after the transfer (src_after), not to the source "
                    "the transfer acts on")
    ap.add_argument("--other", help="compare, moisture: the directory of the residual of the changed world")
    a = ap.parse_args()
    {"collect": collect, "analyse": analyse, "source": source, "moisture": moisture, "compare": compare}[a.mode](a)


if __name__ == "__main__":
    main()
