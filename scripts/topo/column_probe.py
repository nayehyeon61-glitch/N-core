"""Is what the Π law leaves of a day's error a function of the column state? A probe, not a model (design.md §65.22 (11)).

The in-core one-day residual of the law (``residual_memory.py collect --state``: 27 components × modes, one directory
per collection, e.g. 364 days of 2017) is taken to the mesh cells, its standing part (mean and annual cycle, fitted on
the fitting days) is removed, and the rest is regressed on what the column under each cell knows at the start of the day:

  state    the anomaly x′ of the 27 components and its eastward derivative ∂_λx′ (what the law's linear part reads),
           with the latitude and the season
  moist    specific humidity and the horizontal divergence of the wind on the 13 levels (what the dry core does not read)
  memory   yesterday's residual of the same column (what the warm start reads)
  arrival  the anomaly of the 27 components that the forecast itself has in the column at the end of the day
           (the analysis of that day − the residual): what the day's flow brought there, as the core has it
  signed   the same, its positive and its negative part apart: a linear fit on it is a law with one gain for cyclonic
           and another for anticyclonic (warm and cold) anomalies, the simplest term a linear law cannot hold
  scales   the state once per band of degrees (n 1–5, 6–12, 13–20, 21–30) in place of the state as it is: the column
           then knows which scale its anomaly belongs to, as the law does with one matrix per degree

once linearly (ridge) and once with a small network (two hidden layers), fitted on alternating blocks of days and scored
on the others. The share of the residual variance removed, per band of degrees and group of components, says how much
a closure that is local to the column finds: linear − standing is its linear part, network − linear its nonlinear
part. The fit minimises what is scored: every scored band of every component weighs the same in its target and the
degrees outside the bands are left out (``--no-whiten``: the plain squared error on the cells, which the bands with
the most variance dominate, for the vorticity the small scales). It is a
lower bound of what is a function of the state: the network is small, the days are few (``--fit-share`` gives the
learning curve) and a day's residual also depends on the air upstream, of which only ``arrival`` knows.

    python -I scripts/topo/column_probe.py --out runs/topo/memory_all
    python -I scripts/topo/column_probe.py --out runs/topo/memory_1516 runs/topo/memory_all --fit-share 0.33
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import residual_memory as rm  # noqa: E402

ROOT = rm.ROOT
SETS = {"state": ("state",), "state + moist": ("state", "moist"), "moist": ("moist",), "memory": ("memory",),
        "state + memory": ("state", "memory"), "state + moist + memory": ("state", "moist", "memory"),
        "scales + moist + memory": ("scales", "moist", "memory"), "arrival": ("arrival",),
        "state + memory + arrival": ("state", "memory", "arrival"), "signed": ("signed",),
        "state + memory + signed": ("state", "memory", "signed"),
        "state + moist + memory + arrival": ("state", "moist", "memory", "arrival")}


def moist(data, starts, lat_c, lon_c):
    """Specific humidity and the divergence of the wind of the start days, on the cells → two arrays [T, 13, V]."""
    from scipy.interpolate import RegularGridInterpolator

    st = np.load(os.path.join(data, "static.npz"))
    lat, lon = np.deg2rad(st["lat"].astype(np.float64)), np.deg2rad(st["lon"].astype(np.float64))
    order = np.argsort(lat)
    lon_p = np.concatenate([lon, [lon[0] + 2 * np.pi]])
    pts = np.stack([np.clip(lat_c, lat[order][0], lat[order][-1]), np.mod(lon_c, 2 * np.pi)], -1)
    cos, a, dl = np.cos(lat)[:, None], 6.371e6, lon[1] - lon[0]  # the eastward difference is periodic

    def cells(f):  # [13, H, W] → [13, V]
        f = np.concatenate([f, f[..., :1]], -1)[:, order]
        return np.stack([RegularGridInterpolator((lat[order], lon_p), x)(pts) for x in f]).astype(np.float32)

    files, Q, D = {}, [], []
    for d in starts:
        if d.year not in files:
            files[d.year] = {v: np.load(os.path.join(data, str(d.year), f"{v}.npy"), mmap_mode="r") for v in "quv"}
        i = d.timetuple().tm_yday - 1
        q, u, v = (np.asarray(files[d.year][k][i], dtype=np.float64) for k in "quv")
        div = ((np.roll(u, -1, 2) - np.roll(u, 1, 2)) / (2 * dl) + np.gradient(v * cos, lat, axis=1)) / (a * cos)
        Q.append(cells(q))
        D.append(cells(div))
    return np.stack(Q), np.stack(D)


def network(F, Y, Fv, Yv, Ft, a):
    """Two hidden layers on standardised inputs, early stopping on the held-out days → prediction for Ft."""
    import torch

    torch.manual_seed(0)
    F, Y, Fv, Yv, Ft = (torch.as_tensor(x, dtype=torch.float32) for x in (F, Y, Fv, Yv, Ft))
    net = torch.nn.Sequential(torch.nn.Linear(F.shape[1], a.width), torch.nn.SiLU(), torch.nn.Linear(a.width, a.width),
                              torch.nn.SiLU(), torch.nn.Linear(a.width, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * (len(F) // a.batch + 1))
    best, state = float("inf"), None
    for _ in range(a.epochs):
        net.train()
        perm = torch.randperm(len(F))
        for i in range(0, len(F), a.batch):
            j = perm[i:i + a.batch]
            loss = ((net(F[j]) - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            val = float(sum(((net(Fv[i:i + 65536]) - Yv[i:i + 65536]) ** 2).sum() for i in range(0, len(Fv), 65536)) / Yv.numel())
        if val < best:
            best, state = val, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    with torch.no_grad():
        return torch.cat([net(Ft[i:i + 65536]) for i in range(0, len(Ft), 65536)]).numpy()


def ridge(pairs, lam):
    """Ridge regression of Y on the rows of F over the ``pairs`` (F, Y), the normal equations summed in double
    precision → [inputs, outputs]."""
    n, k = pairs[0][0].shape[1], pairs[0][1].shape[1]
    G, B = np.zeros((n, n)), np.zeros((n, k))
    for F, Y in pairs:
        for i in range(0, len(F), 262144):
            f = F[i:i + 262144].astype(np.float64)
            G += f.T @ f
            B += f.T @ Y[i:i + 262144]
    return np.linalg.solve(G + lam * np.trace(G) / n * np.eye(n), B)


def load(outs, block, by_band):
    """The collections ``outs`` → the residual [T, P, V] and the state regressors [T, 2P, V] on the cells (``by_band``: also
    the regressors of each band of degrees, [T, 8P, V]), each collection taken there with its own mode basis: the modes
    of a degree are a basis of a degenerate eigenspace, and another process has another one."""
    zs = [np.load(os.path.join(o, "residual.npz"), allow_pickle=True) for o in outs]
    xs = [np.load(os.path.join(o, "state_reg.npy"), mmap_mode="r") for o in outs]
    n = sum(z["y"].shape[0] * z["y"].shape[2] for z in zs)
    ysd = np.sqrt(sum((z["y"].astype(np.float64) ** 2).sum((0, 2)) for z in zs) / n)  # per component, as residual_memory.analyse
    xsd = np.sqrt(sum((np.asarray(x, dtype=np.float64) ** 2).sum((0, 3)) for x in xs) / n)  # [2, P]
    deg = zs[0]["deg"]
    bands = [(deg >= lo) & (deg <= hi) for lo, hi in rm.BANDS.values()]
    R, X, A, B, days, blocks, inner = [], [], [], [], [], [], []
    for z, x in zip(zs, xs):
        assert (z["deg"] == deg).all()
        inv = z["inv"].astype(np.float32)  # [M, V]: coefficients → cells
        T = z["y"].shape[0]
        # the forecast at the end of day t = the analysis of that day (the start of day t + 1) − the residual of day t
        end = (np.asarray(x[1:, 0]) - z["y"][:-1]) * (deg > 0)
        x = (np.asarray(x) / xsd[:, :, None]).astype(np.float32)
        R.append((z["y"] / ysd[:, None]).astype(np.float32) @ inv)
        X.append((x @ inv).reshape(T, -1, inv.shape[1]))
        A.append(np.concatenate([(end / xsd[0][:, None]).astype(np.float32) @ inv, np.zeros_like(R[-1][:1])]))
        if by_band:
            B.append(np.concatenate([((x * b) @ inv).reshape(T, -1, inv.shape[1]) for b in bands], 1))
        days += [dt.date.fromisoformat(str(d)) for d in z["dates"]]
        first = 2 * ((blocks[-1][-1] + 2) // 2) if blocks else 0  # blocks do not reach across collections
        blocks.append(first + np.arange(T) // block)
        inner.append((np.arange(T) % block >= 2) & (np.arange(T) < T - 1))  # two days between the fitting days and the
        # scored days; the last day of a collection has no analysis after it
    return (np.concatenate(R), np.concatenate(X), np.concatenate(A), np.concatenate(B) if by_band else None, days,
            np.concatenate(blocks), np.concatenate(inner), zs[0]["inv"].astype(np.float64), deg, json.loads(str(zs[0]["rows"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--out", nargs="+", default=[os.path.join(ROOT, "runs/topo/memory_all")], help="one or more collections")
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--decay", type=float, default=1e-4)
    ap.add_argument("--sets", nargs="+", default=["state + moist", "memory", "state + moist + memory", "arrival",
                                                   "state + memory + arrival", "state + moist + memory + arrival"])
    ap.add_argument("--fit-share", type=float, default=1.0, help="share of the fitting blocks used, spread evenly over "
                    "the days (a learning curve)")
    ap.add_argument("--no-whiten", action="store_true", help="fit the plain squared error on the cells")
    ap.add_argument("--by-latitude", action="store_true", help="every input also times sin φ and sin² φ: the linear fit "
                    "is then a law whose gains depend on the latitude (the Coriolis parameter), which the law per degree cannot")
    ap.add_argument("--result", default=None)
    a = ap.parse_args()
    import torch
    from ncore.manifold import SphereMesh

    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    used = {p for k in a.sets for p in SETS[k]}
    R, X, arrival, scales, days, block, inner, inv, deg, rows = load(a.out, a.block, "scales" in used)
    fwd = np.linalg.pinv(inv)  # [V, M]: cells → coefficients (exact on the span of the modes); inv [M, V] back
    T, P, V = R.shape
    M = fwd.shape[1]
    band = np.full(M, len(rm.BANDS))  # the band of every mode; the degrees outside the scored bands are one more
    for i, (lo, hi) in enumerate(rm.BANDS.values()):
        band[(deg >= lo) & (deg <= hi)] = i
    doy = np.array([d.timetuple().tm_yday - 1 for d in days])
    mesh = SphereMesh.icosahedral(int(round(np.log((V - 2) / 10) / np.log(4))))
    assert mesh.n_vertices == V
    lat_c, lon_c = np.asarray(mesh.lat, dtype=np.float64), np.asarray(mesh.lon, dtype=np.float64)
    if np.abs(lat_c).max() > 2:  # degrees
        lat_c, lon_c = np.deg2rad(lat_c), np.deg2rad(lon_c)
    geo = np.stack([np.sin(lat_c), np.cos(lat_c)])[None].repeat(T, 0).astype(np.float32)  # [T, 2, V]
    sea = rm.season(doy)[:, 1:, None].repeat(V, 2).astype(np.float32)  # [T, 2, V]
    S = rm.season(doy).astype(np.float32)
    parts = {"state": np.concatenate([X, geo, sea], 1)} if "state" in used else {}
    del X
    if "moist" in used:
        parts["moist"] = np.concatenate([*moist(a.data, [d - dt.timedelta(days=1) for d in days], lat_c, lon_c), geo, sea], 1)
    if "scales" in used:
        parts["scales"] = np.concatenate([scales, geo, sea], 1)
    if "arrival" in used:
        parts["arrival"] = np.concatenate([arrival, geo, sea], 1)
    if "signed" in used:
        parts["signed"] = np.concatenate([np.maximum(arrival, 0), np.minimum(arrival, 0), geo, sea], 1)
    del scales, arrival
    names = ["standing"] + [f"{k}, {m}" for k in a.sets for m in ("linear", "network")]
    err, tot = {k: np.zeros((P, M)) for k in names}, np.zeros((P, M))

    def flat(x, t):  # [T, C, V] on the days t → [len(t)·V, C]
        return x[t].transpose(0, 2, 1).reshape(-1, x.shape[1])

    def coef(x):  # fields on the cells [n, P, V] → their coefficients [n, P, M]
        return np.concatenate([x[i:i + 64].astype(np.float64) @ fwd for i in range(0, len(x), 64)])

    for fold in (0, 1):
        test = np.where((block % 2 != fold) & inner)[0]
        blocks = np.unique(block[block % 2 == fold])
        blocks = blocks[np.unique(np.round(np.linspace(0, len(blocks) - 1, max(2, round(a.fit_share * len(blocks))))).astype(int))]
        held = np.where(np.isin(block, blocks[4::5] if len(blocks) > 4 else blocks[-1:]) & inner)[0]  # early stopping
        fit = np.setdiff1d(np.where(np.isin(block, blocks) & inner)[0], held)
        C = rm.standing_fit(R, doy, np.where(block % 2 == fold)[0]).astype(np.float32)
        v = R - np.tensordot(S, C, 1)  # [T, P, V]
        tot += (coef(R[test]) ** 2).sum(0)
        vt = coef(v[test])  # [n, P, M]
        err["standing"] += (vt**2).sum(0)
        parts["memory"] = np.concatenate([v[:1], v[:-1]])  # yesterday's rest (the first days of a block are not used)
        w = np.ones((P, M))  # the target of the fit: every scored band of every component with the same variance, the
        if not a.no_whiten:  # degrees outside the bands left out; then back on the cells
            c2 = (coef(v[fit]) ** 2).mean(0)  # [P, M]
            for i in range(len(rm.BANDS)):
                w[:, band == i] = np.sqrt(c2[:, band == i].sum(1, keepdims=True))
            w[:, band == len(rm.BANDS)] = np.inf
        target = lambda t: ((coef(v[t]) / w) @ inv).astype(np.float32)  # noqa: E731
        ys = flat(target(fit), np.arange(len(fit))).std(0)
        Yf, Yh = flat(target(fit), np.arange(len(fit))) / ys, flat(target(held), np.arange(len(held))) / ys
        for k in a.sets:
            F = np.concatenate([parts[p] for p in SETS[k]], 1) if len(SETS[k]) > 1 else parts[SETS[k][0]]
            if a.by_latitude:
                F = np.concatenate([F, F * geo[:1, :1], F * geo[:1, :1] ** 2], 1)  # geo[:, 0] is sin φ
            mu, sd = flat(F, fit).mean(0, dtype=np.float64).astype(np.float32), flat(F, fit).std(0, dtype=np.float64).astype(np.float32) + 1e-12
            Ff, Fh, Ft = ((flat(F, t) - mu) / sd for t in (fit, held, test))
            del F
            W = ridge([(Ff, Yf), (Fh, Yh)], a.ridge).astype(np.float32)
            for m, pred in (("linear", Ft @ W), ("network", network(Ff, Yf, Fh, Yh, Ft, a))):
                p = coef((pred * ys).reshape(len(test), V, P).transpose(0, 2, 1))
                err[f"{k}, {m}"] += ((vt - np.where(np.isfinite(w), p * np.where(np.isfinite(w), w, 0), 0)) ** 2).sum(0)
            print(f"fold {fold}: {k} ({Ff.shape[1]} inputs, {len(Ff)} fitting columns of {len(fit)} days) done", flush=True)
    groups = {"all": list(range(P)), **{f: list(range(r0, r1)) for f, (r0, r1) in rows.items()}}
    print(f"share of a day's in-core residual variance removed out of sample ({T} days, ridge {a.ridge}, width {a.width}, "
          f"{a.epochs} epochs, {a.fit_share:g} of the fitting blocks, {'plain' if a.no_whiten else 'band-whitened'} target"
          f"{', inputs also times sin and sin² of the latitude' if a.by_latitude else ''})")
    out = {}
    for g, comp in groups.items():
        for b, (lo, hi) in rm.BANDS.items():
            sel = (deg >= lo) & (deg <= hi)
            out[f"{g} {b}"] = {k: float(1 - err[k][comp][:, sel].sum() / tot[comp][:, sel].sum()) for k in names}
    for g in groups:
        print(f"  {g}: n1-5 / n6-12 / n13-20 / n21-30")
        for k in names:
            print(f"    {k:34s} " + " / ".join(f"{out[f'{g} {b}'][k]:+.3f}" for b in rm.BANDS))
    json.dump(out, open(a.result or os.path.join(a.out[0], "column_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
