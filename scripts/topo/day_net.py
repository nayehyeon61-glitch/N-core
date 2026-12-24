"""Panel 1 as a network: the day's model error inferred from the coarse state, as a source inside the core
(design.md §65.31).

A one-day forecast of the deterministic world errs at 6, 12, 18 and 24 h (``day_frame.py collect``). The part of it
that is a function of the state the day starts from is what the unresolved scales and the missing physics do to the
resolved ones; a network that reads that state (and what it is given of the refined field) infers it. The network does
not give the error but what makes it: a source, a constant tendency f of the day for the 27 rows of the Π field (ζ and T
on 13 layers, ln pₛ) and for the vapour, and an offset b, what a start from an analysis turns into within hours and stays.
What a source leaves after 6 … 24 h is the core's own linear response R (``day_frame.py response``), and the loss is
taken behind it,

    Σ_h Σ_rows | v_h − R_h f(state) − b(state) |² / |v_h|²,        v = the error without what repeats every year,

so the network is asked for the model error of a weak-constraint assimilation of the day's four analyses
(Trémolet 2006), and its output can be put into the core as it is.

The network: a small U-shaped convolutional one on the data's own grid (three resolutions, periodic in longitude, rows
beyond a pole taken from the other side). Inputs (``--sets``, joined by +):

    start     the state the day starts from: anomalies of u, v, T, q, z on 13 levels and pₛ from the fitting years'
              climate of the place and season, the full u, v, T, q on 5 levels, land, height, latitude, season
    board     the pairs of the refined (1.5°) field at the start (``refined_board.py``): high, low, owner of 6 rows
    board-6   the same 6 hours earlier (board-12: 12 hours): how the combination of the pairs moves
    pairs     the same without the owner: what the operator of the day carries on
    moments   what else the refined field has inside a cell: its slopes and its variance
    arrival   the core's own forecast of the end of the day (known in the core after a first pass)

    python scripts/topo/day_net.py fit --sets start --name start
    python scripts/topo/day_net.py predict --name start
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402
from ncore.stochastic.panel import FULL, Mirror, UNet, fixed_channels, grid_to_cells, season, start_channels, start_signs  # noqa: E402
from ncore.stochastic.response import DayResponse  # noqa: E402

ROOT = df.ROOT
RD = 287.04
SETS = {"board": ("high", "low", "owner"), "pairs": ("high", "low"), "moments": ("east", "north", "variance")}
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def seasonal_fit(x, doy, chunk=16):
    S = season(doy)
    return np.linalg.solve(S.T @ S, sum(S[i:i + chunk].T @ x[i:i + chunk].reshape(-1, int(np.prod(x.shape[1:]))).astype(np.float64)
                                        for i in range(0, len(x), chunk))).reshape(3, *x.shape[1:]).astype(np.float32)


def start_set(a, dates, train, st, room=0):
    """The channels of the set ``start`` [T, C + room, lat, lon] (half precision; ``room`` for others after them, not filled) and
    the climate and units they are made with."""
    lev = [int(x) for x in st["levels"]]
    doy = np.array([d.timetuple().tm_yday - 1 for d in dates])
    maps = {(y, v): np.load(os.path.join(ROOT, a.starts, str(y), f"{v}.npy"), mmap_mode="r") for y in sorted({d.year for d in dates}) for v in ("u", "v", "t", "q", "z", "sp")}
    get = lambda v, i: np.stack([maps[dates[k].year, v][doy[k]] for k in i]).astype(np.float32)  # noqa: E731
    w = np.cos(np.deg2rad(st["lat"])).astype(np.float32)[:, None]
    tr, keep = np.where(train)[0], {}
    for v in ("u", "v", "t", "q", "z", "sp"):
        x = get(v, tr)
        x = x if x.ndim == 4 else x[:, None]
        k = keep[v] = {"clim": seasonal_fit(x, doy[tr])}
        if v in ("u", "v", "t", "q"):
            f = x[:, [lev.index(p) for p in FULL]]
            k.update(full_mean=f.mean((0, 2, 3)) * (v != "v"), full_sd=f.std((0, 2, 3)))
        sq = 0.0
        for i in range(0, len(tr), 64):
            sq = sq + ((x[i:i + 64] - np.tensordot(season(doy[tr[i:i + 64]]), k["clim"], 1)) ** 2 * w).sum(0, dtype=np.float64)
        k["sd"] = np.sqrt((sq.mean((-2, -1)) / len(tr) / w.mean()).astype(np.float32))
    out = None
    for i in np.array_split(np.arange(len(dates)), max(1, len(dates) // 64)):
        x = start_channels({v: get(v, i) for v in keep}, season(doy[i]), keep, lev)
        if out is None:
            out = np.empty((len(dates), x.shape[1] + room, *x.shape[2:]), np.float16)
        out[i, :x.shape[1]] = x
    return out, keep


def board_channels(a, dates, back, kept):
    """What ``refined_board.py`` keeps of the refined field ``back`` hours before the starts [T, 6 rows · kept, …]."""
    out = []
    names = ("high", "low", "owner", "east", "north", "variance")
    ix = [names.index(k) for k in kept]
    when = [dt.datetime(d.year, d.month, d.day, 18) - dt.timedelta(hours=back) for d in dates]  # it may lie in the next year or in the one before
    maps = {y: np.load(os.path.join(ROOT, a.board, f"{y}.npy"), mmap_mode="r") for y in sorted({t.year for t in when})}
    for t in when:
        out.append(maps[t.year][(t - dt.datetime(t.year, 1, 1)).days * 4 + t.hour // 6][:, ix].reshape(-1, *maps[t.year].shape[-2:]))
    x = np.stack(out).astype(np.float32)
    signed = np.array([k in ("owner", "east", "north") for k in kept] * 6)[None, :, None, None]
    return np.where(signed, np.sign(x) * np.log1p(np.abs(x)), np.log1p(np.abs(x)))


def place_channels(a, dates, back):
    """Where in their cells the pairs of the refined field ``back`` hours before the starts lie, [T, 2 · 12, …] (half precision): of every kind to the north
    and to the east of the cell's centre, in cells (``refined_board.py``)."""
    when = [dt.datetime(d.year, d.month, d.day, 18) - dt.timedelta(hours=back) for d in dates]
    maps = {y: np.load(os.path.join(ROOT, a.board, f"{y}.place.npy"), mmap_mode="r") for y in sorted({t.year for t in when})}
    out = np.empty((len(when), 24, *next(iter(maps.values())).shape[-2:]), np.float16)
    for n, t in enumerate(when):
        out[n] = maps[t.year][(t - dt.datetime(t.year, 1, 1)).days * 4 + t.hour // 6].reshape(out.shape[1:]) / np.float32(254)
    return out


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    st = np.load(os.path.join(ROOT, a.starts, "static.npz"))
    lat, lon = st["lat"].astype(float), st["lon"].astype(float)
    H, W = len(lat), len(lon)
    z = df.load(a.collection, ("err", "err_q"), handed=True)
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    doy = np.array([d.timetuple().tm_yday - 1 for d in dates])
    deg, rows = z["deg"], z["rows"]
    T, _, P, M = z["err"].shape
    L, V = z["err_q"].shape[1:]
    train = np.array([d.year in a.train for d in dates])
    test = np.array([d.year == a.year for d in dates])
    # targets: the errors at the four hours and the vapour's after 24 h, without what repeats every year
    y = z["err"].reshape(T, 4 * P, M)
    yq = np.concatenate([(z["err_q"][i:i + 64].reshape(-1, V) @ z["fwd"]).reshape(-1, L, M).astype(np.float32) for i in range(0, T, 64)])
    del z["err_q"]
    S = season(doy).astype(np.float64)
    Cy = df.yearly(y, S, train)
    df.yearly(yq, S, train)
    size = np.sqrt(np.einsum("tpm,tpm->tp", y, y)[train].astype(np.float64).mean(0))  # [4P]: every row and hour in its own units
    size_q = np.sqrt(np.einsum("tlm,tlm->tl", yq, yq)[train].astype(np.float64).mean(0))
    wt = np.ones(4 * P)
    r = rows["lnps"][0]
    wt[[k * P + r for k in range(4)]] = a.lnps_weight
    R = DayResponse(os.path.join(ROOT, a.response), z["inv"])
    winds = [np.load(os.path.join(ROOT, a.collection, f"flow_{k}.npy"), mmap_mode="r") for k in ("corners", "weights")] if R.moving else None
    on = torch.tensor(deg > 0, dtype=torch.float32)
    xyz, _ = sphere(V)
    to_modes = torch.tensor(grid_to_cells(lat, lon, xyz).T @ z["fwd"], dtype=torch.float32)  # [H·W, M]
    X, keep = inputs(a, dates, train, st)
    g, ang = fixed_channels(st["land_sea_mask"], st["geopotential_at_surface"] / 9.81e3, st["lat"], len(st["lon"])), season(doy)[:, 1:]
    cin = X.shape[1] + 6
    print(f"{int(train.sum())} days fitted, {int(test.sum())} read; {cin} channels ({a.sets})", flush=True)
    fixed = torch.tensor(g)[None]
    te = np.where(test)[0]
    v, vq = y[te], yq[te]  # what the unseen year is scored on
    y *= (np.sqrt(wt) / size)[None, :, None].astype(np.float32)
    Yt = torch.from_numpy(y)
    Qt = torch.tensor(yq / size_q[None, :, None], dtype=torch.float32)
    szt = torch.tensor(np.sqrt(wt) / size, dtype=torch.float32)[None, :, None]
    area = float((z["fwd"].sum(0, dtype=np.float64) ** 2).sum())  # of the sphere [m²], which the modes are normalised with: a map of rms 1 has coefficients of norm √area
    amp = torch.tensor(np.sqrt((R.amp[:, deg] ** 2).sum(1)), dtype=torch.float32)  # [P]: the push of a row, all degrees
    qamp = torch.tensor(size_q, dtype=torch.float32)
    bamp = torch.tensor(size[:P], dtype=torch.float32)  # the offset in units of the error after 6 h

    def batch(i):
        x = torch.from_numpy(X[i].astype(np.float32))
        n = len(i)
        return torch.cat([x, fixed.expand(n, -1, -1, -1), torch.tensor(ang[i])[:, :, None, None].expand(n, 2, H, W)], 1)

    order, sign = mirror_of(a.sets)
    out_signs = np.concatenate([np.where(np.arange(P) < rows["zeta"][1], -1.0, 1.0)] * 2 + [np.ones(L)])
    mirror = Mirror(sign, out_signs, order) if a.mirror else None

    def answer(net, x, turned=None):
        """The network's maps; ``turned``: asked in the mirrored world (None: the mean of both, if it was fitted so)."""
        if mirror is None or turned is False:
            return net(x)
        y = mirror.back(net(mirror.into(x)))
        return y if turned else 0.5 * (y + net(x))

    def sources(net, i, turned=None):
        """What the network infers in the modes: the source of the Π rows [B, P, M] and of the vapour [B, L, M], per day,
        and the offset of the rows [B, P, M]."""
        o = answer(net, batch(i), turned).flatten(2) @ to_modes
        f, b, q = o.split([P, P, L], 1)
        return f * (amp / area**0.5)[None, :, None] * on, q * (qamp / area**0.5)[None, :, None], b * (bamp / area**0.5)[None, :, None] * on * a.offset

    def flow(i):  # the winds of the days, for a response in the moving frame
        return None if winds is None else (torch.from_numpy(winds[0][i].astype(np.int64)), torch.from_numpy(winds[1][i].astype(np.float32)))

    def loss(net, i, turned=None):
        f, q, b = sources(net, i, turned)
        e = Yt[i] - (R.leaves(f, flow(i)) + b.repeat(1, 4, 1)) * szt
        return e.square().sum(-1).sum(0), (Qt[i] - q / qamp[None, :, None]).square().sum(-1).sum(0)  # [4P], [L]: 1 per day without a network

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = UNet(cin, 2 * P + L, a.width, a.blocks, a.drop)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.decay)
    block = (np.arange(T) // 12) % 8 == 7  # every eighth stretch of 12 days is held out to stop by
    tr, held = np.where(train & ~block)[0], np.where(train & block)[0]
    if a.first:
        tr = tr[: a.first]
    steps = a.epochs * -(-len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.2)
    total = float(wt.sum() + a.q_weight * L)

    def mean_loss(ix):
        with torch.no_grad():
            s = [loss(net, ix[j:j + 32]) for j in range(0, len(ix), 32)]
        e, q = sum(x[0] for x in s) / len(ix), sum(x[1] for x in s) / len(ix)
        return float((e.sum() + a.q_weight * q.sum()) / total)

    best, state, t0 = 1e9, None, time.time()
    for ep in range(a.epochs):
        net.train()
        perm, seen = rng.permutation(tr), 0.0
        for j in range(0, len(perm), a.batch):
            i = perm[j:j + a.batch]
            opt.zero_grad()
            e, q = loss(net, i, bool(rng.integers(2)))
            ls = (e.sum() + a.q_weight * q.sum()) / total / len(i)
            ls.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            seen += float(ls) * len(i)
        net.eval()
        val = mean_loss(held)
        if val < best:
            best, state = val, {n: q.clone() for n, q in net.state_dict().items()}
        if ep % a.say == a.say - 1 or ep == 0:
            print(f"  epoch {ep + 1}: fitted {seen / len(tr):.4f}, held out {val:.4f} (1 = nothing known) ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict(state)
    net.eval()
    name = a.name or a.sets.replace(" ", "")
    torch.save({"state": state, "sets": a.sets, "cin": cin, "cout": 2 * P + L, "width": a.width, "blocks": a.blocks, "keep": keep, "xyz": xyz,
                "amp": amp, "qamp": qamp, "bamp": bamp * a.offset, "rows": rows, "mirror": a.mirror, "out_signs": out_signs, "lat": lat, "lon": lon, "land": st["land_sea_mask"], "height": st["geopotential_at_surface"] / 9.81e3,
                "collection": a.collection, "response": a.response, "train": a.train}, os.path.join(out, f"{name}.pt"))
    # scored on the unseen year
    with torch.no_grad():
        got = [sources(net, te[j:j + 32]) for j in range(0, len(te), 32)]
        pe = torch.cat([R.forward(f, flow(te[32 * k:32 * k + 32])) + b.repeat(1, 4, 1) for k, (f, _, b) in enumerate(got)]).numpy()
        pq = torch.cat([q for _, q, _ in got]).numpy()
    np.savez_compressed(os.path.join(out, f"{name}_{a.year}.npz"), source=torch.cat([f for f, _, _ in got]).numpy().astype(np.float32), source_q=pq.astype(np.float32),
                        offset=torch.cat([b for _, _, b in got]).numpy().astype(np.float32),
                        dates=np.array([dates[i].isoformat() for i in te]), inv=z["inv"].astype(np.float32))
    result = {"sets": a.sets, "collection": a.collection, "train": a.train, "year": a.year, "days": [len(tr), len(held), len(te)], "held": best}
    five = lambda x: np.concatenate([x.reshape(len(x), 4, P, M), x.reshape(len(x), 4, P, M).mean(1, keepdims=True)], 1)  # noqa: E731
    E, A = five(v - pe).astype(np.float64), five(v).astype(np.float64)
    print("share of the error (without its yearly part) removed on " + str(a.year) + ": after 6 h / 24 h / of the mean of the day")
    shares = {}
    for g_, (r0, r1) in rows.items():
        for part, q in ([("", np.arange(r0, r1))] if r1 - r0 == 1 else zip((" top", " mid", " low"), np.array_split(np.arange(r0, r1), 3))):
            cells = []
            for bn, (lo, hi) in [*BANDS.items(), ("all", (1, 30))]:
                s = (deg >= lo) & (deg <= hi)
                e = (E[:, :, q][..., s] ** 2).sum((0, 3)) / (A[:, :, q] ** 2).sum((0, 3))
                t = (A[:, :, q][..., s] ** 2).sum((0, 3)) / (A[:, :, q] ** 2).sum((0, 3))
                sh = 1 - e.sum(1) / t.sum(1)
                shares[f"{g_}{part} {bn}"] = [float(sh[0]), float(sh[3]), float(sh[4])]
                cells.append(f"{bn} {sh[0]:+.2f} {sh[3]:+.2f} {sh[4]:+.2f}")
            print(f"  {g_ + part:9s} " + " | ".join(cells))
    sq = 1 - ((vq - pq) ** 2).sum((0, 2)) / (vq**2).sum((0, 2))
    print("  vapour, 24 h, by level: " + " ".join(f"{x:+.2f}" for x in sq))
    result["shares"], result["vapour"] = shares, sq.tolist()
    lev = np.array([int(x) for x in st["levels"]], float)
    t0_, t1_ = rows["temp"]
    edge = np.concatenate([[lev[0] / 2], 0.5 * (lev[1:] + lev[:-1]), [1000.0]]) / 1000.0
    lnw = np.array([max(0.0, np.log(max(edge[k + 1], 0.5)) - np.log(max(edge[k], 0.5))) for k in range(len(lev))])
    lnw = np.broadcast_to(lnw, (len(lev),))

    def rms(m):  # rmse of the mean of the day of z500 (hydrostatic from the rows) and T850, on the mesh
        c = m @ z["inv"]
        z5 = RD * (np.einsum("tkv,k->tv", c[:, t0_:t1_], lnw) + 258.0 * c[:, r])
        return [float(np.sqrt((z5**2).mean())), float(np.sqrt((c[:, t0_ + [int(x) for x in lev].index(850)] ** 2).mean()))]

    raw = five(v + np.tensordot(S[te], Cy, 1))[:, 4]
    result["mean of the day, z500 and t850 of the rows"] = {"whole": rms(raw), "without the yearly part": rms(A[:, 4]), "and the network": rms(E[:, 4])}
    print("  rmse of the mean of the day, z500 (m²/s²) / T850 (K), from the rows: " + "  ".join(
        f"{k} {x[0]:.1f} / {x[1]:.3f}" for k, x in result["mean of the day, z500 and t850 of the rows"].items()), flush=True)
    json.dump(result, open(os.path.join(out, f"{name}_{a.year}.json"), "w"), indent=1)


def cells_to_grid(xyz, faces, lat, lon):
    """Barycentric weights [lat · lon, V] from the mesh's cells to the grid's points."""
    la, lo = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    p = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    inv = np.linalg.inv(xyz[faces].transpose(0, 2, 1))  # p = Σ b_i x_i  →  b = X⁻¹ p
    out = np.zeros((len(p), len(xyz)))
    for i, q in enumerate(p):
        b = inv @ q
        f = int(np.argmax(b.min(1)))
        out[i, faces[f]] = np.clip(b[f], 0, None) / np.clip(b[f], 0, None).sum()
    return out


def sphere(V):
    from ncore.manifold import SphereMesh
    mesh = SphereMesh.icosahedral(int(round(np.log((V - 2) / 10) / np.log(4))))
    return np.stack([np.cos(mesh.lat) * np.cos(mesh.lon), np.cos(mesh.lat) * np.sin(mesh.lon), np.sin(mesh.lat)], -1), np.asarray(mesh.faces)


def arrival_channels(a, dates, train, lat, lon):
    """The core's own forecast of the day's end, the 27 rows on the grid in units of their size [T, 27, lat, lon]: the
    next day's start less the error after 24 h (days whose next one is not in the collection: zeros)."""
    z = df.load(a.collection, ("err", "start"), handed=True)
    at = {dt.date.fromisoformat(str(d)): i for i, d in enumerate(z["dates"])}
    xyz, faces = sphere(z["inv"].shape[1])
    to_grid = (z["inv"] @ cells_to_grid(xyz, faces, lat, lon).T).astype(np.float32)  # [M, lat · lon]
    out = np.zeros((len(dates), z["err"].shape[2], len(lat), len(lon)), np.float32)
    for k, d in enumerate(dates):
        i, n = at.get(d, -1), at.get(d + dt.timedelta(days=1), -1)
        if i >= 0 and n >= 0:
            out[k] = ((z["start"][n, 0] - z["err"][i, 3]) @ to_grid).reshape(-1, len(lat), len(lon))
    return out / np.sqrt((out[train] ** 2).mean((0, 2, 3), keepdims=True))


def mirror_of(sets, rows=27):
    """(order, signs) of the channels of ``sets`` in the mirrored world (``Mirror``): there a high of vorticity is a low.
    ``rows``: those of the sets that are rows of the mesh (vorticity of 13 layers first)."""
    order, sign, n = [], [], 0
    for s in (s.strip().partition("-")[0] for s in sets.split("+")):
        if s == "start":
            g = start_signs()
            o = np.arange(len(g))
        elif s in ("arrival", "last", "force"):
            g = np.where(np.arange(rows) < 13, -1.0, 1.0)
            o = np.arange(rows)
        else:
            kept = SETS["board" if s == "evening" else s]  # the evening's own pairs (``day_operator.py``) have the board's kinds
            o, g = [], []
            for r in range(6):
                spin = r < 3  # the vorticity rows
                for k in kept:
                    to = {"high": "low", "low": "high"}.get(k, k) if spin else k
                    o.append(r * len(kept) + kept.index(to))
                    g.append({"owner": -1.0 if spin else 1.0, "east": -1.0 if spin else 1.0, "north": 1.0 if spin else -1.0}.get(k, 1.0))
        order.append(np.asarray(o) + n)
        sign.append(np.asarray(g))
        n += len(o)
    return np.concatenate(order), np.concatenate(sign)


def inputs(a, dates, train, st):
    """The channels of ``--sets`` [T, C, lat, lon] and what is needed to make them again in the core."""
    X, keep = [], {}
    for s in (s.strip() for s in a.sets.split("+")):
        name, _, h = s.partition("-")
        if name == "start":
            x, keep[s] = start_set(a, dates, train, st)
        elif name == "arrival":
            x = arrival_channels(a, dates, train, st["lat"].astype(float), st["lon"].astype(float))
        elif name in SETS:
            x = board_channels(a, dates, int(h or 0), SETS[name])
            m, sd = x[train].mean((0, 2, 3), keepdims=True), x[train].std((0, 2, 3), keepdims=True)
            if a.mirror:  # one unit for a channel and what it is in the mirrored world
                o, g_ = mirror_of(s)
                m, sd = 0.5 * (m + m[:, o] * g_[None, :, None, None]), np.sqrt(0.5 * (sd**2 + sd[:, o] ** 2))
            x = (x - m) / sd
            keep[s] = {"mean": m[0, :, 0, 0], "sd": sd[0, :, 0, 0]}
        else:
            raise SystemExit(f"unknown set {s!r}")
        X.append(x.astype(np.float16))
    return np.concatenate(X, 1) if len(X) > 1 else X[0], keep


def auc(score, event, weight):
    """Area under the curve: how often a higher score goes to a case with the event than to one without."""
    o = np.argsort(score, kind="stable")
    e, q = event[o].astype(np.float64), weight[o]
    neg = np.cumsum(q * (1 - e))
    return float((q * e * neg).sum() / ((q * e).sum() * neg[-1]))


def dynamics(a):
    """How the combination of the pairs changes in a day: the board (the depth of the deepest high and low per cell, 6
    rows) after ``--ahead`` hours from what is known at the start. Scored on the unseen year against what every place
    has at that season, against the board that stays as it is, and by how well it says in which cells a deep pair
    (deepest fifth) will be new, and in which one will be gone."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    st = np.load(os.path.join(ROOT, a.starts, "static.npz"))
    first, last = dt.date(min(a.train), 1, 2), dt.date(a.year, 12, 29)
    dates = [d for d in (first + dt.timedelta(days=i) for i in range((last - first).days + 1)) if d.year in (*a.train, a.year)]
    doy = np.array([d.timetuple().tm_yday - 1 for d in dates])
    train, test = np.array([d.year in a.train for d in dates]), np.array([d.year == a.year for d in dates])
    kept = ("high", "low")
    Y = np.stack([board_channels(a, dates, -h, kept) for h in a.ahead], 1)  # [T, leads, 12, lat, lon]
    now = board_channels(a, dates, 0, kept)
    w = np.cos(np.deg2rad(st["lat"])).astype(np.float32)[:, None] * np.ones((1, len(st["lon"])), np.float32)
    clim = seasonal_fit(Y[train], doy[train])
    base = np.tensordot(season(doy), clim, 1)
    an = Y - base
    cn = seasonal_fit(now[train], doy[train])
    now_an = now - np.tensordot(season(doy), cn, 1)
    sd = np.sqrt((an[train] ** 2 * w).mean((0, 3, 4)) / w.mean())  # [leads, 12]
    X, _ = inputs(a, dates, train, st)
    g, ang = fixed_channels(st["land_sea_mask"], st["geopotential_at_surface"] / 9.81e3, st["lat"], len(st["lon"])), season(doy)[:, 1:]
    H, W = w.shape
    cin, K = X.shape[1] + 6, len(a.ahead) * 12
    Yt = torch.tensor((an / sd[None, :, :, None, None]).reshape(len(dates), K, H, W))
    wt = torch.tensor(w / w.mean())
    fixed = torch.tensor(g)[None]

    def batch(i):
        n = len(i)
        return torch.cat([torch.from_numpy(X[i].astype(np.float32)), fixed.expand(n, -1, -1, -1), torch.tensor(ang[i])[:, :, None, None].expand(n, 2, H, W)], 1)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = UNet(cin, K, a.width, a.blocks, a.drop)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.decay)
    block = (np.arange(len(dates)) // 12) % 8 == 7
    tr, held = np.where(train & ~block)[0], np.where(train & block)[0]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * -(-len(tr) // a.batch), pct_start=0.2)
    best, state, t0 = 1e9, None, time.time()
    for ep in range(a.epochs):
        net.train()
        perm, seen = rng.permutation(tr), 0.0
        for j in range(0, len(perm), a.batch):
            i = perm[j:j + a.batch]
            opt.zero_grad()
            ls = ((net(batch(i)) - Yt[i]).square() * wt).mean()
            ls.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            seen += float(ls.detach()) * len(i)
        net.eval()
        with torch.no_grad():
            val = float(sum(((net(batch(held[j:j + 32])) - Yt[held[j:j + 32]]).square() * wt).mean() * len(held[j:j + 32]) for j in range(0, len(held), 32)) / len(held))
        if val < best:
            best, state = val, {n: q.clone() for n, q in net.state_dict().items()}
        if ep % a.say == a.say - 1 or ep == 0:
            print(f"  epoch {ep + 1}: fitted {seen / len(tr):.4f}, held out {val:.4f} (1 = the season's mean of the place) ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict(state)
    net.eval()
    te = np.where(test)[0]
    with torch.no_grad():
        P = torch.cat([net(batch(te[j:j + 32])) for j in range(0, len(te), 32)]).numpy().reshape(len(te), len(a.ahead), 12, H, W) * sd[None, :, :, None, None]
    name = a.name or "dyn_" + a.sets.replace(" ", "")
    torch.save({"state": state, "sets": a.sets, "ahead": a.ahead, "width": a.width, "blocks": a.blocks, "cin": cin}, os.path.join(out, f"{name}.pt"))
    names = [f"{r} {k}" for r in ("vo250", "vo500", "vo850", "t250", "t500", "t850") for k in kept]

    result = {"sets": a.sets, "ahead": a.ahead, "year": a.year, "held": best, "rows": names, "skill": {}, "auc new": {}, "auc gone": {}}
    ww = np.broadcast_to(w, (len(te), H, W)).ravel()
    print(f"the board {a.ahead} h on, {a.year} ({len(te)} days): share of its variance about the season's mean of the place explained by the board as it is "
          "(best factor) / the network | area under the curve for cells whose deep pair will be new, will be gone: as the season has it / the network")
    for l, h in enumerate(a.ahead):
        for k, n in enumerate(names):
            v = lambda x: float((x**2 * w).mean())  # noqa: E731
            rho = float((an[train][:, l, k] * now_an[train][:, k] * w).mean() / (now_an[train][:, k] ** 2 * w).mean())
            t, p0 = an[te][:, l, k], now_an[te][:, k]
            sk = [1 - v(t - rho * p0) / v(t), 1 - v(t - P[:, l, k]) / v(t)]
            cut = np.quantile(now[train][:, k][now[train][:, k] > 0], 0.8)
            was, will = (now[te][:, k] >= cut).ravel(), (Y[te][:, l, k] >= cut).ravel()
            fc, cl = (base[te][:, l, k] + P[:, l, k]).ravel(), base[te][:, l, k].ravel()
            born = [auc(x[~was], will[~was], ww[~was]) for x in (cl, fc)]
            gone = [auc(-x[was], ~will[was], ww[was]) for x in (cl, fc)]
            result["skill"][f"{n} +{h}"], result["auc new"][f"{n} +{h}"], result["auc gone"][f"{n} +{h}"] = sk, born, gone
            print(f"  +{h:2d} h {n:11s} {sk[0]:+.3f} / {sk[1]:+.3f} | new {born[0]:.3f} / {born[1]:.3f}  gone {gone[0]:.3f} / {gone[1]:.3f}")
    json.dump(result, open(os.path.join(out, f"{name}_{a.year}.json"), "w"), indent=1)


def predict(a):
    """What the fitted network ``--name`` infers for every day of the collection, through the module the core runs: the
    source and the offset on the modes, <name>_all.npy [T, 2P, M] in the order of the collection's days."""
    from types import SimpleNamespace

    import torch
    from ncore.stochastic.panel import DayPanel
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    z = df.load(a.collection, ())
    P, t = z["rows"]["lnps"][1], lambda x: torch.as_tensor(np.asarray(x)).float()  # noqa: E731
    pi = SimpleNamespace(P=P, deg=torch.as_tensor(z["deg"]), inv=t(z["inv"]), fwd=t(z["fwd"]))
    net = DayPanel(pi, os.path.join(ROOT, a.out_dir, f"{a.name}.pt"), z["levels"])
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    doy = np.array([d.timetuple().tm_yday - 1 for d in dates])
    maps = {(y, v): np.load(os.path.join(ROOT, a.starts, str(y), f"{v}.npy"), mmap_mode="r") for y in sorted({d.year for d in dates}) for v in ("u", "v", "t", "q", "z", "sp")}
    out = np.lib.format.open_memmap(os.path.join(ROOT, a.out_dir, f"{a.name}_all.npy"), "w+", np.float32, (len(dates), 2 * P, len(z["deg"])))
    for i in np.array_split(np.arange(len(dates)), -(-len(dates) // 32)):
        x = {v: t(np.stack([maps[dates[k].year, v][doy[k]] for k in i])) for v in ("u", "v", "t", "q", "z", "sp")}
        f, _, b = net(x, torch.tensor(doy[i]))
        out[i] = (torch.cat([f, b], 1) @ pi.fwd).numpy()
    out.flush()
    print(f"{len(dates)} days → {a.out_dir}/{a.name}_all.npy", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "predict", "dynamics"])
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--response", default="runs/topo/frame/it0/response_moving.npz")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--sets", default="start")
    ap.add_argument("--name", default="")
    ap.add_argument("--out-dir", default="runs/topo/day_net")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--decay", type=float, default=0.03)
    ap.add_argument("--first", type=int, default=0, help="fit on the first N days only (how the skill grows with the data)")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false", help="do not use the mirrored world (hemispheres exchanged)")
    ap.add_argument("--offset", type=float, default=1.0, help="0: a source alone")
    ap.add_argument("--lnps-weight", type=float, default=4.0)
    ap.add_argument("--q-weight", type=float, default=1.0)
    ap.add_argument("--say", type=int, default=3)
    ap.add_argument("--ahead", type=int, nargs="+", default=[6, 24], help="dynamics: hours")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"fit": fit, "predict": predict, "dynamics": dynamics}[a.mode](a)


if __name__ == "__main__":
    main()
