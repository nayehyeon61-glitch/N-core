"""Fit and test the operator of the day (ncore/stochastic/day_operator.py, design.md §65.32): conditional flow matching of
what is created at the end of a day and in its mean, ŵ, and of the board z′ of the refined field's pairs when the day is over.

    ŵ    ``day_end.py creation --keep``: what the annihilation and panel 1's mean leave of every day in units of the size that
         panel 1 gives it (2 × 27 rows in the modes: the state the next day sets out from, and the mean of the day)
    z′   ``refined_board.py`` at the day's end: depth (ln(1 + d)) of the deepest high and low per cell, 6 rows, about the
         season's mean of the place
    c    ``--sets``: start, arrival (the state the day arrives at), last (what the day before needed), pairs (the board of the
         refined field at the start), pairs-24 (a day earlier), evening (the pairs that the state the day arrives at has itself,
         read as a smooth field), force (yesterday's ŵ)

The four years 2013–2016 are the training unit; 2017 is unseen. The parts are drawn one after the other (large scales of ŵ,
board, small scales), so every part has its own time in the fit and its own loss, relative to a velocity of zero, which is
the best one for a Gaussian with nothing known (a share ρ² of it known beforehand brings it to √(1 − ρ²)); how much less it is
with other parts given is what those say about it: with the board given, how far the topology of the day's end settles what
is created. Every set of conditions is withheld (zeros) from a share ``--forget`` of the days, so that one network also tells
what each of them is worth: its loss without it.

``trust`` (also the last thing a fit does) measures on the days held out how far the velocities can be followed: a factor in 0 … 1
per row and degree of the force and per row of the board. A velocity that is noise on days the fit has not seen would only
shake the draws, and the members' creation is better left as the Gaussian one where nothing has been learned.

``test`` scores the drawn distributions on days of the unseen year: ``--members`` draws, times panel 1's size, against what the
days really left, beside the Gaussian creation with its memory (fair CRPS of the fields by row and band of degrees, and the
variance of the draws over that of the truth, which keeps the forecast on ERA5's attractor or not); whether the draws know
where much is created and where little (the correlation in place of the members' variance with the squared truth, the mean of
every place removed); and the board they give, against the season's and against the board as it was, and whether it says in
which cells a deep pair will be new and in which one will be gone. ``--without pairs``: the same draws with the refined
field's pairs withheld.

    python scripts/topo/day_operator.py fit  --force runs/topo/frame/it0/force_c1.npy --sets "start + arrival + last + pairs" --name o1
    python scripts/topo/day_operator.py test --name o1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_end as de  # noqa: E402
import day_frame as df  # noqa: E402
import day_net as dn  # noqa: E402
from ncore.stochastic.day_operator import ORDER, STAGES, DayFlow, carry, path  # noqa: E402
from ncore.stochastic.panel import Mirror, fixed_channels, grid_to_cells, season  # noqa: E402
from ncore.stochastic.response import projection  # noqa: E402

ROOT = df.ROOT
BANDS = dn.BANDS


def turned_modes(to_grid, to_modes, deg, n_lat):
    """The turning over in latitude as an orthogonal matrix within every degree: c ↦ c @ m."""
    M = len(deg)
    grid = to_grid.reshape(M, n_lat, -1)[:, ::-1].reshape(M, -1) @ to_modes
    m = np.zeros((M, M))
    for n in range(int(deg.max()) + 1):
        s = np.where(deg == n)[0]
        u, _, v = np.linalg.svd(grid[np.ix_(s, s)])
        m[np.ix_(s, s)] = u @ v
    return m


def evening(a, x, size, basis, dates, train, st):
    """The set ``evening``: highs, lows and basins of the state the day arrives at (``refined.CoarsePairs``), and what is needed to
    make them again in the core. ``x``, ``size``: the channels of ``arrival`` and their units. Kept beside the collection."""
    import torch
    from ncore.stochastic.refined import LEVELS, CoarsePairs
    rows, lev = json.loads(str(basis["rows"])), [int(p) for p in basis["levels"]]
    k = {"rows": [rows[v][0] + lev.index(p) for v in ("zeta", "temp") for p in LEVELS], "scale": np.repeat(np.float32([1e5, 1.0]), len(LEVELS)),
         "unit": np.load(os.path.join(ROOT, a.board, "reference.npz"))["sd"], **{v: np.load(os.path.join(ROOT, a.fine, "static.npz"))[v].astype(float) for v in ("lat", "lon")}}
    path, days = os.path.join(ROOT, os.path.dirname(a.force), "evening.npz"), [d.isoformat() for d in dates]
    if os.path.exists(path) and list((z := np.load(path))["dates"]) == days:
        y = z["pairs"]
    else:
        make = CoarsePairs(st["lat"].astype(float), st["lon"].astype(float), k["lat"], k["lon"], k["unit"])
        to = (size[k["rows"]] * k["scale"])[None, :, None, None]
        y = np.concatenate([make(torch.tensor(x[i][:, k["rows"]].astype(np.float32) * to)).numpy() for i in np.array_split(np.arange(len(x)), -(-len(x) // 8))]).astype(np.float16)
        np.savez(path + ".tmp.npz", pairs=y, dates=days)
        os.replace(path + ".tmp.npz", path)
    y = y.astype(np.float32)
    o, g = dn.mirror_of("evening")
    m, sd = y[train].mean((0, 2, 3)), y[train].std((0, 2, 3))
    k["mean"], k["sd"] = 0.5 * (m + m[o] * g).astype(np.float32), np.sqrt(0.5 * (sd**2 + sd[o] ** 2))  # as in ``day_net.inputs``
    return ((y - k["mean"][None, :, None, None]) / k["sd"][None, :, None, None]).astype(np.float16), k


def conditions(a, sets, f, dates, ok, train, st):
    """[T, C, lat, lon] of ``sets`` in their order, what is needed to make them again in the core, and the channels of each."""
    C, keep = [np.zeros((len(dates), 0, len(st["lat"]), len(st["lon"])), np.float16)], {}
    if {"start", "arrival", "last", "evening"} & set(sets):
        q = SimpleNamespace(collection=os.path.dirname(a.force), starts=a.starts, left=str(f["left"]), train=a.train)
        D = de.Days(q)
        P = D.P
        x, k = de.channels(q, D)
        n = x.shape[1] - 2 * P
        x = {"start": x[ok, :n], "arrival": x[ok, n:n + P], "last": x[ok, n + P:]}
        if "evening" in sets:
            basis = np.load(os.path.join(df.parts(os.path.dirname(a.force))[0], "basis.npz"), allow_pickle=True)
            x["evening"], keep["evening"] = evening(a, x["arrival"], k["arrival"], basis, dates, train, st)
        keep.update({s: k[s] for s in k["limit"] if s in sets})
        keep["limit"] = {s: v for s, v in k["limit"].items() if s in sets}
    for s in sets:
        if s in ("start", "arrival", "last", "evening"):
            C.append(x.pop(s))
        else:
            c, k = dn.inputs(SimpleNamespace(**{**vars(a), "sets": s}), dates, train, st)
            C.append(c)
            keep.update(k)
    end = np.cumsum([c.shape[1] for c in C])
    return np.concatenate(C, 1), keep, {s: slice(int(end[k]), int(end[k + 1])) for k, s in enumerate(sets)}


def prepare(a):
    import torch
    from ncore.stochastic.day_operator import Creation
    st = np.load(os.path.join(ROOT, a.starts, "static.npz"))
    lat, lon = st["lat"].astype(float), st["lon"].astype(float)
    f = np.load(os.path.join(ROOT, a.force.replace(".npy", ".npz")), allow_pickle=True)
    g = np.load(os.path.join(ROOT, a.force))
    b = [np.load(os.path.join(p, "basis.npz"), allow_pickle=True) for p in df.parts(os.path.dirname(a.force))]
    all_dates = [dt.date.fromisoformat(str(d)) for x in b for d in x["dates"]][: len(g)]
    order = {d: i for i, d in enumerate(all_dates)}
    # a day needs a yesterday (its force) and a tomorrow (the board at its end)
    ok = [i for i, d in enumerate(all_dates) if d - dt.timedelta(days=1) in order and d + dt.timedelta(days=1) <= dt.date(max(a.train + [a.year]), 12, 31)]
    dates = [all_dates[i] for i in ok]
    deg, S, rows, half = f["deg"], f["S"], json.loads(str(b[0]["rows"])), g.shape[1] // 2
    if half > rows["lnps"][1]:
        rows["q"] = [rows["lnps"][1], half]
    area = float(f["inv"][deg == 0].astype(np.float64).mean() ** -2)  # of the sphere [m²]: the modes are normalised with it
    sd = np.sqrt((g[ok][:, :, deg > 0].astype(np.float64) ** 2).sum(-1).mean(0) / area)  # [P]: rms on the sphere
    size = np.stack([(g[ok][:, :, (deg >= lo) & (deg <= hi)].astype(np.float64) ** 2).sum(-1).mean(0) for lo, hi in STAGES])  # [parts, P]
    xyz, faces = dn.sphere(f["inv"].shape[1])
    to_grid = f["inv"] @ dn.cells_to_grid(xyz, faces, lat, lon).T
    to_modes = grid_to_cells(lat, lon, xyz).T @ projection(f["inv"])
    train, test = np.array([d.year in a.train for d in dates]), np.array([d.year == a.year for d in dates])
    doy = np.array([d.timetuple().tm_yday - 1 for d in dates])
    sets = [x.strip() for x in a.sets.split("+") if x.strip()]
    C, keep, at = conditions(a, [s for s in sets if s != "force"], f, dates, ok, train, st)
    z1 = dn.board_channels(a, dates, -24, ("high", "low"))
    clim = dn.seasonal_fit(z1[train], doy[train])
    z1 = z1 - np.tensordot(season(doy), clim, 1)
    w = np.cos(np.deg2rad(lat)).astype(np.float32)[:, None] * np.ones((1, len(lon)), np.float32)
    zsd = np.sqrt((z1[train] ** 2 * w).mean((0, 2, 3)) / w.mean())
    zsd = np.sqrt(0.5 * (zsd**2 + zsd[dn.mirror_of("pairs")[0]] ** 2))  # one unit for a kind of pair and what it is in the mirrored world
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    fixed = fixed_channels(st["land_sea_mask"], st["geopotential_at_surface"] / 9.81e3, lat, len(lon))
    return {"dates": dates, "g": g[ok], "before": g[[order[d - dt.timedelta(days=1)] for d in dates]] if "force" in sets else None,
            "z": z1 / zsd[None, :, None, None], "zsd": zsd, "zclim": clim, "C": C, "at": at, "keep": keep, "ang": season(doy)[:, 1:], "fixed": t(fixed)[None],
            "size": t(size), "train": train, "test": test, "deg": deg, "creation": Creation.of(f), "row_rms": sd, "to_grid": t(to_grid), "to_modes": t(to_modes), "w": t(w / w.mean()),
            "cond sets": "+".join(s for s in sets if s != "force"), "rows": rows, "f": f, "days": np.array(ok), "turn": t(turned_modes(to_grid, to_modes, deg, len(lat))), "lat": lat, "lon": lon, "inv": f["inv"], "S": S, "land": st["land_sea_mask"], "height": st["geopotential_at_surface"] / 9.81e3}


def conditions_of(D, i):
    """[n, conditions, lat, lon] of the days ``i``, as the flow reads them."""
    import torch
    n, (H, W) = len(i), D["z"].shape[2:]
    x = [torch.from_numpy(D["C"][i].astype(np.float32)), D["fixed"].expand(n, -1, -1, -1), torch.tensor(D["ang"][i])[:, :, None, None].expand(n, 2, H, W)]
    if D["before"] is not None:
        rms = torch.tensor(D["row_rms"], dtype=torch.float32)[None, :, None]
        x.append(((torch.tensor(D["before"][i]) @ D["to_grid"]) / rms).view(n, -1, H, W))
    return torch.cat(x, 1)


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    asked = a.sets
    D = prepare(a)
    P, M = D["g"].shape[1:]
    K, H, W = D["z"].shape[1:]
    deg = torch.tensor(D["deg"])
    n_c = D["C"].shape[1] + 6 + (P if D["before"] is not None else 0)
    torch.manual_seed(a.seed)
    flow = DayFlow(D["to_grid"], D["to_modes"], deg, D["row_rms"], K, n_c, (H, W), a.width, a.blocks, a.drop)
    turn = D["turn"]
    row_signs = np.tile(dn.mirror_of("force", P // 2)[1], 2)
    force_signs = torch.tensor(row_signs, dtype=torch.float32)[None, :, None]
    board_order = torch.as_tensor(dn.mirror_of("pairs")[0])
    n_before = P if D["before"] is not None else 0
    order, sign = dn.mirror_of(D["cond sets"], P // 2) if D["cond sets"] else (np.arange(0), np.zeros(0))
    order, sign = np.concatenate([order, len(order) + np.arange(n_before)]), np.concatenate([sign, row_signs[:n_before]])

    def turned(gt, zt, vg, vz, c):
        """The same step of the flow in the world with its hemispheres exchanged (``panel.Mirror``)."""
        # the conditions come as (sets, land, height, sin φ, cos φ, season, yesterday's force): the force to the front
        k = c.shape[1] - n_before
        x = torch.cat([c[:, : k - 6], c[:, k:], c[:, k - 6:k]], 1)
        x = Mirror(sign, np.ones(1), order).into(x)
        n = x.shape[1] - 6
        c = torch.cat([x[:, : n - n_before], x[:, n:], x[:, n - n_before:n]], 1)
        return (gt * force_signs) @ turn, zt[:, board_order].flip(-2), (vg * force_signs) @ turn, vz[:, board_order].flip(-2), c

    def base(n, gen=None):
        return D["creation"](torch.randn(n, P, M, generator=gen)), torch.randn(n, K, H, W, generator=gen)

    on = (deg > 0).float()

    parts, names = flow.parts, ("large scales", "small scales", "board")

    def loss(i, gen=None, t=None, mirrored=False, without=None):
        """Two times [n, parts]: the error of the velocity of every part, in units of what a velocity of zero costs a Gaussian
        of its size (rows alike), and that of a velocity of zero on these very days, which may have been larger or smaller ones;
        a part that is given (time 1) costs nothing. ``without``: the sets of conditions that are withheld (default: each from
        ``--forget`` of the days)."""
        n = len(i)
        if t is None:  # every part at a time of its own, a sixth of them not begun and a sixth of them given
            t = (1.5 * torch.rand(n, parts, generator=gen) - 0.25).clamp(0, 1)
        tg, tz = flow.spread(t)
        g0, z0 = base(n, gen)
        gt, vg = path(g0, torch.tensor(D["g"][i]) * on, tg)
        zt, vz = path(z0, torch.tensor(D["z"][i]), tz)
        c = conditions_of(D, i)
        for k, s in D["at"].items():
            c[:, s] *= (torch.rand(n, generator=gen) >= a.forget)[:, None, None, None] if without is None else float(k not in without)
        if mirrored:
            gt, zt, vg, vz, c = turned(gt, zt, vg, vz, c)
        pg, pz = flow(gt, zt, t, c)

        def cost(g, z):
            e = [(g[..., s].square().sum(-1) / D["size"][k]).mean(1) for k, s in enumerate(flow.at)]
            return torch.stack([*e, (z.square() * D["w"]).mean((1, 2, 3))], 1) * (t < 1) / (math.pi / 2) ** 2

        return cost(pg - vg, pz - vz), cost(vg, vz)

    opt = torch.optim.AdamW(flow.net.parameters(), a.lr, weight_decay=a.decay)
    block = held_out(D)
    tr, held, te = np.where(D["train"] & ~block)[0], np.where(D["train"] & block)[0], np.where(D["test"])[0]
    steps = a.epochs * -(-len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(a.seed)

    def score(ix, part, given=(), without=()):
        """The loss of a part over that of a velocity of zero on the same days, with the parts ``given`` known, those that are
        neither not begun, and all conditions but ``without``; the same noises and times every time it is asked."""
        flow.eval()
        gen = torch.Generator().manual_seed(1234 + part)
        s = np.zeros(2)
        with torch.no_grad():
            for j in range(0, len(ix), 32):
                i = ix[j:j + 32]
                t = torch.zeros(len(i), parts)
                t[:, list(given)] = 1.0
                t[:, part] = (torch.arange(len(i)) + torch.rand(len(i), generator=gen)) / len(i)
                s += [float(e[:, part].sum()) for e in loss(i, gen, t, without=without)]
        flow.train()
        return s[0] / s[1]

    def as_drawn(ix, without=()):
        """[parts]: every part as it is drawn, those before it in ``ORDER`` given."""
        return np.array([score(ix, k, ORDER[:ORDER.index(k)], without) for k in range(parts)])

    say = lambda v: " ".join(f"{n} {x:.4f}" for n, x in zip(names, v))  # noqa: E731
    weight = torch.tensor([1.0] * len(STAGES) + [a.board_weight])
    t0 = time.time()
    print(f"{len(tr)} days fitted, {len(held)} held out, {len(te)} read; {n_c} conditions ({asked}); 1 = nothing known", flush=True)
    best, state, step = 1e9, None, 0
    kept = {k: q.detach().clone() for k, q in flow.net.state_dict().items()}  # the running mean of the weights: what is scored and kept
    flow.net.to(memory_format=torch.channels_last)
    flow.net.half = True  # half precision, 2.5 × faster; the scores too, all in the same one
    for ep in range(a.epochs):
        perm, seen = rng.permutation(tr), np.zeros((2, parts))
        for j in range(0, len(perm), a.batch):
            i = perm[j:j + a.batch]
            opt.zero_grad()
            e, zero = loss(i, mirrored=a.mirror and bool(rng.integers(2)))
            (e * weight).sum(1).mean().backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(flow.net.parameters(), 1.0)):
                opt.step()
                step += 1
                for k, q in flow.net.state_dict().items():
                    kept[k].lerp_(q, 1 - min(a.ema, step / (step + 9)))
                seen += torch.stack([e.detach().sum(0), zero.sum(0)]).numpy()
            else:  # taken, this step would make every weight NaN
                print(f"  epoch {ep + 1}, step {j // a.batch}: a gradient that is not finite, left out", flush=True)
            sched.step()
        if ep % a.say == a.say - 1 or ep == a.epochs - 1:
            own = {k: q.clone() for k, q in flow.net.state_dict().items()}
            flow.net.load_state_dict(kept)
            v = as_drawn(held)
            m = float(v @ weight.numpy())
            if not math.isfinite(m):
                raise FloatingPointError(f"the fit is lost in epoch {ep + 1}")
            if m < best:
                best, state = m, {k: q.clone() for k, q in flow.state_dict().items()}
            flow.net.load_state_dict(own)
            print(f"  epoch {ep + 1}: fitted {say(seen[0] / seen[1])} | held out, one after the other: {say(v)} ({time.time() - t0:.0f} s)", flush=True)
    flow.load_state_dict(state)
    ck = {"state": flow.state_dict(), "sets": asked, "width": a.width, "blocks": a.blocks, "n_c": n_c, "K": K, "P": P, "row_rms": D["row_rms"], "S": D["S"],
                "zsd": D["zsd"], "zclim": D["zclim"], "keep": D["keep"], "lat": D["lat"], "lon": D["lon"], "force": a.force, "inv": D["inv"], "deg": D["deg"],
                "to_grid": D["to_grid"], "to_modes": D["to_modes"], "land": D["land"], "height": D["height"], "when": "end",
                **{k: D["f"][k] for k in D["f"] if k in ("tie", "lead") or k.startswith("places_")}, "lag1": D["f"]["lag1"],
                "steps": a.steps}
    torch.save(ck, os.path.join(out, f"{a.name}.pt"))
    ck["trust"] = trust(flow, D)
    torch.save(ck, os.path.join(out, f"{a.name}.pt"))
    flow.follow(**ck["trust"])
    v = as_drawn(te)
    result = {"sets": asked, "force": a.force, "train": a.train, "year": a.year, "parts": names, "order": ORDER, "test loss": v.tolist(), "given": {}}
    print(f"{a.year}, unseen, loss of the flow as it is drawn (1 = nothing known): {say(v)}", flush=True)
    for k, given in ((0, ()), (1, ()), (1, (0,)), (1, (2,)), (1, (0, 2)), (2, ()), (2, (0,)), (2, (0, 1))):
        result["given"][f"{names[k]} | {' + '.join(names[g] for g in given)}"] = score(te, k, given)
    print("  with other parts known: " + "; ".join(f"{k} {x:.4f}" for k, x in result["given"].items()), flush=True)
    if a.forget:
        result["without"] = {s: as_drawn(te, (s,)).tolist() for s in D["at"]}
        print("  with one set of conditions withheld: " + "; ".join(f"{s}: {say(x)}" for s, x in result["without"].items()), flush=True)
    json.dump(result, open(os.path.join(out, f"{a.name}.json"), "w"), indent=1)


def held_out(D):
    """The days of the training years that the fit does not see: every eighth block of twelve days."""
    return (np.arange(len(D["dates"])) // 12) % 8 == 7


def products(flow, D, ix, order, draws=1, seed=99):
    """What the velocities v̂ of a flow have to do with the true ones v on the days ``ix``, every part as it is drawn (those before
    it in the ``order`` given): Σ v̂·v, Σ v̂², Σ v² per row and degree of the force [3, P, N + 1] and per row of the board [3, K]."""
    import torch
    deg = torch.tensor(D["deg"])
    P, M = D["g"].shape[1:]
    K, H, W = D["z"].shape[1:]
    gen = torch.Generator().manual_seed(seed)
    force, board = torch.zeros(3, P, int(deg.max()) + 1, dtype=torch.float64), torch.zeros(3, K, dtype=torch.float64)
    for k in [part for _ in range(draws) for part in order]:
        for j in range(0, len(ix), 32):
            i = ix[j:j + 32]
            n = len(i)
            t = torch.zeros(n, flow.parts)
            t[:, list(order[:order.index(k)])] = 1.0
            t[:, k] = (torch.arange(n) + torch.rand(n, generator=gen)) / n
            tg, tz = flow.spread(t)
            g, vg = path(D["creation"](torch.randn(n, P, M, generator=gen)), torch.tensor(D["g"][i]) * (deg > 0), tg)
            z, vz = path(torch.randn(n, K, H, W, generator=gen), torch.tensor(D["z"][i]), tz)
            with torch.no_grad():
                a, b = flow(g, z, t, conditions_of(D, i))
            if k == flow.parts - 1:
                board += torch.stack([(x * y * D["w"]).double().sum((0, 2, 3)) for x, y in ((b, vz), (b, b), (vz, vz))])
            else:
                s = flow.at[k]
                for q, (x, y) in enumerate(((a, vg), (a, a), (vg, vg))):
                    force[q].index_add_(1, deg[s], (x[..., s] * y[..., s]).double().sum(0))
    return force.numpy(), board.numpy()


def trust(flow, D, order=ORDER, draws=2):
    """How far the velocities of a fitted flow are to be followed (``DayFlow.follow``): on the held-out days the factor in 0 … 1
    that brings a·v̂ closest to v, per row and degree (three neighbouring degrees together) and per row of the board. A velocity
    that is only noise on unseen days gets 0 and what it was for stays the Gaussian draw. Prints what is left of the loss."""
    flow.trust = None
    flow.eval()
    order = list(order)
    names = ("large scales", "small scales", "board")

    def left(force, board, f, b):
        """[parts]: the loss with the factors, 1 = a velocity of zero; rows alike, as in the fit."""
        e = []
        for k, s in enumerate(flow.at):
            n = np.unique(D["deg"][s])
            e.append(((force[2] - 2 * f * force[0] + f**2 * force[1])[:, n].sum(1) / force[2][:, n].sum(1)).mean())
        return e + [((board[2] - 2 * b * board[0] + b**2 * board[1]) / board[2]).mean()]

    force, board = products(flow, D, np.where(D["train"] & held_out(D))[0], order, draws)
    f = np.zeros(force.shape[1:])
    for s in flow.at:
        n = np.unique(D["deg"][s])
        pooled = [sum(np.pad(x[:, n], ((0, 0), (1, 1)))[:, j:len(n) + j] for j in range(3)) for x in force[:2]]
        f[:, n] = np.clip(pooled[0] / np.maximum(pooled[1], 1e-30), 0, 1)
    f[:, 0] = 0
    b = np.clip(board[0] / np.maximum(board[1], 1e-30), 0, 1)
    say = lambda e: " ".join(f"{n} {x:.4f}" for n, x in zip(names, e))  # noqa: E731
    print(f"factors on the velocities, from the held-out days: loss {say(left(force, board, 1.0, 1.0))} -> {say(left(force, board, f, b))}")
    for g, q in de.groups(D["rows"]):
        q = np.asarray(q)
        print(f"  {g:9s} " + "   ".join(f"n{lo}-{hi} {f[q][:, lo:hi + 1].mean():.2f}" for lo, hi in BANDS.values()) + "   (the mean of the day "
              + " ".join(f"{f[q + len(f) // 2][:, lo:hi + 1].mean():.2f}" for lo, hi in BANDS.values()) + ")")
    print("  board     " + " ".join(f"{x:.2f}" for x in b), flush=True)
    new = products(flow, D, np.where(D["test"])[0], order)
    print(f"  unseen year: loss {say(left(*new, 1.0, 1.0))} -> {say(left(*new, f, b))}", flush=True)
    return {"force": f, "board": b}


def fair_crps(x, y):
    """Fair CRPS of members x [m, …] against y […]."""
    m = len(x)
    srt = np.sort(x, 0)
    w = (2 * np.arange(1, m + 1) - m - 1).reshape(-1, *[1] * y.ndim)
    return np.abs(x - y).mean(0) - (srt * w).sum(0) / (m * (m - 1))


def fitted(a):
    """A flow that has been fitted, its file and the days."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ck = torch.load(os.path.join(ROOT, a.out_dir, f"{a.name}.pt"), map_location="cpu", weights_only=False)
    a.sets, a.force = ck["sets"], ck["force"]
    D = prepare(a)
    flow = DayFlow(D["to_grid"], D["to_modes"], torch.tensor(D["deg"]), ck["row_rms"], ck["K"], ck["n_c"], D["z"].shape[2:], ck["width"], ck["blocks"])
    flow.load_state_dict(ck["state"], strict=False)
    flow.eval()
    flow.net.to(memory_format=torch.channels_last)
    flow.net.half = True
    if ck.get("trust") is not None:
        flow.follow(**ck["trust"])
    return flow, ck, D


def trusted(a):
    """The factors (``trust``) of a flow that has been fitted, written into its file."""
    import torch
    flow, ck, D = fitted(a)
    ck["trust"] = trust(flow, D, a.order)
    file = os.path.join(ROOT, a.out_dir, f"{a.name}.pt")
    torch.save(ck, file + ".tmp")
    os.replace(file + ".tmp", file)


def test(a):
    import torch
    out = os.path.join(ROOT, a.out_dir)
    flow, ck, D = fitted(a)
    f, Q, K, (H, W) = D["f"], int(ck["P"]), ck["K"], D["z"].shape[2:]
    P = Q // 2
    deg = torch.tensor(D["deg"])
    M, N = len(deg), int(deg.max())
    for s in a.without:
        D["C"][:, D["at"][s]] = 0
    z = df.load(os.path.dirname(a.force), ())
    rows = D["rows"]
    inv, fwd = torch.tensor(z["inv"], dtype=torch.float32), torch.tensor(z["fwd"], dtype=torch.float32)
    lag = torch.tensor(np.repeat(f["lag1"], P, 0), dtype=torch.float32)[:, deg]
    panel, W_ = str(f["panel"]), None
    if panel:  # its size in every cell, by which the draws are multiplied
        lnvar = np.load(os.path.join(ROOT, a.panel_dir, f"{panel}_lnvar.npy"), mmap_mode="r")
        W_ = grid_to_cells(D["lat"], D["lon"], dn.sphere(inv.shape[1])[0]).astype(np.float32)
    te = np.where(D["test"])[0][:: a.every]
    before = np.load(os.path.join(ROOT, a.force), mmap_mode="r")
    m = a.members
    gen = torch.Generator().manual_seed(a.seed)
    rms = torch.tensor(ck["row_rms"], dtype=torch.float32)[None, :, None]
    names, bands = ("Gaussian", "operator"), [*BANDS.items(), ("all", (1, N))]
    crps, power = np.zeros((2, Q, len(bands))), np.zeros((3, Q, len(bands)))
    var, sq, zs = {k: [] for k in names}, [], []
    t0 = time.time()
    for i in te:
        g0 = D["creation"](torch.randn(m, Q, M, generator=gen))  # independent members: the fair CRPS is not fair to centred ones
        g1 = torch.tensor(np.array(before[D["days"][i] - 1]))  # yesterday's (the days follow one another)
        c = [torch.from_numpy(D["C"][i].astype(np.float32))[None], D["fixed"], torch.tensor(D["ang"][i])[None, :, None, None].expand(1, 2, H, W)]
        if D["before"] is not None:
            c.append(((g1 @ D["to_grid"])[None] / rms).view(1, Q, H, W))
        with torch.no_grad():
            go, zo = carry(flow, g0, torch.randn(m, K, H, W, generator=gen), torch.cat(c, 1).expand(m, -1, -1, -1), a.steps, a.together, a.order)
        size = 1.0
        if panel:
            size = torch.from_numpy(np.exp(0.5 * (np.asarray(lnvar[D["days"][i]], np.float32).reshape(Q, -1) @ W_.T)))
        sized = lambda g: ((g @ inv) * size) @ fwd  # noqa: E731
        true = sized(torch.tensor(D["g"][i]))
        for k, g in enumerate((lag * g1 + (1 - lag**2).sqrt() * g0, go)):
            e = sized(g)
            for b, (_, (lo, hi)) in enumerate(bands):
                s = (deg >= lo) & (deg <= hi)
                X, Y = (e[..., s] @ inv[s]).numpy(), (true[..., s] @ inv[s]).numpy()
                crps[k, :, b] += fair_crps(X, Y).mean(-1) / len(te)
                power[k, :, b] += (e[..., s] ** 2).sum(-1).mean(0).numpy() / len(te)
                if k == 0:
                    power[2, :, b] += (true[..., s] ** 2).sum(-1).numpy() / len(te)
                if b == 2:
                    var[names[k]].append(X[:, :P].var(0, ddof=1).astype(np.float32))
                    if k == 0:
                        sq.append((Y[:P] ** 2).astype(np.float32))
        zs.append(zo.numpy())
    print(f"{len(te)} days of {a.year}, {m} members ({time.time() - t0:.0f} s): fair CRPS of the operator's draws over the Gaussian's (with its memory) | variance of the "
          "draws over the truth's, Gaussian, operator")
    result = {"name": a.name, "sets": ck["sets"], "days": len(te), "members": m, "crps ratio": {}, "variance": {}}
    for w, what in enumerate(de.WHAT):
        for g, q in de.groups(rows):
            q = w * P + np.asarray(q)
            v, u = (crps[1, q] / crps[0, q]).mean(0), (power[:2, q] / power[2, q]).mean(1)
            result["crps ratio"][f"{what} {g}"], result["variance"][f"{what} {g}"] = v.tolist(), u.tolist()
            print(f"  {what:15s} {g:9s} " + "   ".join(f"{b[0]} {x:.3f} | {p0:.2f} {p1:.2f}" for b, x, p0, p1 in zip(bands, v, *u)))
    # where much is made: the members' variance against the squared truth in place, n13–20 at the day's end
    sq = np.stack(sq)
    sq -= sq.mean(0)
    result["place"] = {}
    for k in names:
        v = np.stack(var[k])
        v -= v.mean(0)
        c = (v * sq).sum((0, 2)) / np.sqrt((v**2).sum((0, 2)) * (sq**2).sum((0, 2)))
        result["place"][k] = c.tolist()
        print(f"  correlation of the members' variance with the squared truth, n13–20, day's end, {k}: " + " ".join(f"{r} {c[r0:r1].mean():+.3f}" for r, (r0, r1) in rows.items()))
    # the board at the day's end
    zt = D["z"][te]
    zo = np.stack(zs)  # [days, members, K, H, W]
    now = dn.board_channels(a, [D["dates"][i] for i in te], 0, ("high", "low"))
    doy = np.array([D["dates"][i].timetuple().tm_yday - 1 for i in te])
    nowa = (now - np.tensordot(season(doy), D["zclim"], 1)) / D["zsd"][None, :, None, None]
    w = D["w"].numpy()
    past = D["z"][D["train"]]
    rng = np.random.default_rng(0)
    clim = past[rng.choice(len(past), (len(te), m))]
    score = lambda x: np.stack([(fair_crps(x[i], zt[i]) * w).mean((1, 2)) for i in range(len(te))]).mean(0)  # noqa: E731
    s_op, s_cl = score(zo), score(clim)
    rho = (zt * nowa * w).mean((0, 2, 3)) / (nowa**2 * w).mean((0, 2, 3))
    s_pe = (np.abs(zt - rho[None, :, None, None] * nowa) * w).mean((0, 2, 3))
    bn = [f"{r} {k}" for r in ("vo250", "vo500", "vo850", "t250", "t500", "t850") for k in ("high", "low")]
    result["board"] = {n: [float(x) for x in v] for n, *v in zip(bn, s_op / s_cl, s_pe / s_cl)}
    print("  the board a day on, CRPS over that of other years' days (all seasons' anomalies): operator / the board as it was (one value)")
    print("   " + "  ".join(f"{n} {v[0]:.2f} {v[1]:.2f}" for n, v in result["board"].items()), flush=True)
    # deep pairs (the deepest fifth of the four years) that are new after the day, and those that are gone
    season_ = np.tensordot(season(doy), D["zclim"], 1)
    unit = D["zsd"][None, :, None, None]
    first, will, made = now, zt * unit + season_, zo.mean(1) * unit + season_
    years = past * unit + np.tensordot(season(np.array([d.timetuple().tm_yday - 1 for d, on in zip(D["dates"], D["train"]) if on])), D["zclim"], 1)
    ww = np.broadcast_to(w, (len(te), H, W)).ravel()
    result["new"], result["gone"] = {}, {}
    for k, n in enumerate(bn):
        cut = np.quantile(years[:, k][years[:, k] > 0], 0.8)
        was, is_ = (first[:, k] >= cut).ravel(), (will[:, k] >= cut).ravel()
        x = [v[:, k].ravel() for v in (season_, made)]
        result["new"][n] = [dn.auc(v[~was], is_[~was], ww[~was]) for v in x]
        result["gone"][n] = [dn.auc(-v[was], ~is_[was], ww[was]) for v in x]
    print("  cells where a deep pair will be new | gone a day on, area under the curve (0.5 = no idea): the season / the operator")
    print("   " + "  ".join(f"{n} {result['new'][n][0]:.2f} {result['new'][n][1]:.2f} | {result['gone'][n][0]:.2f} {result['gone'][n][1]:.2f}" for n in bn), flush=True)
    result["without"] = a.without
    json.dump(result, open(os.path.join(out, f"{a.name}{''.join('-' + s for s in a.without)}_test.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "test", "trust"])
    ap.add_argument("--force", default="runs/topo/frame/it0/force_c1.npy")
    ap.add_argument("--panel-dir", default="runs/topo/day_end")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--fine", default="data/era5_1p5_topo", help="for the refined grid's points (static.npz)")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--sets", default="start + arrival + last + pairs")
    ap.add_argument("--name", default="o1")
    ap.add_argument("--out-dir", default="runs/topo/day_operator")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--board-weight", type=float, default=0.5)
    ap.add_argument("--ema", type=float, default=0.999, help="memory of the running mean of the weights, in steps: 1 / (1 − ema)")
    ap.add_argument("--forget", type=float, default=0.15, help="fit: share of the days from which each set of conditions is withheld")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false", help="do not fit in the world with exchanged hemispheres too")
    ap.add_argument("--steps", type=int, default=4, help="of the flow, for every part")
    ap.add_argument("--together", action="store_true", help="test: all parts at once")
    ap.add_argument("--order", type=int, nargs="+", default=ORDER, help="test: in which the parts are drawn (0 large scales, 1 small scales, 2 board); one left out stays Gaussian")
    ap.add_argument("--without", nargs="*", default=[], help="test: sets of conditions to withhold")
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--say", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"fit": fit, "test": test, "trust": trusted}[a.mode](a)


if __name__ == "__main__":
    main()
