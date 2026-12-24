"""Fit and test the refined board that every member's evening state has (ncore/stochastic/refined.py ``RefinedBoard``, design.md §65.37).

    z(t) = m(x(t), z(t − 24 h)) + σ(x(t), z(t − 24 h)) ⊙ ẑ

x: the true state as the core has it, the rows of a collection's "truth" (``day_frame.py collect``) as departures from their yearly
cycles, and the persistent pairs that this coarse state has itself once it is read as a smooth field (``refined.CoarsePairs``; made ahead by
``pairs``, kept in the collection as own_pairs_<hour>.npz); z: the board of the 1.5° analysis of the same hour (``refined_board.py``), depth (ln(1 + d)) of the deepest high and low per
cell, 6 rows, about the mean of the place, hour and season. A day of a collection has four such pairs, 6, 12, 18 and 24 h after its start;
in the core only the last hour of the day is asked for, the others are there to learn from (``--hours``: 0 … 3).

First the panel: a network that is asked for the mean, and for the size of what the mean leaves (the likelihood of a Gaussian, the mean held
fixed in it). Then the flow, for what is left in units of that size. The panel must not know the fitted days better than others, or the flow
would learn from a rest that is too small: ``fit`` prints both.

``test``, on the unseen year with the true states given: how much of the board's variance the mean knows; whether σ tells the size; the
CRPS of the draws over that of boards of the same season; and a chain through the year in which every board is drawn from the state of its day
and the board drawn the day before: the shares of the deep pairs that are new and gone after a day, beside nature's.

    python scripts/topo/day_board.py pairs --collection runs/topo/frame/it1 --train 2009 2010 2011 2012 2013 2014 2015 2016
    python scripts/topo/day_board.py fit  --collection runs/topo/frame/it1 --train 2009 2010 2011 2012 2013 2014 2015 2016 --name z1
    python scripts/topo/day_board.py test --name z1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board_combinations as bc  # noqa: E402
import day_end as de  # noqa: E402
import day_frame as df  # noqa: E402
import day_net as dn  # noqa: E402
import day_operator as dop  # noqa: E402
from ncore.stochastic.panel import Mirror, fixed_channels, season  # noqa: E402
from ncore.stochastic.chain import Chain  # noqa: E402
from ncore.stochastic.refined import LEVELS, MOVES, ROWS, Arranged, BoardNets, Carrier, CoarsePairs, Kept, Motion, path, sown  # noqa: E402

ROOT = df.ROOT
PAIRS = ("high", "low")


MAKER = None  # in the processes of ``own_pairs``


def _start(maker):
    import torch
    global MAKER
    torch.set_num_threads(1)
    MAKER = maker


def _own(x):
    import torch
    return MAKER(torch.from_numpy(x)).numpy().astype(np.float16)


def own_pairs(a, h, dates, x, keep):
    """The pairs of the coarse states themselves [T, 18, lat, lon] (half precision) at the hour ``h``: from the file of the collection, or
    made with as many processes as there are threads. ``x``: the states' rows on the grid in units of their size."""
    file = os.path.join(ROOT, a.collection, f"own_pairs_{h}.npz")
    days, k = [d.isoformat() for d in dates], keep["own"]
    if os.path.exists(file):
        with np.load(file) as f:
            if list(f["dates"]) == days and list(f["train"]) == list(a.train):
                return f["pairs"]
    from multiprocessing import get_context
    to = (keep["size"][k["rows"]] * k["scale"])[None, :, None, None]
    n = int(os.environ.get("OMP_NUM_THREADS", 4))
    with get_context("spawn").Pool(n, _start, (CoarsePairs(keep["lat"], keep["lon"], k["lat"], k["lon"], k["unit"]),)) as pool:
        y = np.concatenate(pool.map(_own, (x[i][:, k["rows"]].astype(np.float32) * to for i in np.array_split(np.arange(len(x)), -(-len(x) // 8))), chunksize=1))
    np.savez(file + ".tmp.npz", pairs=y, dates=days, train=a.train)
    os.replace(file + ".tmp.npz", file)
    return y


def motion_of(a, keep, z, days, doy, on):
    """What the board's steps of six hours need of the collection, as ``refined.Motion`` and, for the winds that it adds, the time-mean state's
    vorticity [3, 3, M] (what the rows are departures from). The winds' yearly cycles are filled in with every hour, their units with the first. With
    ``--exact`` the pairs go one by one from where they are, and their combinations cost what ``--costs`` says."""
    import torch
    from day_noise import tables_of
    q, H, W = SimpleNamespace(board=a.board), len(keep["lat"]), len(keep["lon"])
    clim = np.stack([dn.seasonal_fit(dn.board_channels(q, [days[i] for i in on], -6 * (h + 1), PAIRS), doy[on]) for h in range(4)])
    zeta = keep["own"]["rows"][: len(LEVELS)]
    xbar = torch.as_tensor(tables_of(z["world"])[0]["xbar"])[:, zeta].double() @ torch.as_tensor(z["fwd"]).double()
    chain = None
    if a.exact:
        with np.load(os.path.join(ROOT, a.costs)) as c:
            keep["chain"] = {"spread": a.spread, "costs": dict(c), "open": a.open > 0, **bonds_of(a)}
        chain = Chain(keep["lat"], keep["lon"], MOVES, **keep["chain"])
    move = Motion(Carrier(keep["lat"], keep["lon"], keep["deg"], keep["to_grid"]), range(3), clim, np.zeros((4, 3, 6, H, W)), np.ones(6), np.ones(len(PAIRS) * len(ROWS)), keep["lon"], chain)
    return move, xbar.float()


def remembered(a, days, h):
    """[n, K, H, W]: what an ``open`` chain that has the places of every tenth day's pairs expects of the cells at the hour ``h`` of the ``days`` after the starts
    (``pair_chains.py open``), ln(1 + depth)."""
    when, files = [dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=24 + 6 * h) for d in days], {}
    for t in when:
        if t.year not in files:
            files[t.year] = np.load(os.path.join(ROOT, os.path.dirname(a.costs), f"{t.year}.open.npy"), mmap_mode="r")
    return np.stack([files[t.year][(t.timetuple().tm_yday - 1) * 4 + t.hour // 6] for t in when]).astype(np.float32)


def pairs_of(a, hours):
    """The states and boards of the collection: {"x": rows on the grid in units of their size, then the pairs they have themselves; "was" and
    "z": the board a day before and now in units of a kind's size (all [T, C, lat, lon], half precision); "year", "doy", "hour" [T]} and what
    the core needs of it. The hour that the core asks for comes first, and all units and cycles kept are that hour's. With ``--step 6``
    "was" is what ``refined.Motion`` tells of the board six hours before."""
    import torch
    st, t0 = np.load(os.path.join(ROOT, a.starts, "static.npz")), time.time()
    lat, lon = st["lat"].astype(float), st["lon"].astype(float)
    H, W, w = len(lat), len(lon), np.cos(np.deg2rad(st["lat"].astype(float))).astype(np.float32)[:, None] * np.ones((1, len(st["lon"])), np.float32)
    D, keep, hours, draw = None, None, sorted(set(hours) | {3}, reverse=True), np.random.default_rng(a.seed)
    for k, h in enumerate(hours):
        o, rows = df.rows_of(a.collection, "truth", h, True)
        if keep is None:
            z, fine = df.load(a.collection, ()), np.load(os.path.join(ROOT, a.fine, "static.npz"))
            dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
            has = lambda d: os.path.exists(os.path.join(ROOT, a.board, f"{d.year}.npy"))  # noqa: E731
            ok = np.array([i for i, d in enumerate(dates) if has(d) and has(d + dt.timedelta(days=1))])
            days, year, doy = [dates[i] for i in ok], np.array([d.year for d in dates]), np.array([d.timetuple().tm_yday - 1 for d in dates])
            train = np.isin(year, a.train)
            on, T, P, K = np.where(train[ok])[0], len(ok), o.shape[1], len(PAIRS) * len(ROWS)
            to_grid = (z["inv"] @ dn.cells_to_grid(*dn.sphere(z["inv"].shape[1]), lat, lon).T).astype(np.float32)
            lev, area = [int(p) for p in z["levels"]], float((z["fwd"].sum(0, dtype=np.float64) ** 2).sum())
            keep = {"inv": z["inv"], "deg": z["deg"], "to_grid": to_grid, "rows": rows, "lat": lat, "lon": lon, "land": st["land_sea_mask"], "height": st["geopotential_at_surface"] / 9.81e3,
                    "own": {"rows": [rows[v][0] + lev.index(p) for v in ("zeta", "temp") for p in LEVELS], "scale": np.repeat(np.float32([1e5, 1.0]), len(LEVELS)),
                            "unit": np.load(os.path.join(ROOT, a.board, "reference.npz"))["sd"], "lat": fine["lat"].astype(float), "lon": fine["lon"].astype(float)}}
            n = 0 if a.mode == "pairs" else len(hours) * T
            told = K if a.step == 24 else 2 * K + 8  # of the board before
            D = {"x": np.empty((n, P + 3 * len(ROWS), H, W), np.float16), "was": np.empty((n, told, H, W), np.float16), "z": np.empty((n, K, H, W), np.float16),
                 "year": np.tile(year[ok], len(hours)), "doy": np.tile(doy[ok], len(hours)), "hour": np.repeat(hours, T), "w": w / w.mean()}
        cycle = df.yearly(o, season(doy).astype(np.float64), train)
        if "size" not in keep:
            keep["size"] = np.sqrt(np.einsum("tpm,tpm->tp", o, o)[train].astype(np.float64).mean(0) / area).astype(np.float32)
        x = np.empty((T, P, H, W), np.float16)
        for i in np.array_split(np.arange(T), -(-T // 64)):
            x[i] = ((o[ok[i]] @ to_grid) / keep["size"][None, :, None]).reshape(len(i), P, H, W)
        vorticity = o[ok][:, keep["own"]["rows"][: len(LEVELS)]]
        del o
        own = own_pairs(a, h, days, x, keep)
        if a.mode == "pairs":
            print(f"the coarse states' own pairs, {6 * (h + 1)} h after the start: {own.shape} ({time.time() - t0:.0f} s)", flush=True)
            continue
        q, S = SimpleNamespace(board=a.board), season(doy[ok])
        now, was = dn.board_channels(q, days, -6 * (h + 1), PAIRS), dn.board_channels(q, days, a.step - 6 * (h + 1), PAIRS)
        if a.step == 6:
            if k == 0:
                move, mean = motion_of(a, keep, z, days, doy[ok], on)
            clim, blows = move.clim[h], lambda i: move.wind(torch.from_numpy(vorticity[i]), S[i], h)  # noqa: B023, E731
            move.mean_wind[h] = move.carrier.wind(torch.from_numpy(cycle[:, keep["own"]["rows"][: len(LEVELS)]]).float() + mean).numpy()
            before = torch.from_numpy(was)
            if a.exact:
                before = torch.cat([before, torch.from_numpy(dn.place_channels(q, days, a.step - 6 * (h + 1))).float()], 1)
        else:
            clim = dn.seasonal_fit(now[on], doy[ok][on])
            was -= np.tensordot(S, clim, 1)
        now = now - np.tensordot(S, clim, 1)
        if "unit" not in keep:  # one unit for a kind of pair and what it is in the mirrored world
            (o, g), y = dn.mirror_of("evening"), own[on[::7]].astype(np.float32)
            m, v, u = y.mean((0, 2, 3)), y.var((0, 2, 3)), (now[on] ** 2 * w).mean((0, 2, 3)) / w.mean()
            keep["own"].update(mean=0.5 * (m + m[o] * g).astype(np.float32), sd=np.sqrt(0.5 * (v + v[o])))
            keep["unit"], keep["clim"] = np.sqrt(0.5 * (u + u[dn.mirror_of("pairs")[0]])), clim if a.step == 24 else move.clim
            if a.step == 6:
                v = np.mean([(blows(i).numpy() ** 2 * w).mean((0, 2, 3)) for i in np.array_split(on[::7], 8)], 0) / w.mean()
                v = np.sqrt(np.repeat(v.reshape(-1, 2).mean(1), 2))  # one unit for the two components of a level's wind
                move.unit, move.wind_unit = (torch.as_tensor(np.float32(v))[None, :, None, None] for v in (keep["unit"], v))
                keep["motion"] = {"share": MOVES, "zeta": keep["own"]["rows"][: len(LEVELS)], "wind": move.mean_wind, "wind_unit": np.float32(v),
                                  **({"chain": keep.pop("chain")} if a.exact else {})}
        keep["limit"] = np.maximum(keep.get("limit", 0), np.max([de.limits(x[i]) for i in np.array_split(on, -(-len(on) // 256))], 0))
        for i in np.array_split(np.arange(T), -(-T // 256)):
            j = k * T + i
            D["x"][j, :P], D["x"][j, P:] = x[i], (own[i] - keep["own"]["mean"][None, :, None, None]) / keep["own"]["sd"][None, :, None, None]
            D["z"][j] = now[i] / keep["unit"][None, :, None, None]
            if a.step == 24:
                D["was"][j] = was[i] / keep["unit"][None, :, None, None]
            else:
                wind = blows(i)
                D["was"][j] = move(wind, before[i], S[i], h, move.pairs(wind, before[i])).numpy()
                if a.exact and a.open:
                    vague = remembered(a, [days[t] for t in i], h) + move.shallow(before[i], wind).numpy() - np.tensordot(S[i], clim, 1)
                    some = (draw.random(len(i)) < a.open) & train[ok[i]] & np.isfinite(vague[:, 0, 0, 0])
                    D["was"][j[some], K: 2 * K] = vague[some] / keep["unit"][None, :, None, None]
    return D, keep


class Fitter:
    """The conditions of the days, the mirrored world, and the two fits."""

    def __init__(self, a, D, keep):
        import torch
        self.t, self.a, self.D = torch, a, D
        self.K, P = D["z"].shape[1], D["x"].shape[1]
        self.fixed = torch.tensor(fixed_channels(keep["land"], keep["height"], keep["lat"], len(keep["lon"])))[None]
        self.S = season(D["doy"])
        self.n_c, self.w = P + D["was"].shape[1] + 6, torch.tensor(D["w"])
        order, sign = dn.mirror_of("arrival + evening + pairs" + " + pairs" * (a.step == 6), P - 3 * len(ROWS))
        if a.step == 6:  # the winds (the northward ones turn over) and the time of the day
            order, sign = np.concatenate([order, len(order) + np.arange(8)]), np.concatenate([sign, [1, -1] * 3, [1, 1]])
        self.world, self.kinds = Mirror(sign, np.ones(1), order), torch.as_tensor(dn.mirror_of("pairs")[0])
        self.t0 = time.time()

    def conditions(self, i, forget=0.0):
        t, (H, W) = self.t, self.D["z"].shape[2:]
        was = t.from_numpy(self.D["was"][i].astype(np.float32))
        if forget:  # a forecast's first day may have no board of the day before; and what is known without it is told apart
            was[:, : 2 * self.K] *= (t.rand(len(i)) >= forget)[:, None, None, None]
        return t.cat([t.from_numpy(self.D["x"][i].astype(np.float32)), was, self.fixed.expand(len(i), -1, -1, -1), t.tensor(self.S[i][:, 1:])[:, :, None, None].expand(len(i), 2, H, W)], 1)

    def turned(self, *boards):
        return [b[:, self.kinds].flip(-2) for b in boards]

    def board(self, i):
        return self.t.from_numpy(self.D["z"][i].astype(np.float32))

    def run(self, net, tr, epochs, loss, what):
        """AdamW with one cycle of the step; ``loss(i)`` → (what is minimised, error², its scale)."""
        t, a = self.t, self.a
        rng = np.random.default_rng(a.seed)
        net.to(memory_format=t.channels_last)
        net.half = True
        opt = t.optim.AdamW(net.parameters(), a.lr, weight_decay=a.decay)
        steps = -(-len(tr) // a.batch) * epochs
        sched, seen, k = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15), np.zeros(2), 0
        for ep in range(epochs):
            perm = rng.permutation(tr)
            for j in range(0, len(perm), a.batch):
                opt.zero_grad()
                cost, e, scale = loss(perm[j:j + a.batch], bool(rng.integers(2)))
                cost.backward()
                if t.isfinite(t.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                    opt.step()
                    seen += [float(e.detach()), float(scale)]
                sched.step()
                k += 1
                if k % max(1, steps // 4) == 0:
                    print(f"  {what}, {k / steps:.0%}: {seen[0] / seen[1]:.4f} of the square is left ({time.time() - self.t0:.0f} s)", flush=True)
                    seen[:] = 0
        net.eval()

    def panel(self, tr, state=None):
        """The networks, that of the mean and the size fitted on the times ``tr``; both go on from ``state``."""
        t, a = self.t, self.a
        t.manual_seed(a.seed)
        nets = BoardNets(self.n_c, self.K, a.width, a.blocks, a.drop)
        if state is not None:
            nets.load_state_dict(state)

        def loss(i, mirrored):
            z, c = self.board(i), self.conditions(i, a.forget)
            if mirrored:
                (z,), c = self.turned(z), self.world.into(c)
            m, s = nets.guess(c)
            r = (z - m).square()
            share = (r * self.w).mean()
            return share + 0.5 * a.precision * ((s + r.detach() * (-s).exp()) * self.w).mean(), share, (z.square() * self.w).mean()

        self.run(nets.panel, tr, a.epochs, loss, "the panel")
        return nets

    def said(self, nets, ix):
        """[n, 2K, H, W] (half precision): what the panel says of the times ``ix``."""
        with self.t.no_grad():
            return np.concatenate([self.t.cat(nets.guess(self.conditions(i)), 1).numpy().astype(np.float16) for i in np.array_split(ix, -(-len(ix) // 64))])

    def draws(self, nets, tr, guesses):
        """The flow of ``nets``, fitted on what the panel leaves of the times ``tr``; ``guesses``: what it says of them."""
        t, a = self.t, self.a
        t.manual_seed(a.seed + 1)
        at = np.zeros(tr.max() + 1, int)
        at[tr] = np.arange(len(tr))

        def loss(i, mirrored):
            m, s = t.from_numpy(guesses[at[i]].astype(np.float32)).chunk(2, 1)
            z, c = (self.board(i) - m) * (-0.5 * s).exp(), self.conditions(i, a.forget)
            if mirrored:
                (z, m, s), c = self.turned(z, m, s), self.world.into(c)
            u = (t.arange(len(i)) + t.rand(len(i))) / len(i)  # the times spread over 0 … 1 within every batch
            zt, v = path(t.randn_like(z), z, u)
            e = ((nets.velocity(zt, u, c, (m, s)) - v).square() * self.w).mean()
            return e, e, (v.square() * self.w).mean()

        self.run(nets.flow, tr, a.flow_epochs, loss, "the flow")


def bound(w, kinds):
    """[W // 2 + 1, K H, K H] (complex): how the pairs are bound to each other, the covariance of all kinds and latitudes for every zonal wavenumber, over
    the times of w [n, K, H, W], in this world and in the mirrored one."""
    import torch
    n, _, H, _ = w.shape
    x = torch.fft.rfft(w, norm="ortho").flatten(1, 2)
    C, turned = torch.einsum("nim,njm->mij", x, x.conj()) / n, (kinds[:, None] * H + torch.arange(H).flip(0)).flatten()
    return 0.5 * (C + C[:, turned][:, :, turned])


def nearby(lat, W, reach):
    """[W, H, H]: the taper of a covariance estimated from a sample, by the distance of a cell at latitude h, that many columns farther east, from one at h′:
    1 at none, 0 from ``reach`` km on (Gaspari & Cohn 1999, eq. 4.10; the localization of an ensemble filter)."""
    la, lo = np.deg2rad(np.asarray(lat, float)), 2 * np.pi * np.arange(W) / W
    cos = np.sin(la)[:, None] * np.sin(la) + np.cos(la)[:, None] * np.cos(la) * np.cos(lo)[:, None, None]
    r = np.maximum(2 * 6371.0 * np.sqrt(np.maximum(2 - 2 * cos, 0)) / reach, 1e-9)
    inner = 1 + r**2 * (-5 / 3 + r * (5 / 8 + r * (1 / 2 - r / 4)))
    outer = 4 - 5 * r + r**2 * (5 / 3 + r * (5 / 8 + r * (-1 / 2 + r / 12))) - 2 / (3 * r)
    return np.where(r <= 1, inner, np.where(r < 2, outer, 0)).astype(np.float32)


def full(F, keep, hour, step, i, z):
    """The boards ``z`` of the times ``i``, departures in units of a kind's size, as what they are: ln(1 + depth), with the season's and hour's mean."""
    clim = np.asarray(keep["clim"], np.float32)
    S = np.einsum("ts,tskyx->tkyx", F.S[i], clim[hour[i]] if step == 6 else clim[None].repeat(len(i), 0))
    return z * F.t.as_tensor(np.float32(keep["unit"]))[None, :, None, None] + F.t.as_tensor(S).float()


def measured(D, F, keep, i, z):
    """(nature's boards of the times ``i``; the ``depths`` of the boards z that are drawn there and of nature's; from which depth on a pair is deep [K, H])"""
    import torch
    K, H = F.K, len(keep["lat"])
    true = torch.cat([full(F, keep, D["hour"], 6, j, F.board(j)) for j in np.array_split(i, -(-len(i) // 32))])
    q = [np.quantile(torch.cat([v, *F.turned(v)]).permute(1, 2, 0, 3).reshape(K, H, -1).numpy(), LEVELS_OF_DEPTH, axis=-1).transpose(1, 2, 0).astype(np.float32) for v in (z, true)]
    kind, y = Kept.kinds(keep["lat"], K).numpy(), true.numpy()
    deep = np.float32([np.quantile(v[v > 0.02], 0.8) for v in (np.concatenate([y[:, c, kind[c] == k].ravel() for c in range(K)]) for k in range(K))])  # as board_combinations.py
    return true, np.stack(q), deep[kind]


def ruled(a, D, F, keep, i, z, again=None):
    """(what ``refined.Kept`` keeps of the exclusion and conservation of the pairs, its ``depths``, the boards with it) of the boards z that are drawn
    at the times ``i`` after the true boards of six hours before; ``again``: other draws there, which are then the boards with it."""
    import torch
    true, q, deep = measured(D, F, keep, i, z)
    was = [torch.cat([full(F, keep, (D["hour"] - 1 + n) % 4, 6, j, torch.from_numpy(D["was"][j, n * F.K: (n + 1) * F.K].astype(np.float32))) for j in np.array_split(i, -(-len(i) // 32))])
           for n in range(2)]
    rule = Kept(keep["lat"], deep, LEVELS_OF_DEPTH, q)
    z = rule.fit(z, true, rule.was(*was), again=again)
    return rule.state(), q, z


def arranged(a, D, F, keep, i, z, said):
    """The same of ``refined.Arranged``, for boards z of which ``--many`` are drawn beside each other at every one of the times ``i``: their combination is chosen
    within what the networks have ``said``, a mean and a spread [len(i), K, H, W] each."""
    import torch
    true, q, deep = measured(D, F, keep, i, z)
    rule = Arranged(keep["lat"], deep, LEVELS_OF_DEPTH, q, a.many)
    z = rule.fit(z, true, *said, torch.Generator().manual_seed(a.seed + 2))
    return rule.state(), q, z


def sow(a, D, F, nets, hours, keep, start=None):
    """The flow sets out from noise in which every pair is by itself, and has to learn from the days what binds them: which kinds share a cell (a warm
    pair at 250 hPa over a cold one at 500) and which lie beside each other. It learns that only in part, and what it draws is smooth: it puts a deep pair
    beside a deep one of its own kind, where nature's pairs take the room for themselves. So the noise that it sets out from is given what is missing: a
    factor of a covariance of all kinds and latitudes for every zonal wavenumber (``refined.sown``), moved ``--rounds`` times until at ``--times`` times
    of the fitted years the deep pairs of the draws (deeper than four fifths of nature's of the kind) are bound to each other as nature's are, and a kind has
    the variance that the panel leaves of it. Pairs farther apart than ``--reach`` km stay free. In steps of six hours the draws are looked at
    with the rule of exclusion and conservation (``ruled``), which loosens them a little. ``start``: the factors to go on from."""
    import torch
    ix, was = np.where(np.isin(D["year"], a.train) & np.isin(D["hour"], hours))[0], (nets.panel.half, nets.flow.half)
    ix, gen, (K, H, W) = np.sort(np.random.default_rng(a.seed).permutation(ix)[: a.times]), torch.Generator().manual_seed(a.seed), D["z"].shape[1:]
    nets.panel.half = nets.flow.half = True
    near, w, one = torch.as_tensor(nearby(keep["lat"], W, a.reach))[:, None, :, None], torch.as_tensor(D["w"][:, 0]) / H, torch.eye(K, dtype=torch.bool)
    lags, rows = lambda C: torch.fft.irfft(C, n=W, dim=0).view(W, K, H, K, H), torch.arange(H)  # noqa: E731

    def deep(v, level=None):
        """(correlations [W, K, H, K, H], by the columns between them, of the deep pairs of the boards v [n, K, H, W], ``level``), the share [K, H] of a
        latitude's cells that have none: nature's, and as many of what is drawn"""
        x = torch.cat([v, *F.turned(v)]).permute(1, 2, 0, 3).flatten(2)
        if level is None:
            level = (x < torch.stack([torch.quantile(u[u > 1e-6][::7], 0.8) for u in x.flatten(1)])[:, None, None]).float().mean(-1)
        k = (level * (x.shape[-1] - 1)).long()
        d = (v > x.sort(-1).values.gather(-1, k[..., None])[None]).float() - (1 - level)[None, :, :, None]
        c = lags(bound(d, F.kinds))
        sd = torch.einsum("khkh->kh", c[0]).clamp_min(1e-4).sqrt()
        return c / (sd[:, :, None, None] * sd), level

    def drawn(L):
        """the boards that are drawn, and the variance [2, K, H] of what the panel leaves in nature and in them"""
        out, var = [], 0
        with torch.no_grad():
            for i in np.array_split(ix, -(-len(ix) // 32)):
                c = F.conditions(i)
                m, s = nets.guess(c)
                e = torch.randn(m.shape, generator=gen)
                z = nets.draw(e if L is None else sown(L, e), c, (m, s), a.steps)
                r = torch.stack([((v - m) * (-0.5 * s).exp()).square().mean((0, 3)) for v in (F.board(i), z)])
                var = var + 0.5 * (r + r[:, F.kinds].flip(-1)) * (len(i) / len(ix))
                out.append(full(F, keep, D["hour"], a.step, i, z))
        z = torch.cat(out)
        return z if a.step == 24 else ruled(a, D, F, keep, ix, z)[2], var

    def told(c):
        """[4, K, K, H]: of a pair of kind k with one of kind l in the same cell, one and two cells farther west, one row farther south"""
        c = torch.stack([c[x][:, rows, :, y].permute(1, 2, 0) for x, y in ((0, rows), (1, rows), (2, rows), (0, (rows - 1).clamp_min(0)))])
        c[0] *= ~one[:, :, None]
        c[3, :, :, 0] = 0
        return c

    nature, level = deep(torch.cat([full(F, keep, D["hour"], a.step, i, F.board(i)) for i in np.array_split(ix, -(-len(ix) // 32))]))
    L, S, x = start, torch.eye(K * H, dtype=torch.complex64).expand(W // 2 + 1, -1, -1).clone() if start is None else start @ start.mH, told(nature)
    itself = torch.eye(K * H, dtype=torch.bool).view(K, H, K, H)
    for k in range(a.rounds + 1):
        z, var = drawn(L)
        own = deep(z, level)[0]
        y = told(own)
        slope, off = (((u * v * w).sum((1, 2, 3)) / n).tolist() for u, v, n in ((x, y, (x * x * w).sum((1, 2, 3))), (x - y, x - y, K * K)))
        print(f"round {k}: slope of the drawn correlations of deep pairs on nature's for two kinds in one cell {slope[0]:.3f}, one cell beside {slope[1]:.3f}, two {slope[2]:.3f}, "
              f"toward the pole {slope[3]:.3f}; rms difference " + " ".join(f"{v ** 0.5:.4f}" for v in off)
              + "; variance {1:.3f}, nature's {0:.3f}".format(*((var * w).sum((1, 2)) / K).tolist()) + f" ({time.time() - F.t0:.0f} s)", flush=True)
        if k < a.rounds:  # a correlation of the noise is about halved in that of the deepest fifth
            step = 2 * (nature - own) * near
            step[0][itself] = (var[0] - var[1]).flatten()
            S = S + torch.fft.rfft(step, dim=0).flatten(3, 4).flatten(1, 2)
            v, Q = torch.linalg.eigh(S.to(torch.complex128))
            L = ((Q * v.clamp_min(0.05).sqrt()[:, None]) @ Q.mH).to(torch.complex64)
    nets.panel.half, nets.flow.half = was
    return L


LEVELS_OF_DEPTH = np.concatenate([np.linspace(0, 0.96, 49), 1 - np.geomspace(0.03, 1e-4, 24), [1.0]])


def depths(a, D, F, nets, keep, hours, L):
    """{"depths" [2, K, H, Q]: the quantiles ``LEVELS_OF_DEPTH``, at every latitude, of the boards that are drawn at ``--times`` times of the fitted years and
    of nature's boards then (``refined.graded``); a latitude has the days of the other half too, mirrored}; in steps of six hours with "kept", from ``--ruled``
    times: ``ruled``, or with ``--many`` boards beside each other ``arranged``."""
    import torch
    ix, half = np.where(np.isin(D["year"], a.train) & np.isin(D["hour"], hours))[0], (nets.panel.half, nets.flow.half)
    n, many = (a.times, 1) if a.step == 24 else (a.ruled, a.many)
    ix, gen, out, said = np.sort(np.random.default_rng(a.seed + 1).permutation(ix)[:n]), torch.Generator().manual_seed(a.seed + 1), ([], [], []), ([], [])
    nets.panel.half = nets.flow.half = True
    with torch.no_grad():
        for i in np.array_split(ix, -(-len(ix) * many // 32)):
            c, j = F.conditions(i), np.repeat(i, many)
            guess, more = nets.guess(c), lambda v: v if many == 1 else v.repeat_interleave(many, 0)  # noqa: B023
            e = [torch.randn(len(j), F.K, *c.shape[2:], generator=gen) for _ in range(2 if a.step == 6 and many == 1 else 1)]  # ``Kept`` is tried on draws of their own
            z = [nets.draw(v if L is None else sown(L, v), more(c), tuple(more(g) for g in guess), a.steps) for v in e]
            for q, k, v in zip(out, (i, j, j), (F.board(i), *z)):
                v = full(F, keep, D["hour"], a.step, k, v)
                q.append(v if a.step == 6 else torch.cat([v, *F.turned(v)]).numpy())
            if many > 1:
                said[0].append(full(F, keep, D["hour"], a.step, i, guess[0]))
                said[1].append((0.5 * guess[1]).exp() * torch.as_tensor(np.float32(keep["unit"]))[None, :, None, None])
    nets.panel.half, nets.flow.half = half
    if a.step == 6:
        z = [torch.cat(v) for v in out[1:] if v]
        rule, q, z = ruled(a, D, F, keep, ix, *z) if many == 1 else arranged(a, D, F, keep, ix, *z, [torch.cat(v) for v in said])
        area = [np.average((v >= torch.as_tensor(rule["deep"])[None, :, :, None]).float().mean((0, 3)), weights=D["w"][:, 0], axis=1) for v in (torch.cat(out[0]), z)]
        what = (f"the choice among {many} boards", "") if many > 1 else ("the rule of exclusion and conservation", f"{len(rule['nature'])} classes, ")
        print(f"{what[0]} from {len(ix)} times: {what[1]}{len(rule['turns' if many == 1 else 'laws'])} turns; area with deep pairs, vorticity and temperature: nature "
              + ", with it ".join(f"{v[: F.K // 2].mean():.3f} {v[F.K // 2:].mean():.3f}" for v in area) + f" ({time.time() - F.t0:.0f} s)", flush=True)
        return {"depths": q, "kept": rule, "half": many > 1}  # boards beside each other cost as many times the networks' time: half precision, as here
    out = [np.concatenate(q).transpose(1, 2, 0, 3) for q in (out[1], out[0])]
    q = np.stack([np.quantile(v.reshape(*v.shape[:2], -1), LEVELS_OF_DEPTH, axis=-1).transpose(1, 2, 0) for v in out]).astype(np.float32)
    say = lambda v: f"mean {np.average(v.mean((2, 3)), weights=D['w'][:, 0], axis=1).mean():.3f}, without a pair {(v <= 1e-6).mean():.3f}, 0.999 {np.quantile(v[:, :, ::7], 0.999):.2f}, largest {v.max():.2f}"  # noqa: E731
    print(f"depths, ln(1 + d) at {len(ix)} times: nature {say(out[1])}; drawn {say(np.maximum(out[0], 0))} ({time.time() - F.t0:.0f} s)", flush=True)
    return {"depths": q}


def seeds(a):
    """``sow`` and ``depths`` for a board that is there already, ``--name``: the same with new "seeds" and "depths", written as ``--to``, and scored.
    ``--on``: the seeds go on from those that it has; with ``--rounds 0`` they stay as they are, and only the ranks and the rule are learnt anew."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out = os.path.join(ROOT, a.out_dir)
    ck, res = torch.load(os.path.join(out, f"{a.name}.pt"), map_location="cpu", weights_only=False), json.load(open(os.path.join(out, f"{a.name}.json")))
    a.collection, a.train, a.step, a.exact = ck["collection"], ck["train"], ck.get("step", 24), "chain" in ck.get("motion", {})
    D, keep = pairs_of(a, ck["hours"])
    F, nets = Fitter(a, D, keep), BoardNets(ck["n_c"], ck["K"], ck["width"], ck["blocks"], reach=ck["reach"])
    nets.load_state_dict(ck["state"])
    nets.eval()
    a.name, L = a.to, ck.get("seeds") if a.on and not a.rounds else sow(a, D, F, nets, ck["hours"], ck, ck.get("seeds") if a.on else None)
    torch.save({**ck, "seeds": L, **depths(a, D, F, nets, ck, ck["hours"], L)}, os.path.join(out, f"{a.name}.pt"))
    (score if a.step == 24 else chain)(a, D, F.S, res)


def bonds_of(a):
    """What settles the places of the pairs of a chain between them (``chain.Bonds``), if ``--bonds`` says so."""
    return {} if a.bonds is None else {"bonds": np.load(os.path.join(ROOT, a.bonds))["table"], "sweeps": a.sweeps}


def bonded(a):
    """The chain ``--name`` with ``--bonds``, written as ``--to``. The networks stay as they are: they know nature's pairs, which are bound."""
    import torch
    out = os.path.join(ROOT, a.out_dir)
    ck = torch.load(os.path.join(out, f"{a.name}.pt"), map_location="cpu", weights_only=False)
    ck["motion"]["chain"].update(bonds_of(a))
    torch.save(ck, os.path.join(out, f"{a.to}.pt"))


def known(D, guesses, ix):
    """([K]: the share of the board's variance that the mean explains; the mean of (r / σ)² in the fifths of the cells from the smallest σ to
    the largest)."""
    z, (m, s) = D["z"][ix].astype(np.float32), np.split(guesses.astype(np.float32), 2, 1)
    w = np.broadcast_to(D["w"], z.shape)
    r = (z - m) ** 2
    q = np.array_split(np.argsort(s, None), 5)
    e, ww = (r * np.exp(-s) * w).ravel(), w.ravel()
    return 1 - (r * w).sum((0, 2, 3)) / (z**2 * w).sum((0, 2, 3)), [float(e[o].sum() / ww[o].sum()) for o in q]


def tell(what, D, guesses, ix):
    k, r = known(D, guesses, ix)
    print(f"{what}: the mean knows {k.mean():.4f} of the board's variance (high, low of " + ", ".join(f"{n} {u:.3f} {v:.3f}" for n, u, v in zip(ROWS, k[::2], k[1::2]))
          + "); (r / σ)² from the smallest σ to the largest " + " ".join(f"{v:.2f}" for v in r), flush=True)
    return {"known": k.tolist(), "sizes": r}


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    D, keep = pairs_of(a, a.hours)
    F, train = Fitter(a, D, keep), np.isin(D["year"], a.train)
    tr, te = np.where(train & np.isin(D["hour"], a.hours))[0], np.where((D["year"] == a.year) & (D["hour"] == 3))[0]
    print(f"{len(tr)} times of {a.train} fitted, {len(te)} of {a.year} read; {F.n_c} conditions", flush=True)
    begun = torch.load(os.path.join(out, f"{a.begin}.pt"), map_location="cpu", weights_only=False) if a.begin else {}
    nets = F.panel(tr, begun.get("state"))
    said, res = F.said(nets, tr), {}
    some = np.arange(0, len(tr), max(1, len(tr) // 500))
    res["fitted"] = tell("fitted days", D, said[some], tr[some])
    res[str(a.year)] = tell(f"{a.year}, unseen", D, F.said(nets, te), te)
    reach = np.quantile(said[some].astype(np.float32).transpose(1, 0, 2, 3).reshape(2 * F.K, -1), [0.0005, 0.9995], axis=1)
    np.clip(said, reach[0][None, :, None, None], reach[1][None, :, None, None], out=said)
    F.draws(nets, tr, said)
    nets.panel.half = nets.flow.half = False
    if a.times:
        nets.reach = torch.as_tensor(reach, dtype=torch.float32)[:, None, :, None, None]
        keep["seeds"] = sow(a, D, F, nets, a.hours, keep, begun.get("seeds"))
        keep.update(depths(a, D, F, nets, keep, a.hours, keep["seeds"]))
        nets.reach = None
    ck = {**{k: v for k, v in keep.items() if k != "rows"}, "rows": json.dumps(keep["rows"]), "state": nets.state_dict(), "n_c": F.n_c, "K": F.K, "width": a.width, "blocks": a.blocks, "reach": reach, "steps": a.steps,
          "collection": a.collection, "train": a.train, "hours": a.hours, "step": a.step}
    torch.save(ck, os.path.join(out, f"{a.name}.pt"))
    json.dump(res, open(os.path.join(out, f"{a.name}.json"), "w"), indent=1)
    (score if a.step == 24 else chain)(a, D, F.S, res)


def score(a, D, S, res):
    """The draws of the fitted board on the unseen year, the true states given."""
    import torch
    from ncore.stochastic.refined import RefinedBoard
    R = RefinedBoard(os.path.join(ROOT, a.out_dir, f"{a.name}.pt"))
    R.nets.panel.half = R.nets.flow.half = True
    te = np.where((D["year"] == a.year) & (D["hour"] == 3))[0][: a.days]
    M, K, w, gen = a.members, R.K, D["w"], torch.Generator().manual_seed(a.seed)
    past = np.where(np.isin(D["year"], a.train) & (D["hour"] == 3))[0]
    cut = np.array([np.quantile(v[v > 0], 0.8) for v in (D["z"][past] * keep_unit(R) + np.tensordot(S[past], R.clim, 1)).transpose(1, 0, 2, 3).reshape(K, -1)])[None, :, None, None]
    near = np.abs((D["doy"][past][None] - D["doy"][te][:, None] + 182) % 365 - 182) <= 10
    z, crps, place, share, was = None, np.zeros((2, K)), np.zeros((3, K)), np.zeros((2, 3, K)), [None, None]
    rng, q, t0, kept = np.random.default_rng(0), [[], []], time.time(), ([], [])
    for n, i in enumerate(te):
        c = torch.from_numpy(D["x"][i][None].astype(np.float32)).expand(M, -1, -1, -1)  # with the pairs the state has itself
        s = np.repeat(S[i][None], M, 0)
        z = R.told(c, torch.from_numpy(D["was"][i][None].astype(np.float32) * keep_unit(R) + np.tensordot(s[:1], R.clim, 1)).expand(M, -1, -1, -1).float() if z is None else z, s, gen)
        clim = np.tensordot(s[:1], R.clim, 1)[0]
        d, true = (z.numpy() - clim) / keep_unit(R)[0], D["z"][i].astype(np.float32)
        other = D["z"][rng.choice(past[near[n]], M)].astype(np.float32)
        for k, v in enumerate((d, other)):
            crps[k] += (dop.fair_crps(v, true) * w).mean((1, 2)) / len(te)
        m = d.mean(0)
        place += np.stack([(m * true * w).mean((1, 2)), (m * m * w).mean((1, 2)), (true * true * w).mean((1, 2))])
        for k, v in enumerate((true[None] * keep_unit(R) + clim, z.numpy())):
            deep = v >= cut
            if was[k] is not None:
                f = lambda b: (b * w).mean((0, 2, 3))  # noqa: E731
                share[k] += np.stack([f(deep), f(deep & ~was[k]), f(was[k] & ~deep)])
            was[k] = deep
            kept[k].append(deep)
        if n % 20 == 0:
            q[0].append(true.ravel()[::7])
            q[1].append(d[0].ravel()[::7])
    res["draws"] = {"crps over the season's": (crps[0] / crps[1]).tolist(), "placed": (place[0] / np.sqrt(place[1] * place[2])).tolist(),
                    "held, born, gone (nature, drawn)": (share / np.maximum(share[:, :1], 1e-9) * np.array([1, 1, 1])[None, :, None]).tolist(), "deep": (share[:, 0] / (len(te) - 1)).tolist()}
    g = lambda v: f"vorticity {np.mean(v[:6]):.3f} temperature {np.mean(v[6:]):.3f}"  # noqa: E731
    print(f"{len(te)} days of {a.year} in a row, {M} members, the true states given ({time.time() - t0:.0f} s): CRPS over that of the season's boards {g(crps[0] / crps[1])}; correlation of the "
          f"members' mean with the truth {g(place[0] / np.sqrt(place[1] * place[2]))}")
    for k, name in enumerate(("nature", "drawn")):
        print(f"  {name}: area with deep pairs {g(share[k, 0] / (len(te) - 1))}; new after a day {g(share[k, 1] / share[k, 0])}; gone after a day {g(share[k, 2] / share[k, 0])}")
    law = combined(np.concatenate(kept[0]), np.stack(kept[1]), (1,))
    print("  the law of the combinations, slope and correlation of the drawn on nature's: " + "; ".join(
        f"{b}, together {x[0]:.2f} {x[1]:.3f}, around {z[0]:.2f} {z[1]:.3f}, a day later {y[0]:.2f} {y[1]:.3f}" for (_, b), (x, y, z) in law.items()))
    lv = (0.05, 0.25, 0.5, 0.75, 0.9, 0.99)
    print("  quantiles " + " ".join(str(v) for v in lv) + ": nature " + " ".join(f"{v:.2f}" for v in np.quantile(np.concatenate(q[0]), lv)) + ", drawn "
          + " ".join(f"{v:.2f}" for v in np.quantile(np.concatenate(q[1]), lv)), flush=True)
    json.dump(res, open(os.path.join(ROOT, a.out_dir, f"{a.name}.json"), "w"), indent=1)


def combined(true, drawn, lags):
    """Are the deep pairs of a chain bound to each other, and to those of the times before, as nature's are? ``true`` [T, K, H, W], ``drawn`` [T, M, K,
    H, W] of zeros and ones → {(lag in steps, belt): [slope, correlation] of "together", "follows" and "around"} (``board_combinations.py``)."""
    out = {}
    true, drawn = (bc.as_kinds(v).astype(np.float32) for v in (true, drawn))
    for b, area in bc.belts(true.shape[-2]).items():
        for n in lags:
            nature, own = ((*bc.law(x, y, area), bc.around(y, area)) for x, y in ((true[:-n], true[n:]), (v.reshape(-1, *true.shape[1:]) for v in (drawn[:-n], drawn[n:]))))
            out[n, b] = [bc.beside(u, v) for u, v in zip(own, nature)]
    return out


def chain(a, D, S, res):
    """The board in steps of six hours on the unseen year, the true states given: a chain through its first ``--days`` days, in which every
    board goes on from the one drawn before; how many of its deep pairs are new or gone after 6, 12, 18, 24 hours, beside nature's. And short
    chains from true boards: how long what is known of the start's pairs tells of the next."""
    import torch
    from ncore.stochastic.refined import RefinedBoard
    R = RefinedBoard(os.path.join(ROOT, a.out_dir, f"{a.name}.pt"))
    R.nets.panel.half = R.nets.flow.half = True
    days = np.where(D["year"][D["hour"] == 3] == a.year)[0]
    at = {h: np.where(D["hour"] == h)[0] for h in range(4)}
    M, K, w, unit, gen = a.members, R.K, D["w"], keep_unit(R), torch.Generator().manual_seed(a.seed)
    true = lambda i, h: D["z"][at[h][i]].astype(np.float32) * unit + np.tensordot(S[at[h][i]], R.clim[h], 1).astype(np.float32)  # noqa: E731
    past = np.where(np.isin(D["year"][at[3]], a.train))[0]
    cut = np.array([np.quantile(v[v > 0], 0.8) for v in true(past, 3).transpose(1, 0, 2, 3).reshape(K, -1)], np.float32)[:, None, None]
    winds = R.motion.wind_unit

    def on(z, i, h):
        """The boards [n, K, H, W] after those ``z`` of six hours before, at the hour ``h`` of the days ``i`` [n]; as chains with their places."""
        j = at[h][i]
        blow = torch.from_numpy(D["was"][j][:, 2 * K: 2 * K + 6].astype(np.float32)) * winds
        return R.goes_on(torch.from_numpy(D["x"][j].astype(np.float32)), blow, z, S[j], gen, hour=h)

    def begun(i):
        """The boards of the analyses at the ends of the days ``i``."""
        z, j = torch.from_numpy(true(i, 3)), at[3][i]
        if not R.placed:
            return z
        ends = [dt.date(int(y), 1, 1) + dt.timedelta(days=int(d) + 1) for y, d in zip(D["year"][j], D["doy"][j])]
        return torch.cat([z, torch.from_numpy(dn.place_channels(SimpleNamespace(board=a.board), ends, 0)).float()], 1)

    t0, back = time.time(), 5
    z = begun(days[:1] - 1).expand(M, -1, -1, -1) if days[0] else None
    area, was, born, gone, place, crps = np.zeros((2, K)), ([], []), np.zeros((2, back, K)), np.zeros((2, back, K)), np.zeros((3, K)), np.zeros((2, K))
    rng, mean = np.random.default_rng(0), lambda b: (b * w).mean((-2, -1))
    near = np.abs((D["doy"][at[3]][past][None] - D["doy"][at[3]][days][:, None] + 182) % 365 - 182) <= 10
    steps, kept = [(n, h) for n in range(min(a.days, len(days))) for h in range(4)], ([], [])
    for n, h in steps:
        i = np.repeat(days[n], M)
        z = on(z, i, h)
        c = np.tensordot(S[at[h][i[:1]]], R.clim[h], 1).astype(np.float32)
        now = true(i[:1], h)
        own = z[:, :K].numpy()
        d, y = (own - c) / unit, (now - c) / unit
        other = D["z"][at[h][rng.choice(past[near[n]], M)]].astype(np.float32)
        crps += np.stack([mean(dop.fair_crps(v, y[0])) for v in (d, other)]) / len(steps)
        m = d.mean(0)
        place += np.stack([mean(m * y[0]), mean(m * m), mean(y[0] * y[0])])
        for k, v in enumerate((now, own)):
            deep = v >= cut
            area[k] += mean(deep).mean(0)
            for b, old in enumerate(reversed(was[k])):
                born[k, b] += mean(deep & ~old).mean(0)
                gone[k, b] += mean(old & ~deep).mean(0)
            was[k].append(deep)
            del was[k][: -back]
            kept[k].append(deep)
    t1 = time.time()
    g = lambda v: f"{np.mean(v[:6]):.3f} {np.mean(v[6:]):.3f}"  # noqa: E731
    count = np.array([len(steps) - 1 - b for b in range(back)])[None, :, None] / len(steps)
    born, gone = born / area[:, None] / count, gone / area[:, None] / count
    print(f"{len(steps) // 4} days of {a.year} in steps of six hours, {M} members, the true states given ({t1 - t0:.0f} s); vorticity and temperature: CRPS over that of the season's "
          f"boards {g(crps[0] / crps[1])}; correlation of the members' mean with the truth {g(place[0] / np.sqrt(place[1] * place[2]))}")
    for k, name in enumerate(("nature", "drawn")):
        print(f"  {name}: area with deep pairs {g(area[k] / len(steps))}; new after " + ", ".join(f"{6 * (b + 1)} h {g(born[k, b])}" for b in range(back))
              + "; gone after 6 h " + g(gone[k, 0]))
    law = combined(np.concatenate(kept[0]), np.stack(kept[1]), (1, 4))
    print("  the law of the combinations, slope and correlation of the drawn on nature's: " + "; ".join(
        f"{b}, {what} {v[0]:.2f} {v[1]:.3f}" for (n, b), (x, y, z) in law.items() for what, v in (("together", x), ("around", z)) * (n == 1) + ((f"{6 * n} h later", y),)))
    # from true boards
    starts = days[1:][:: max(1, len(days) // 40)]
    starts, told = starts[starts + 1 < len(at[3])], []
    z = begun(starts - 1).repeat_interleave(M, 0)
    for n in range(8):
        h, i = n % 4, starts + n // 4
        z = on(z, np.repeat(i, M), h)
        y = D["z"][at[h][i]].astype(np.float32)
        d = (z[:, :K].numpy() - np.tensordot(S[at[h][np.repeat(i, M)]], R.clim[h], 1)) / unit
        d = d.reshape(len(i), M, *d.shape[1:]).mean(1)
        told.append(mean(d * y).mean(0) / np.sqrt(mean(d * d).mean(0) * mean(y * y).mean(0)))
    print("  the members' mean and the truth, 6, 12 … 48 h after a true board: " + ", ".join(g(v) for v in told), flush=True)
    res["chain"] = {"crps over the season's": (crps[0] / crps[1]).tolist(), "placed": (place[0] / np.sqrt(place[1] * place[2])).tolist(), "area": (area / len(steps)).tolist(),
                    "born": born.tolist(), "gone": gone.tolist(), "law": {f"{6 * n} h, {b}": v for (n, b), v in law.items()}, "after a true board": np.array(told).tolist()}
    json.dump(res, open(os.path.join(ROOT, a.out_dir, f"{a.name}.json"), "w"), indent=1)


def keep_unit(R):
    return R.unit.numpy()


def test(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ck = torch.load(os.path.join(ROOT, a.out_dir, f"{a.name}.pt"), map_location="cpu", weights_only=False)
    a.collection, a.train, a.step, a.exact = ck["collection"], ck["train"], ck.get("step", 24), "chain" in ck.get("motion", {})
    D, _ = pairs_of(a, [3] if a.step == 24 else [0, 1, 2, 3])
    (score if a.step == 24 else chain)(a, D, season(D["doy"]), json.load(open(os.path.join(ROOT, a.out_dir, f"{a.name}.json"))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pairs", "fit", "seeds", "bonds", "test"])
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--fine", default="data/era5_1p5_topo", help="for the refined grid's points (static.npz)")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--hours", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--step", type=int, choices=[6, 24], default=24, help="fit: hours from one board to the next; with 6 the wind carries it (``refined.Motion``)")
    ap.add_argument("--exact", action="store_true", help="with --step 6: the board is a chain, its pairs go with the wind from their exact places (``chain.Chain``)")
    ap.add_argument("--spread", type=float, default=90.0, help="with --exact: km, how far around where the wind takes it a pair is expected")
    ap.add_argument("--costs", default="runs/topo/chains/costs.npz", help="with --exact: of the combinations (``pair_chains.py learn``)")
    ap.add_argument("--open", type=float, default=0.0, help="with --exact: the chain is open (``chain.Chain``), and at this share of the fitted times the wind's part of what the "
                    "networks are told is what a forecast's own chain would know (``pair_chains.py open``), not what the exact places tell")
    ap.add_argument("--bonds", help="with --exact, or mode bonds: what holds near pairs at their places (``pair_chains.py bonds``)")
    ap.add_argument("--sweeps", type=int, default=2, help="with --bonds: how often every pair looks for its place")
    ap.add_argument("--begin", help="fit: the networks and the seeds go on from those of this board, which is told of the same things")
    ap.add_argument("--name", default="z1")
    ap.add_argument("--to", help="seeds, bonds: the name of the file with them")
    ap.add_argument("--times", type=int, default=640, help="how many times of the fitted years are drawn for the noise's ``sow`` (0: every kind by itself)")
    ap.add_argument("--rounds", type=int, default=5, help="how often the seeds are moved")
    ap.add_argument("--on", action="store_true", help="seeds: go on from the seeds that are there")
    ap.add_argument("--ruled", type=int, default=1600, help="with --step 6: how many times of the fitted years are drawn for ``refined.Kept`` or ``refined.Arranged``")
    ap.add_argument("--many", type=int, default=1, help="with --step 6: so many boards are drawn beside each other, and their pairs are combined within the networks' probabilities "
                    "(``refined.Arranged``); 1: ``refined.Kept``")
    ap.add_argument("--reach", type=float, default=4000.0, help="km: pairs farther apart are not bound by the seeds")
    ap.add_argument("--out-dir", default="runs/topo/day_operator")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=5, help="of the panel's networks")
    ap.add_argument("--flow-epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--precision", type=float, default=0.5, help="weight of the size's part of the panel's loss")
    ap.add_argument("--forget", type=float, default=0.1, help="share of the times from which the board of the day before is withheld")
    ap.add_argument("--steps", type=int, default=4, help="of the flow")
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--days", type=int, default=120, help="of the unseen year, in a row, for the draws")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"pairs": lambda a: pairs_of(a, a.hours), "fit": fit, "seeds": seeds, "bonds": bonded, "test": test}[a.mode](a)


if __name__ == "__main__":
    main()
