"""Panel 1 at the day's end: what the annihilation leaves, its mean and its precision as functions of the state (design.md §65.32).

What the errors leave when the part linear in the forecast, its start and what the day before needed is taken off
(``day_annihilation.py --last --keep``) is what the coarse grid cannot say linearly. This network reads the state the day starts
from, the one it arrives at and what the day before needed and gives, for the 27 rows of the day's end (what the next day sets out from) and of the mean of the day (what is handed out),

    m(state): the mean of what is left, which is added, and
    σ(state): its size in every cell, the precision of the measure from which the operator draws the rest.

    python scripts/topo/day_end.py fit --left f5 --name e1        # fitted on 2013–2016, read on 2017
    python scripts/topo/day_end.py predict --left f5 --name e1    # m and σ for all days, for the operator's fit
    python scripts/topo/day_end.py together --left f5 --panels e1 e1w --name e1c    # several networks as one panel, after their predict
    python scripts/topo/day_end.py creation --left f5 --panel e1 --world runs/topo/f5.arg --name c1    # the Gaussian creation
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
import day_net as dn  # noqa: E402
from day_annihilation import BANDS, groups  # noqa: E402
from ncore.stochastic.panel import Mirror, both_views, each, earlier_signs, fixed_channels, grid_to_cells, limits, network, placed, season, start_signs, widened  # noqa: E402

ROOT = df.ROOT
WHAT = ("day's end", "mean of the day")


class Days:
    """The days of a collection with what is left of them: ``w`` [T, 2P, M] (day's end, mean of the day), the state the day
    arrives at once the annihilation has acted, ``arrival`` [T, P, M], and what the day before needed at its end, ``last``
    [T, P, M] (0 on days without one), both anomalies from their yearly cycles."""

    def __init__(self, a):
        self.z = z = df.load(a.collection, ())
        self.dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
        self.doy = np.array([d.timetuple().tm_yday - 1 for d in self.dates])
        self.train = np.array([d.year in a.train for d in self.dates])
        left = np.load(os.path.join(ROOT, a.collection, f"left_{a.left}.npy"), mmap_mode="c")  # what is written to it stays in memory
        T, H, P, M = left.shape
        if H == 2:  # day's end, mean of the day
            self.w = left.reshape(T, 2 * P, M)
        else:  # from before that was all that is kept: the four hours
            self.w = np.empty((T, 2 * P, M), np.float32)
            for i in np.array_split(np.arange(T), -(-T // 64)):
                x = np.asarray(left[i])
                self.w[i, :P], self.w[i, P:] = x[:, 3], x.mean(1)
        vapour = P > z["rows"]["lnps"][1]  # the annihilation had rows for the humidity
        o, self.rows = df.rows_of(a.collection, "truth", 3, vapour)
        df.yearly(o, season(self.doy).astype(np.float64), self.train)
        self.arrival = np.subtract(o, self.w[:, :P], out=o)
        e = df.rows_of(a.collection, "err", 3, vapour)[0]
        df.yearly(e, season(self.doy).astype(np.float64), self.train)
        at = {d: i for i, d in enumerate(self.dates)}
        before = np.array([at.get(d - dt.timedelta(days=1), -1) for d in self.dates])
        self.last = shifted(e, before)
        self.P, self.M, self.deg = P, M, z["deg"]
        st = np.load(os.path.join(ROOT, a.starts, "static.npz"))
        self.st, self.lat, self.lon = st, st["lat"].astype(float), st["lon"].astype(float)
        xyz, faces = dn.sphere(z["inv"].shape[1])
        self.xyz = xyz
        self.cells_to_grid = dn.cells_to_grid(xyz, faces, self.lat, self.lon)
        self.to_grid = (z["inv"] @ self.cells_to_grid.T).astype(np.float32)  # [M, H · W]
        self.to_modes = (grid_to_cells(self.lat, self.lon, xyz).T @ z["fwd"]).astype(np.float32)  # [H · W, M]
        self.area = float((z["fwd"].sum(0, dtype=np.float64) ** 2).sum())
        self.size = np.sqrt(np.einsum("tpm,tpm->tp", self.w, self.w)[self.train].astype(np.float64).mean(0))  # [2P], norm in the modes


def shifted(e, before):
    """e [T, …] → e[before], and 0 where ``before`` is below 0, in the memory of ``e``."""
    at = np.arange(len(e))
    late = np.where(before > at)[0]  # a unit of years may come after a later one
    kept = e[before[late]]
    for i in np.array_split(at, -(-len(e) // 64))[::-1]:
        e[i] = e[before[i]] * (before[i] >= 0).reshape(-1, *[1] * (e.ndim - 1))
    e[late] = kept
    return e


def channels(a, D):
    """[T, C, H, W] (half precision): the start's channels, and the rows of the arrival and of what the day before needed in
    units of their size."""
    x, keep = dn.start_set(a, D.dates, D.train, D.st, room=2 * D.P)
    n, P, keep = x.shape[1] - 2 * D.P, D.P, {"start": keep}
    parts = {"start": slice(0, n), "arrival": slice(n, n + P), "last": slice(n + P, n + 2 * P)}
    for k in ("arrival", "last"):
        v = getattr(D, k)
        s = np.sqrt(np.einsum("tpm,tpm->tp", v, v)[D.train].astype(np.float64).mean(0) / D.area).astype(np.float32)
        for i in np.array_split(np.arange(len(x)), -(-len(x) // 64)):
            x[i, parts[k]] = ((v[i] @ D.to_grid) / s[None, :, None]).reshape(len(i), P, len(D.lat), len(D.lon))
        keep[k] = s
        setattr(D, k, None)  # done with: gigabytes
    on = np.where(D.train)[0]
    keep["limit"] = {k: np.max([limits(x[i][:, q]) for i in np.array_split(on, -(-len(on) // 256))], 0) for k, q in parts.items()}
    return x, keep


def signs(rows, P):
    return np.where(np.arange(P) < rows["zeta"][1], -1.0, 1.0)


def height(a, D, lev=500.0, days=120):
    """[P]: the weights of the temperature's rows and of ln p_s in the height of ``lev`` hPa (hydrostatic, so one set for the
    sphere), read off the collected errors of the mean of the day by least squares, and the share of them it explains."""
    z = df.load(a.collection, ())
    take = lambda v: np.asarray(v[:: max(1, len(v) // max(1, days // 8))], np.float32)  # noqa: E731
    x, y = [], []
    for p in df.parts(a.collection):
        done = json.load(open(os.path.join(p, "state.json")))["done"]
        (e, unit), (g, _), (c, less) = (df.stored(p, k) for k in ("err", "err_grid", "balance"))
        b = np.load(os.path.join(p, "basis.npz"), allow_pickle=True)
        # of what the core hands out, as the grid's: without what the balance took from the start
        x.append((take(e[:done]).mean(1) * np.float32(unit) - take(c[:done]) * np.float32(less)) @ (b["inv"] @ D.cells_to_grid.T).astype(np.float32))
        y.append(take(g[:done, list(df.FIELDS).index(f"z{lev:.0f}")]))
    x, y = np.concatenate(x), np.concatenate(y)
    k = [i for f in ("temp", "lnps") for i in range(*z["rows"][f])]
    w = np.repeat(np.cos(np.deg2rad(D.lat)), len(D.lon))
    u, v = x[:, k].transpose(1, 0, 2).astype(np.float64), y.reshape(len(y), -1).astype(np.float64)
    c = np.linalg.solve(np.einsum("itg,jtg,g->ij", u, u, w, optimize=True), np.einsum("itg,tg,g->i", u, v, w, optimize=True))
    left = v - np.tensordot(c, u, 1)
    out = np.zeros(D.P)
    out[k] = c
    return out, 1 - float((left**2 * w).sum() / (v**2 * w).sum())


def soon(x, i):
    """Tells the arrays on the disk which days will be asked for (``day_units.Files``); others are there already."""
    if hasattr(x, "ahead"):
        x.ahead(i)


class Earlier:
    """The maps ``X`` of the days ``D`` with those of the six hours before the start behind them (``day_units.py earlier``), in units of ``size`` (without one:
    their rms over the days ``days``), and one that says whether they are known: all 0 on a day that has none, as on the days of a forecast that do not
    set out from an analysis (``panel.EndPanel``). ``hide`` [T]: how likely a day is shown without its own, so that one network learns to do without them too."""

    def __init__(self, X, D, size=None, days=None):
        self.X, self.at, self.hide, (H, W) = X, getattr(X, "at", None), np.zeros(len(X)), X.shape[2:]
        self.files, self.where = getattr(D, "earlier", (None, np.full(len(X), -1)))
        if size is None:
            some, w = self.where[days][self.where[days] >= 0], np.cos(np.deg2rad(D.lat))[:, None]
            some = some[:: max(1, len(some) // 1024)]
            size = np.sqrt(sum((self.files[k] ** 2 * w).sum((0, 2, 3), dtype=np.float64) for k in np.array_split(some, -(-len(some) // 64))) / (len(some) * W * w.sum()))
        self.size = np.asarray(size, np.float32)
        self.sign = earlier_signs((len(self.size) - 1) // 5)
        self.shape = (len(X), X.shape[1] + len(self.sign), H, W)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        import torch
        i = np.asarray(i)
        x = self.X[i].astype(np.float32)
        more, on = np.zeros((len(i), len(self.sign), *x.shape[2:]), np.float32), np.where((self.where[i] >= 0) & (torch.rand(len(i)).numpy() >= self.hide[i]))[0]
        if len(on):
            more[on, :-1], more[on, -1] = self.files[self.where[i[on]]] / self.size[:, None, None], 1
        return np.concatenate([x, more], 1)

    def ahead(self, i):
        soon(self.X, i)
        soon(self.files, self.where[i][self.where[i] >= 0])


class Remade:
    """The maps ``X`` of the days ``dates`` with the start's fine part, what the grid holds of it beyond the core's state, as a forecast of more
    than a day knows it (``fine.FinePart``): what the day before says of it, without what that leaves. ``files``: NAME.pt of the fine part and others
    of years that its fit has not seen (``fine_part.py tell``), beside each NAME_left.npy, what every one of its days left; ``keep``: the units of
    the maps; ``there``: the days whose day before is among those (another keeps nature's own fine part). ``draw``: with the rest of another day of
    the fit instead of its own, one of ``members`` whose sum is zero, as the fields have it."""

    def __init__(self, X, dates, files, keep, levels, draw=False, members=4, window=30, seed=0):
        import torch

        from ncore.stochastic.fine import FIELDS, SCALE
        from ncore.stochastic.panel import FULL
        self.X, self.at, self.shape, self.draw, self.M, self.window = X, getattr(X, "at", None), X.shape, draw, members, window
        self.left, self.rng, of = [np.load(os.path.splitext(f)[0] + "_left.npy", mmap_mode="r") for f in files], np.random.default_rng(seed), {}
        for k, f in enumerate(files):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            doy = np.asarray(ck["doy"])
            self.days = doy if k == 0 else self.days
            years = np.asarray(ck["train"])[np.cumsum(doy == 0) - 1]  # the days follow one another, year by year
            of.update({(int(y), int(d)): (k, j) for j, (y, d) in enumerate(zip(years, doy))})
        before = [d - dt.timedelta(days=1) for d in dates]
        self.day = [of.get((d.year, d.timetuple().tm_yday - 1)) for d in before]
        self.there, self.when = np.array([d is not None for d in self.day]), [d.timetuple().tm_yday - 1 for d in dates]
        L, lev = len(levels), [int(p) for p in levels]
        self.source, unit = [], []  # of every map of the start: which field of the fine part it holds, and that field's unit in the map's own
        for v in ("u", "v", "t", "q", "z", "sp"):
            f = FIELDS.index(v) * L
            for ks, sd in ((range(L if v != "sp" else 1), keep[v]["sd"]), ([lev.index(p) for p in FULL], keep[v]["full_sd"] if v in "uvtq" else ())):
                self.source += [f + k for k, _ in zip(ks, sd)]
                unit += [SCALE[v] / s for s in sd]
        self.unit = np.array(unit, np.float32)[:, None, None]

    def __len__(self):
        return len(self.X)

    def drawn(self, doy):
        near = np.where(np.abs((self.days - doy + 182) % 365 - 182) <= self.window)[0]
        e = np.stack([np.asarray(self.left[0][j, 1], np.float32) for j in self.rng.choice(near, self.M, replace=False)])
        return (e[0] - e.mean(0)) * np.sqrt(self.M / (self.M - 1))

    def __getitem__(self, i):
        i = np.asarray(i)
        x = self.X[i].astype(np.float32)
        for k, d in enumerate(i):
            if self.there[d]:
                f, j = self.day[d]
                other = (self.drawn((self.when[d] - 1) % 365) if self.draw else 0.0) - np.asarray(self.left[f][j, 1], np.float32)
                x[k, :len(self.source)] += other[self.source].reshape(-1, *self.shape[2:]) * self.unit
        return x


COUNTS = {"rows": {"rows": 1.0}, "scores": {"rows": 0.5, "wind": 0.2, "z500": 0.15, "sp": 0.15}}


class Counted:
    """What of the rows [B, 2P, M] the mean's loss is counted in, every quantity in units of what is left of it: "rows",
    each row as it is; "wind", the rotational wind, vorticity / √(n(n + 1)), which is made by the large scales where the
    vorticity is made by the small ones; "z500", the height of 500 hPa, to which the errors of all layers below add up; "sp".
    The network has finite years to learn from: what it is asked for in is what it learns first."""

    def __init__(self, a, D, share):
        import torch
        P, n, eye = D.P, D.deg.astype(np.float64), np.eye(2 * D.P)
        one, wind = np.ones(len(n)), np.where(n > 0, 1 / np.sqrt(np.maximum(n * (n + 1), 1)), 0)
        c, known = height(a, D)
        print(f"height of 500 hPa from the rows: {known:.3f} of its error's square", flush=True)
        both = np.zeros((2, 2 * P))
        both[0, :P] = both[1, P:] = c
        of = lambda f: eye[[h + k for h in (0, P) for k in range(*D.rows[f])]]  # noqa: E731
        self.what = {"rows": (eye, one), "wind": (of("zeta"), wind), "z500": (both, one), "sp": (of("lnps"), one)}
        self.what = {k: tuple(torch.tensor(v, dtype=torch.float32) for v in q) for k, q in self.what.items()}
        on, self.size, self.share = np.where(D.train)[0], {}, share
        for k, (C, f) in self.what.items():
            self.size[k] = sum(((C @ torch.from_numpy(D.w[i])) * f).double().square().sum(-1).sum(0) for i in np.array_split(on, -(-len(on) // 64))).float() / len(on)

    def left(self, r, names=None):
        """{quantity: its share that ``r`` leaves, the mean over days, rows and the day's end and mean}"""
        return {k: ((((self.what[k][0] @ r) * self.what[k][1]).square().sum(-1)) / self.size[k]).mean() for k in names or self.what}

    def on_grid(self, D, unit, target):
        """From here on ``self(r)`` takes maps r [B, 2P, H · W] in units of the rows ``unit`` [2P] instead of modes, and counts
        every quantity in units of what ``target`` [T, 2P, H · W] has of it. The projection on the modes took two thirds of the
        time of a fit. The way from the mesh to the grid and back smooths the small scales; the factors by degree that
        ``gain`` gives the network's mean undo it."""
        import torch
        cosw = np.cos(np.deg2rad(D.lat))
        self.area = torch.tensor(np.repeat(cosw / cosw.sum() / len(D.lon), len(D.lon)), dtype=torch.float32)  # [H · W], sums to 1
        self.maps = {}
        for k in self.share:
            C, f = self.what[k]
            rows = torch.where(C.abs().sum(0) > 0)[0]
            one = C.shape[0] == len(rows) and bool((C[:, rows] == torch.eye(len(rows))).all())  # nothing but some of the rows
            K = None if bool((f == 1).all()) else torch.tensor((D.to_modes * f.numpy()) @ D.to_grid)
            self.maps[k] = [rows, unit[rows] if one else C[:, rows] * unit[rows], one, K]
        on = np.where(D.train)[0]
        for k, q in self.maps.items():
            size = sum(self.square(k, torch.from_numpy(target[i]).float()).double().sum(0) for i in np.array_split(on, -(-len(on) // 64))) / len(on)
            q[1] = q[1] / (size.sqrt().float() if q[2] else size.sqrt().float()[:, None])
        return self

    def square(self, k, r):
        """[B, K]: the mean square over the sphere of the quantities ``k`` of the maps r."""
        rows, C, one, K = self.maps[k]
        x = r if len(rows) == r.shape[1] else r[:, rows]
        x = x * C[:, None] if one else C @ x
        return (x if K is None else x @ K).square() @ self.area

    def __call__(self, r):
        if not hasattr(self, "maps"):
            q = self.left(r, self.share)
            return sum(w * q[k] for k, w in self.share.items())
        return sum(w * self.square(k, r).mean() for k, w in self.share.items())


class Net:
    """The network with its inputs and units; ``ask`` gives m [B, 2P, M] in the modes and ln σ² [B, 2P, H · W] in units of
    the rows' size on the sphere. ``place``: a readout of every place's own (``by_place``)."""

    def __init__(self, D, X, width, blocks, drop, mirror=True, state=None, place=None):
        import torch
        self.t, self.D, self.X, self.place, self.deg = torch, D, X, place, torch.as_tensor(np.asarray(D.deg)).long()
        P = D.P
        self.net = network(X.shape[1] + 6, 4 * P, width, blocks, drop)
        if state is not None:
            self.net.load_state_dict(state)
        g = fixed_channels(D.st["land_sea_mask"], D.st["geopotential_at_surface"] / 9.81e3, D.st["lat"], len(D.lon))
        self.fixed, self.ang = torch.tensor(g)[None], season(D.doy)[:, 1:]
        self.sign = np.concatenate([start_signs(), signs(D.rows, P), signs(D.rows, P)])
        self.out = np.concatenate([np.tile(signs(D.rows, P), 2), np.ones(2 * P)])
        if hasattr(X, "sign"):  # other maps behind them, that say themselves how they look in the mirror (``Earlier``)
            self.sign = np.concatenate([self.sign, X.sign])
        self.mirror = Mirror(self.sign, self.out) if mirror else None
        self.unit = torch.tensor(D.size / D.area**0.5, dtype=torch.float32)[None, :, None]  # a row's rms on the sphere
        self.on = torch.tensor(D.deg > 0, dtype=torch.float32)
        self.to_modes, self.to_grid = torch.tensor(D.to_modes), torch.tensor(D.to_grid)

    def shown(self, i):
        """The maps [B, C, H, W] that the network is shown of the days ``i``."""
        t, (H, W), n = self.t, (len(self.D.lat), len(self.D.lon)), len(i)
        return t.cat([t.from_numpy(self.X[i]).float(), self.fixed.expand(n, -1, -1, -1), t.tensor(self.ang[i])[:, :, None, None].expand(n, 2, H, W)], 1)

    def said(self, i, turned=None):
        """The network's answer on the grid in units of the rows, the mean and ln σ² [B, 2P, H · W], and what the readout of every place's
        own adds to the mean, on the modes [B, 2P, M] (0 without one)."""
        x, more = self.shown(i), 0.0
        if self.mirror is None or turned is False:
            o = self.net(x)
        elif turned:
            o = self.mirror.back(self.net(self.mirror.into(x)))
        elif self.place is None:
            o = both_views(self.net, self.mirror, x)
        else:
            o, f = both_views(self.net, self.mirror, x, True)
            more = (placed(f, self.place) @ self.to_modes) * self.place["gain"][:, self.deg]
        return *o.flatten(2).split([2 * self.D.P, 2 * self.D.P], 1), more

    def maps(self, i, turned=None):
        """The mean and ln σ² [B, 2P, H · W] on the grid in units of the rows."""
        m, s, more = self.said(i, turned)
        return m if self.place is None or turned is not None else m + (more * self.on) @ self.to_grid, s

    def ask(self, i, turned=None):
        """The mean [B, 2P, M] on the modes, ln σ² [B, 2P, H · W] on the grid in units of the rows."""
        m, s, more = self.said(i, turned)
        return (m @ self.to_modes + more) * self.on * self.unit, s


def on_the_grid(D, N):
    """[T, 2P, H · W] (half precision): what is left of the days of ``D``, on the grid in units of its rows."""
    import torch
    target = np.empty((len(D.w), 2 * D.P, len(D.lat) * len(D.lon)), np.float16)
    for i in np.array_split(np.arange(len(target)), -(-len(target) // 32)):
        target[i] = (torch.from_numpy(D.w[i]) @ N.to_grid / N.unit).numpy()
    return target


def learn(a, N, count, target, tr, held, where=None):
    """Fits the network ``N`` to ``target`` [T, 2P, H · W] on the days ``tr`` and leaves it with the weights of the epoch that did
    best on the days ``held``; its loss there. Where a fit of the same ``a`` was stopped it goes on from the last epoch (<name>.part).
    ``a.batch``: the days a step sees, a number or several, each for its part of the epochs. A network that knows nothing yet gets on
    faster with many steps that see little, one that knows much with fewer that see more. ``where``: how much an error
    counts in the cells [K, H · W], and which of these maps [T] is a day's; without it 1 everywhere."""
    import torch
    from muon import paces, steps
    rng, aw, part = np.random.default_rng(a.seed), count.area, os.path.join(ROOT, a.out_dir, f"{a.name}.part")

    def loss(i, turned=None):
        m, s = N.maps(i, turned)
        r = torch.from_numpy(target[i]).float() - (m - (m @ aw)[..., None])
        w = 1.0 if where is None else torch.from_numpy(where[0][where[1][i]])[:, None]
        share = count(r * w)  # 1: nothing known
        nll = 0.5 * (((s + r.detach().square() * (-s).exp()) * w**2) @ aw).mean()  # 0.5: every cell and day the same size
        return share, nll

    lr = a.lr or 2e-3 * 64 / a.width
    opt = steps(N.net, a.steps, lr, a.decay, a.faster)
    sizes, ahead = paces(a.batch, a.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=sum(k * -(-len(tr) // b) for b, k in zip(sizes, ahead)), pct_start=0.2)

    def mean(ix):
        with torch.no_grad():
            s = [[float(v) * len(j) for v in loss(j)] for j in np.array_split(ix, -(-len(ix) // 32))]
        return np.sum(s, 0) / len(ix)

    best, state, first, t0, asked = 1e9, None, 0, time.time(), {**vars(a), "days": len(tr)}
    N.net.to(memory_format=torch.channels_last)
    if os.path.exists(part):
        was = torch.load(part, map_location="cpu", weights_only=False)
        if was["asked"] == asked:
            for k, x in (("net", N.net), ("opt", opt), ("sched", sched)):
                x.load_state_dict(was[k])
            rng.bit_generator.state, best, state, first = (was[k] for k in ("rng", "best", "state", "epochs"))
            torch.set_rng_state(was["torch"])
            print(f"  goes on after epoch {first}", flush=True)
    for ep in range(first, a.epochs):
        N.net.train()
        N.net.half = not a.full
        perm, seen = rng.permutation(tr), np.zeros(2)
        for j in range(0, len(perm), sizes[ep]):
            i, next_ = perm[j:j + sizes[ep]], perm[j and j + 64:j + 64 + sizes[ep]]
            soon(N.X, next_), soon(target, next_)
            opt.zero_grad()
            share, nll = loss(i, bool(rng.integers(2)))
            (share + a.precision * nll).backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(N.net.parameters(), 1.0)):
                opt.step()
                seen += np.array([share.item(), nll.item()]) * len(i)
            else:  # taken, this step would make every weight NaN
                print(f"  epoch {ep + 1}, step {j // sizes[ep]}: a gradient that is not finite, left out (share {share.item():.3g}, precision {nll.item():.3g})", flush=True)
            for _ in range(ahead[ep]):
                sched.step()
        N.net.eval()  # still in half precision: asked with four turns and both views, the held-out days would take longer than the fit
        val = mean(held)
        if not np.isfinite(val).all():
            raise FloatingPointError(f"the fit is lost in epoch {ep + 1}: held out {val}")
        if val[0] + a.precision * val[1] < best:
            best, state = val[0] + a.precision * val[1], {n: q.clone() for n, q in N.net.state_dict().items()}
        torch.save({"asked": asked, "net": N.net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state, "torch": torch.get_rng_state(),
                    "best": best, "state": state, "epochs": ep + 1}, part + ".new")
        os.replace(part + ".new", part)
        if ep % 3 == 2 or ep == 0:
            print(f"  epoch {ep + 1}: mean, share left: fitted {seen[0] / len(tr):.4f}, held out {val[0]:.4f} (1 = nothing known); precision, −ln p: "
                  f"{seen[1] / len(tr):.4f}, {val[1]:.4f} (0.5 = the same everywhere) ({time.time() - t0:.0f} s)", flush=True)
    os.remove(part)
    N.net.load_state_dict(state)
    N.net.eval()
    N.net.half = False
    return best


def written(a, D, N, keep, only):
    """The network of ``N`` in the file from which the core makes a panel (``panel.EndPanel``) and ``predict`` reads it."""
    import torch
    torch.save({"state": N.net.state_dict(), "cin": N.X.shape[1] + 6, "cout": 4 * D.P, "width": a.width, "blocks": a.blocks, "keep": keep, "xyz": D.xyz, "unit": N.unit[0, :, 0], "rows": D.rows,
                "cells_to_grid": D.cells_to_grid.astype(np.float32), "sign": N.sign, "out_signs": N.out, "lat": D.lat, "lon": D.lon, "land": D.st["land_sea_mask"], "height": D.st["geopotential_at_surface"] / 9.81e3,
                "left": a.left, "collection": a.collection, "train": a.train, "only": only, "place": N.place, "turns": N.net.turns, "earlier": {"size": N.X.size} if isinstance(N.X, Earlier) else None},
               os.path.join(ROOT, a.out_dir, f"{a.name}.pt"))


def known(D, X, ck, shown=True):
    """The network of the file ``ck`` as it is asked. One that reads the six hours before the start (``Earlier``) finds them with the days ``D``;
    ``shown``: False, it is asked without them, as on the later days of a forecast."""
    if ck.get("earlier") is not None:
        X = Earlier(X, D, ck["earlier"]["size"])
        X.hide[:] = not shown
    N = Net(D, X, ck["width"], ck["blocks"], 0.0, state=ck["state"], place=ck.get("place"))
    N.net.turns = ck.get("turns", 1)
    N.net.eval()
    return N


def alike(p, q):
    """Whether two nests of arrays hold the same numbers."""
    if isinstance(p, dict):
        return p.keys() == q.keys() and all(alike(p[k], q[k]) for k in p)
    return np.shape(p) == np.shape(q) and np.allclose(p, q, rtol=1e-3, atol=1e-3 * np.abs(q).max())


def begun(a, N, keep):
    """Gives ``N`` the weights of the network ``--begin``, which has to have been shown the same maps in the same units; the years it
    was fitted on. For ``Several`` networks ``--begin`` names each of them, and the years are those that any of them has seen."""
    import torch
    one, seen = isinstance(a.begin, str), set()
    for name, net, width, blocks in [(a.begin, N.net, a.width, a.blocks)] if one else zip(a.begin, N.net.nets, a.width, each(a.blocks, a.width), strict=True):
        ck = torch.load(os.path.join(ROOT, a.out_dir, f"{name}.pt"), map_location="cpu", weights_only=False)
        if (ck["width"], ck["blocks"], ck["rows"]) != (width, blocks, N.D.rows) or not alike(ck["keep"], keep) or not np.allclose(ck["unit"], N.unit[0, :, 0], rtol=1e-3):
            raise SystemExit(f"{name} is another network than the one asked for, or was shown its maps in other units")
        if ck.get("place") is not None:
            raise SystemExit(f"{name} has a readout of every place's own already")
        early, more = ck.get("earlier"), net.first.weight.shape[1] - ck["cin"]  # maps that it has not been shown yet
        if early is not None and not (isinstance(N.X, Earlier) and np.allclose(early["size"], N.X.size, rtol=1e-3)):
            raise SystemExit(f"{name} was shown the six hours before the start too, in units of its own")
        net.load_state_dict(widened(ck["state"], more) if more else ck["state"])
        net.turns = ck.get("turns", 1)
        seen |= set(ck.get("only") or ck["train"])
    return sorted(seen)


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    D = Days(a)
    X, keep = channels(a, D)
    P, year = D.P, np.array([d.year for d in D.dates])
    torch.manual_seed(a.seed)
    N = Net(D, X, a.width, a.blocks, a.drop)
    target = on_the_grid(D, N)
    count = Counted(a, D, COUNTS[a.counts]).on_grid(D, N.unit[0, :, 0], target)
    own, block = D.train & np.isin(year, a.only or a.train), np.isin(np.arange(len(year)), held_out(D))
    tr, held, te = np.where(own & ~block)[0], np.where(own & block)[0], np.where(year == a.year)[0]
    seen = begun(a, N, keep) if a.begin else []
    print(f"{len(tr)} days fitted, {len(held)} held out, {len(te)} read; {X.shape[1] + 6} channels" + (f"; from {a.begin}, fitted on {len(seen)} years" if seen else ""), flush=True)
    best = learn(a, N, count, target, tr, held)
    written(a, D, N, keep, sorted({*(a.only or a.train), *seen}))
    # on the unseen year
    with torch.no_grad():
        got = [N.ask(j) for j in np.array_split(te, -(-len(te) // 32))]
    m, s = np.concatenate([g[0].numpy() for g in got]), np.concatenate([g[1].numpy() for g in got])
    v, r = D.w[te], D.w[te] - m
    res = {"held": best, "share": {}, "counted": tell(a, D, N, count, {"held-out days": held, str(a.year): te})}
    print(f"{a.year}: share of what is left that stays after m, " + " | ".join(WHAT) + "   " + "   ".join(BANDS))
    for g, q in groups(D.rows):
        c = []
        for lo, hi in BANDS.values():
            sel = (D.deg >= lo) & (D.deg <= hi)
            pw = lambda x, q: (x[:, q][..., sel].astype(np.float64) ** 2).sum((0, 2))  # noqa: E731
            c.append([float((pw(r, k) / pw(v, k)).mean()) for k in (np.asarray(q), P + np.asarray(q))])
        res["share"][g] = c
        print(f"  {g:9s} " + "   ".join(f"{x:.3f} | {y:.3f}" for x, y in c))
    q = ((r @ D.to_grid) / N.unit.numpy()) ** 2
    aw = count.area.numpy()
    # the precision against the size that a place has in its season (a fit on the training years' q would do; here: of the row alone)
    print("precision: E[r² / σ²] over the days of a fifth of the cells, from the smallest σ to the largest, and σ² there in units of the row's")
    for g, k in groups(D.rows):
        for off, what in ((0, WHAT[0]),):
            k_ = off + np.asarray(k)
            sv, qv, av = np.exp(s[:, k_]).ravel(), q[:, k_].ravel(), np.broadcast_to(aw, q[:, k_].shape).ravel()
            order = np.argsort(sv)
            cut = np.searchsorted(np.cumsum(av[order]) / av.sum(), np.linspace(0, 1, 6)[1:-1])
            fifth = [np.average(np.stack([sv[o], qv[o], qv[o] / sv[o]]), axis=1, weights=av[o]) for o in np.split(order, cut)]
            print(f"  {g:9s} " + "  ".join(f"{f[0]:.2f} {f[1]:.2f}" for f in fifth) + f"  | all: r²/σ² {np.average(qv / sv, weights=av):.2f}")
    json.dump(res, open(os.path.join(out, f"{a.name}_{a.year}.json"), "w"), indent=1)


RIDGES = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2)


def by_place(N, count, target, ix, held) -> dict:
    """A readout of every place's own for the network ``N``, as ``panel.placed`` takes it: what the network leaves of the days ``ix``, which it must
    not have seen, regressed on the maps that its last layer reads. The common layer tells the places apart by land, height and latitude
    alone; what goes on in a storm track or behind a mountain has a law of its own. Every coefficient is held back by a ridge times what
    its map has at the place, for every row the one of ``RIDGES`` that leaves least of the days ``held``; and what these days say is right
    of every row and degree is the "gain" (at the small scales a place's own law holds more noise than law)."""
    import torch
    P, G = N.D.P, None

    def read(days):
        for i in np.array_split(days, -(-len(days) // 32)):
            o, f = both_views(N.net, N.mirror, N.shown(i), hidden=True)
            m = o.flatten(2)[:, : 2 * P]
            yield f.permute(2, 1, 0), (torch.from_numpy(target[i]).float() - (m - (m @ count.area)[..., None])).permute(2, 0, 1)  # [H · W, F + 1, B], [H · W, B, 2P]

    with torch.no_grad():
        for f, r in read(ix):
            if G is None:
                G, b = torch.zeros(len(f), f.shape[1], f.shape[1]), torch.zeros(len(f), f.shape[1], 2 * P)
            G.baddbmm_(f, f.transpose(1, 2))
            b.baddbmm_(f, r)
        unit = (G.diagonal(dim1=1, dim2=2).mean(0) / len(ix)).sqrt().clamp_min(1e-6)
        own, days = G.diagonal(dim1=1, dim2=2).clone(), [(f.half(), r.half()) for f, r in read(held)]
        W, w, least, ridge = torch.empty(b.shape, dtype=torch.float16), torch.empty_like(b), torch.full((2 * P,), torch.inf), torch.zeros(2 * P)
        for k in RIDGES:
            for c in torch.arange(len(G)).split(256):
                w[c] = torch.cholesky_solve(b[c], torch.linalg.cholesky(G[c] + torch.diag_embed(k * own[c] + 1e-6 * own[c].mean(1, keepdim=True))))
            left = 0.0
            for f, r in days:
                r = r.float() - f.float().transpose(1, 2) @ w
                left = left + ((r - torch.einsum("cbr,c->br", r, count.area)).square().sum(1) * count.area[:, None]).sum(0)
            better = left < least
            W[..., better], ridge[better], least[better] = (w[..., better] * unit[None, :, None]).half(), k, left[better]
        place = {"weight": W, "unit": unit, "ridge": ridge}
        d, r = (torch.cat([v @ N.to_modes for v in x]).numpy() for x in ((placed(f.float().permute(2, 1, 0), place) for f, _ in days), (r.float().permute(1, 2, 0) for _, r in days)))
        place["gain"] = torch.as_tensor(factors([d], r, N.D.deg)[0]).float()
    return place


def tell(a, D, N, count, days):
    """The share that the network's mean, with its factors by row and degree (``factors``) from the first of ``days``, leaves of
    every counted quantity, {name of the days: {quantity: share}}, printed."""
    import torch
    got, f = {}, None
    for name, ix in days.items():
        with torch.no_grad():
            m = np.concatenate([N.ask(j)[0].numpy() for j in np.array_split(ix, -(-len(ix) // 32))])
        f = factors([m], D.w[ix], D.deg)[0][:, D.deg].astype(np.float32) if f is None else f
        q = [[{k: float(v) * len(j) for k, v in count.left(torch.from_numpy(D.w[ix[j]] - x)).items()} for x in (m[j] * f, 0.0)] for j in np.array_split(np.arange(len(ix)), -(-len(ix) // 32))]
        got[name] = {k: sum(x[0][k] for x in q) / sum(x[1][k] for x in q) for k in count.what}
        print(f"share left by the mean, {name}: " + "  ".join(f"{k} {v:.4f}" for k, v in got[name].items()), flush=True)
    return got


def held_out(D):
    """The days of the fitting years that no network has seen: twelve days out of every ninety-six."""
    return np.where(D.train & ((np.arange(len(D.dates)) // 12) % 8 == 7))[0]


def unseen(D, only):
    """[T] of truths: the days that a network fitted on the years ``only`` has not been fitted on."""
    seen = D.train & np.isin([d.year for d in D.dates], only)
    seen[held_out(D)] = False
    return ~seen


def score(a):
    """The counted quantities' shares for a network that is there already (``--name``)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ck = torch.load(os.path.join(ROOT, a.out_dir, f"{a.name}.pt"), map_location="cpu", weights_only=False)
    D = Days(a)
    X, _ = channels(a, D)
    N = known(D, X, ck)
    tell(a, D, N, Counted(a, D, COUNTS[a.counts]), {"held-out days": held_out(D), str(a.year): np.where(np.array([d.year for d in D.dates]) == a.year)[0]})


def predict(a):
    """m [T, 2P, M] and ln σ² [T, 2P, H, W] of every day of the collection → <name>_mean.npy, <name>_lnvar.npy, both in half
    precision, the mean in units of its rows ("said", kept with the network; ``Told`` reads it). The mean of a
    row is fitted as a whole, so where a row has little (its largest scales) it may hold more of the network's noise than
    of what is there: every row and degree gets the factor that suits it best on the days of the fitting years that were
    held out ("gain", kept with the network). Kept too: how far its inputs and ln σ² went at every latitude in those years
    ("limit", "range"), which a forecast that has moved away from nature may not leave (``panel.EndPanel``). A network that was
    fitted on some of the years only (``--only``) is not asked about them: the others tell those days (``together``), and the
    files have holes there. ``--panels``: these networks one after the other, instead of ``--name``; ``--sized``: only these write the
    second file, half of the disk's room, and the others leave the size to them."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    D = Days(a)
    X, keep = channels(a, D)
    for name in a.panels or [a.name]:
        t0, a.name = time.time(), name
        print(f"{name}:", flush=True)
        asked(a, D, X, keep["limit"], a.sized is None or name in a.sized)
        print(f"({time.time() - t0:.0f} s)", flush=True)


def asked(a, D, X, limit, size: bool):
    """``predict`` for the network ``a.name``."""
    import torch
    out = os.path.join(ROOT, a.out_dir)
    ck = torch.load(os.path.join(out, f"{a.name}.pt"), map_location="cpu", weights_only=False)
    N = known(D, X, ck)
    T, H, W = len(D.dates), len(D.lat), len(D.lon)
    m = np.lib.format.open_memmap(os.path.join(out, f"{a.name}_mean.npy"), "w+", np.float16, (T, 2 * D.P, D.M))
    ck["said"] = (D.size / D.M**0.5).astype(np.float32)[:, None]  # what a mode of the row has
    s = None if not size else np.lib.format.open_memmap(os.path.join(out, f"{a.name}_lnvar.npy"), "w+", np.float16, (T, 2 * D.P, H, W))
    only = ck.get("only", a.train)
    days = np.where((unseen(D, only) | (set(only) == set(a.train))) & getattr(N.X, "there", True))[0]
    with torch.no_grad():
        for i in np.array_split(days, -(-len(days) // 32)):
            x, y = N.ask(i)
            m[i] = x.numpy() / ck["said"]
            if s is not None:
                s[i] = y.view(len(i), -1, H, W).numpy()
    ck["keep"]["limit"] = limit  # what the network has been shown, and what it answered
    if s is not None:
        s.flush()
        y = np.asarray(s[days[D.train[days]]], np.float32)
        ck["range"] = np.stack([y.min((0, 3)), y.max((0, 3))], -1)
    torch.save(ck, os.path.join(out, f"{a.name}.pt"))
    gain(a, D, m, days)


def factors(xs, w, deg):
    """[K, 2P, N + 1]: the factors of every row and degree, none below 0 or above 3, with which the sum of the K networks' means
    ``xs``, each [T, 2P, M], comes closest to what was left, ``w``, a degree together with its two neighbours. For one network:
    below 1 where its mean holds more of the network's noise than of what is there; above 1 at the small scales of a network
    that was fitted on the grid."""
    from scipy.optimize import nnls
    by = lambda v: np.stack([v[..., deg == n].astype(np.float64).sum((0, 2)) for n in range(int(deg.max()) + 1)], 1)  # noqa: E731
    near = lambda v: v + np.pad(v[:, 1:], ((0, 0), (0, 1))) + np.pad(v[:, :-1], ((0, 0), (1, 0)))  # noqa: E731
    G, b = np.array([[near(by(x * y)) for y in xs] for x in xs]), np.array([near(by(x * w)) for x in xs])
    f = np.zeros_like(b)
    for k, n in np.ndindex(b.shape[1:]):
        d = np.sqrt(np.diag(G[..., k, n]))
        if (d > 0).all():
            L = np.linalg.cholesky(G[..., k, n] / np.outer(d, d) + 1e-6 * np.eye(len(d)))
            f[:, k, n] = nnls(L.T, np.linalg.solve(L, b[:, k, n] / d))[0] / d
    return f.clip(0, 3)


class Told:
    """The mean [T, 2P, M] that ``predict`` has written for a network, read by the day."""

    def __init__(self, a, name):
        import torch
        out = os.path.join(ROOT, a.out_dir)
        self.m = np.load(os.path.join(out, f"{name}_mean.npy"), mmap_mode="r")
        self.unit = torch.load(os.path.join(out, f"{name}.pt"), map_location="cpu", weights_only=False)["said"]

    def __getitem__(self, i):
        return self.m[i] * self.unit


def gain(a, D, m, days):
    """The factors of a network's mean, kept with it and laid on what it says of the ``days``."""
    import torch
    file = os.path.join(ROOT, a.out_dir, f"{a.name}.pt")
    ck = torch.load(file, map_location="cpu", weights_only=False)
    held, told = np.intersect1d(held_out(D), days), Told(a, a.name)
    g = ck["gain"] = factors([told[held]], D.w[held], D.deg)[0]
    torch.save(ck, file)
    te = np.where(~D.train)[0]
    v, x = D.w[te], told[te]
    print(f"factor on the mean by row and degree (from {len(held)} held-out days) | share left on the {len(te)} other days without it → with it   " + "   ".join(BANDS))
    f = g[:, D.deg].astype(np.float32)
    for k, q in groups(D.rows):
        c = []
        for lo, hi in BANDS.values():
            sel = np.where((D.deg >= lo) & (D.deg <= hi))[0]
            y, u = v[:, q][..., sel], x[:, q][..., sel]
            pw = lambda z: (z.astype(np.float64) ** 2).sum((0, 2))  # noqa: E731
            c.append(f"{g[q][:, lo:hi + 1].mean():.2f} | {(pw(y - u) / pw(y)).mean():.3f} → {(pw(y - u * f[q][:, sel]) / pw(y)).mean():.3f}")
        print(f"  {k:9s} " + "   ".join(c), flush=True)
    for i in np.array_split(days, -(-len(days) // 64)):
        m[i] = m[i] * f
    m.flush()


def together(a):
    """Several networks (``--panels``, each after its ``predict``) as one panel: networks that were fitted for different things, or
    from other starting weights, are wrong in different places. The mean of a row and degree is the sum of theirs, each times the
    factor that suits the held-out days of the fitting years best (``factors``); ln σ² is the mean of theirs, of those that have
    told it (``predict --sized``). Writes <name>.pt
    (``panel.Panels``), <name>_mean.npy and <name>_lnvar.npy, and what is left on the other days by each and by all together.

    What a network leaves on the days that it was fitted on is not what it leaves on new ones: it has learnt some of their weather by
    heart, first of all the deep structures of the storms, and a creation that is fitted there makes them too weak. So where some of
    the networks have not seen a day (``--only``: each was fitted on a part of the years), the two files hold what these say of it.

    A network that has seen all the years knows more of a forecast to come than one that had to leave a part of them out, but cannot tell what a
    panel leaves of any of them. So the core may get networks of the first kind (``--core``), while the others stand in for them on their own days."""
    import torch
    out = os.path.join(ROOT, a.out_dir)
    D = Days(a)
    size = [os.path.join(out, f"{p}_lnvar.npy") for p in a.panels]
    m, s = [Told(a, p) for p in a.panels], [np.load(f, mmap_mode="r") if os.path.exists(f) else None for f in size]
    first = next(x for x in s if x is not None)
    held, te, apart = held_out(D), np.where(~D.train)[0], []
    only = [torch.load(os.path.join(out, f"{p}.pt"), map_location="cpu", weights_only=False).get("only", a.train) for p in a.panels]
    core = [j for j, p in enumerate(a.panels) if not a.core or p in a.core]
    g = factors([m[j][held] for j in core], D.w[held], D.deg)
    torch.save({"panels": [f"{a.panels[j]}.pt" for j in core], "weight": g, "sized": [s[j] is not None for j in core]}, os.path.join(out, f"{a.name}.pt"))
    M, V = (np.lib.format.open_memmap(os.path.join(out, f"{a.name}_{k}.npy"), "w+", t, x.shape) for k, t, x in (("mean", np.float32, D.w), ("lnvar", first.dtype, first)))
    f = g[:, :, D.deg].astype(np.float32)
    fresh = np.stack([unseen(D, q) for q in only])  # [K, T]
    part = ~fresh.all(0) & fresh.any(0)  # the days that some have seen and others have not
    for i in np.array_split(np.where(~part)[0], -(-int((~part).sum()) // 64)):
        M[i] = sum(m[j][i] * q for j, q in zip(core, f))
        V[i] = np.mean([s[j][i].astype(np.float32) for j in core if s[j] is not None], 0)
    for some in np.unique(fresh[:, part], axis=1).T:
        k, day = np.where(some)[0], np.where((fresh == some[:, None]).all(0))[0]
        q = factors([m[j][day[::2]] for j in k], D.w[day[::2]], D.deg)[:, :, D.deg].astype(np.float32)
        for i in np.array_split(day, -(-len(day) // 64)):
            M[i] = sum(m[j][i] * u for j, u in zip(k, q))
            V[i] = np.mean([s[j][i].astype(np.float32) for j in k if s[j] is not None], 0)
        print(f"{len(day)} days of {sorted({D.dates[i].year for i in day})} told by {', '.join(a.panels[j] for j in k)}")
        apart.append((f"{D.dates[day[0]].year}–{D.dates[day[-1]].year}", day, k))
    M.flush(), V.flush()
    print(f"factor of {', '.join(a.panels[j] for j in core)} by row and degree (from {len(held)} held-out days) | share left on the {len(te)} other days by each → by all together   " + "   ".join(BANDS))
    v, every = D.w[te], [x[te] for x in (*(m[j] for j in core), M)]
    for k, q in groups(D.rows):
        c = []
        for lo, hi in BANDS.values():
            sel = np.where((D.deg >= lo) & (D.deg <= hi))[0]
            y = v[:, q][..., sel]
            pw = lambda z: (z.astype(np.float64) ** 2).sum((0, 2))  # noqa: E731
            left = [(pw(y - x[:, q][..., sel]) / pw(y)).mean() for x in every]
            c.append(" ".join(f"{x[q][:, lo:hi + 1].mean():.2f}" for x in g) + " | " + " ".join(f"{x:.3f}" for x in left[:-1]) + f" → {left[-1]:.3f}")
        print(f"  {k:9s} " + "   ".join(c), flush=True)
    count = Counted(a, D, COUNTS[a.counts])
    for name, ix, told in (("held-out days", held, core), (str(a.year), te, core), *apart):
        for p, x in (*((a.panels[j], m[j]) for j in told), (a.name, M)):
            q = [{k: float(u) * len(j) for k, u in count.left(torch.from_numpy(D.w[j] - z)).items()} for j in np.array_split(ix, -(-len(ix) // 32)) for z in (np.asarray(x[j]), 0.0)]
            print(f"share left by the mean, {name}, {p}: " + "  ".join(f"{k} {sum(r[k] for r in q[::2]) / sum(r[k] for r in q[1::2]):.4f}" for k in count.what), flush=True)


def balanced(w, on, at, rows, z, S, ridge=1e-4):
    """(S, tie, lead): the covariance per degree of the vorticity's rows and that of what the other rows have beside what goes
    with the vorticity, ``tie`` [N + 1, 2P, 6 · 2L] (``day_operator.Creation``), by least squares per degree over the days
    ``on``; and what share of their variance goes with it, there and on the other days."""
    import torch
    from ncore.stochastic.annihilation import Blocks
    P = w.shape[1] // 2
    lead = [k + h for h in (0, P) for k in range(*rows["zeta"])]
    rest = [k for k in range(2 * P) if k not in lead]
    blocks, tie, S = Blocks(z["inv"], z["fwd"], z["deg"]), np.zeros((len(at), 2 * P, 6 * len(lead))), S.copy()
    sums = []
    for days in (np.where(on)[0], np.where(~on)[0]):
        G, H, E = np.zeros((len(at), 6 * len(lead), 6 * len(lead))), np.zeros((len(at), len(rest), 6 * len(lead))), np.zeros((len(at), len(rest), len(rest)))
        for i in np.array_split(days, -(-len(days) // 32)) if len(days) else []:
            b, y = blocks(torch.from_numpy(w[i][:, lead])).numpy(), w[i][:, rest]
            for n in range(1, len(at)):
                u, v = (q[..., at[n]].transpose(1, 0, 2).reshape(q.shape[1], -1).astype(np.float64) for q in (b, y))
                G[n], H[n], E[n] = G[n] + u @ u.T, H[n] + v @ u.T, E[n] + v @ v.T
        sums.append((G, H, E))
    (G, H, E), other = sums
    left = np.zeros((2, len(at), len(rest)))
    for n in range(1, len(at)):
        d = np.sqrt(np.diag(G[n])) + 1e-30
        B = np.linalg.solve(G[n] / np.outer(d, d) + ridge * np.eye(len(d)), (H[n] / d).T).T / d
        tie[n][rest] = B
        rem = lambda g, h, e: e - B @ h.T - h @ B.T + B @ g @ B.T  # noqa: E731, B023
        S[n][np.ix_(rest, lead)] = S[n][np.ix_(lead, rest)] = 0
        S[n][np.ix_(rest, rest)] = rem(G[n], H[n], E[n]) / (on.sum() * (at[n].stop - at[n].start))
        left[0, n], left[1, n] = np.diag(rem(G[n], H[n], E[n])), np.diag(rem(*(q[n] for q in other)))
    what = {f"{g}, {h}": [rest.index(k + i * P) for k in range(*rows[g])] for i, h in enumerate(("end", "mean")) for g in rows if g != "zeta"}
    for k, name in enumerate(("the days of the fit", "the other days")):
        e = np.stack([np.diag(q) for q in (E, other[2])[k]])
        print(f"share of the variance that goes with the created vorticity, {name}: " + "; ".join(
            f"{g} " + " ".join(f"{1 - left[k][lo:hi + 1][:, q].sum() / max(e[lo:hi + 1][:, q].sum(), 1e-300):.2f}" for lo, hi in BANDS.values()) for g, q in what.items()), flush=True)
    return S, tie, lead


def laws(w, on, at, rows, z, balance: bool, xyz=None, K: int = 0) -> dict:
    """The law of the draws, as ``day_operator.Creation`` takes it: from the rows w on the days ``on``. With ``K`` a covariance
    for every band of scales on so many places of the mesh ``xyz`` [V, 3] (``ncore.stochastic.places``)."""
    import torch
    from ncore.stochastic import places
    from ncore.stochastic.annihilation import Blocks
    S = np.zeros((len(at), w.shape[1], w.shape[1]))
    for n in range(1, len(at)):
        v = w[..., at[n]][on].astype(np.float64).transpose(1, 0, 2).reshape(w.shape[1], -1)
        S[n] = v @ v.T / v.shape[1]
    law = dict(zip(("S", "tie", "lead"), balanced(w, on, at, rows, z, S))) if balance else {"S": S}
    if not K:
        return law
    blocks = Blocks(z["inv"], z["fwd"], z["deg"])

    def beside(i):  # the rows without what goes with the vorticity
        x = w[i]
        if balance:
            b = blocks(torch.from_numpy(x[:, law["lead"]])).numpy()
            for n in range(1, len(at)):
                x[..., at[n]] -= law["tie"][n].astype(np.float32) @ b[..., at[n]]
        return x

    return {**law, **{f"places_{k}": v for k, v in places.fit(beside, np.where(on)[0], xyz, z["inv"], z["fwd"], z["deg"], K).items()}}


def heights(D, w, size, law, days):
    """Prints, by latitude and degree, the variance of what ``law`` draws over that of what the ``days`` really lacked (``w`` in units of
    ``size(i)`` [n, 2P, V]), at the end of the day: the heights of 500 hPa that temperature and surface pressure make (hydrostatic),
    and the temperature."""
    import torch
    from ncore.stochastic.day_operator import Creation
    P, z, lev = D.P, D.z, np.array([int(p) for p in D.z["levels"]])
    inv, fwd, la, t0, ps = z["inv"].astype(np.float32), z["fwd"].astype(np.float32), np.rad2deg(np.arcsin(D.xyz[:, 2])), D.rows["temp"][0], D.rows["lnps"][0]
    low = lev >= 500
    dlnp = np.zeros(len(lev))
    dlnp[low] = np.convolve(np.pad(np.diff(np.log(lev[low])), 1), [0.5, 0.5], "valid")
    draw = Creation.of(law)(torch.randn(len(days), 2 * P, len(D.deg), generator=torch.Generator().manual_seed(0))).numpy()
    belts = {"|φ| < 20°": np.abs(la) < 20, "30–60°": (np.abs(la) > 30) & (np.abs(la) < 60), "over 60°": np.abs(la) > 60}
    var = {}
    for k, i in enumerate(np.array_split(np.arange(len(days)), -(-len(days) // 32))):
        s = size(days[i])[:, :P]
        for name, x in (("nature", w[days[i]]), ("drawn", draw[i])):
            y = ((x[:, :P] @ inv) * s) @ fwd
            what = {"z500": 287.0 * (np.einsum("l,tlm->tm", dlnp, y[:, t0:t0 + len(lev)]) + 285.0 * y[:, ps]), "t850": y[:, t0 + list(lev).index(850)], "t500": y[:, t0 + list(lev).index(500)]}
            for v, c in what.items():
                for b, (lo, hi) in BANDS.items():
                    m = (D.deg >= lo) & (D.deg <= hi)
                    f = (c[:, m] @ inv[m]) ** 2
                    for r, on in belts.items():
                        var[name, v, r, b] = var.get((name, v, r, b), 0) + float(f[:, on].mean(1).sum())
    print("variance of what is created over what the days lacked, n " + " ".join(BANDS) + ": " + "; ".join(
        f"{v} {r} " + " ".join(f"{var['drawn', v, r, b] / max(var['nature', v, r, b], 1e-300):.2f}" for b in BANDS) for v in ("z500", "t850", "t500") for r in belts), flush=True)


def creation(a):
    """What is created at random: ŵ = (w − m) / σ, a Gaussian with one covariance S(n) for every degree over the rows of the
    day's end and of the mean of the day and with its memory from one day to the next. Without ``--panel`` m = 0 and σ = 1. What
    is left on the days that D and the panel were fitted on is less than on any other day, so those days are brought to the
    variance that the year ``--year`` has, row by row and degree by degree. Writes the operator's file and the world
    ``--name``: what a learned operator has to beat. ``--places``: a covariance
    for every place and band of scales instead of one per degree."""
    import torch
    from day_noise import tables_of
    from ncore.stochastic.annihilation import slices
    out = os.path.join(ROOT, a.out_dir)
    D = Days(a)
    z, at, P, w = D.z, slices(D.deg), D.P, D.w
    if a.panel:
        m, s = (np.load(os.path.join(out, f"{a.panel}_{k}.npy"), mmap_mode="r") for k in ("mean", "lnvar"))
        W = grid_to_cells(D.lat, D.lon, D.xyz).astype(np.float32)
        inv, fwd = z["inv"].astype(np.float32), z["fwd"].astype(np.float32)
        for i in np.array_split(np.arange(len(w)), -(-len(w) // 32)):
            size = np.exp(0.5 * (s[i].astype(np.float32).reshape(len(i), 2 * P, -1) @ W.T))
            w[i] = (((w[i] - m[i]) @ inv) / size) @ fwd
    year = np.array([d.year for d in D.dates])
    on = np.isin(year, a.on or a.train)
    if not a.on:
        size = lambda sel: np.stack([(w[sel][..., s].astype(np.float64) ** 2).mean((0, 2)) for s in at], 1)  # noqa: E731  [2P, N + 1]
        more = size(year == a.year)[:, 1:] / size(on)[:, 1:]
        k = np.ones(5) / 5  # five neighbouring degrees together
        more = np.stack([np.convolve(np.pad(v, 2, mode="edge"), k, "valid") for v in more])
        print(f"variance of {a.year} over that of the fitting years: " + "; ".join(
            f"{g} " + " ".join(f"{more[q][:, lo - 1:hi].mean():.2f}" for lo, hi in BANDS.values()) for g, q in groups(D.rows)))
        f = np.concatenate([np.ones((2 * P, 1)), more**0.5], 1)[:, D.deg].astype(np.float32)
        for i in np.array_split(np.where(on)[0], -(-int(on.sum()) // 64)):
            w[i] *= f
    pos = {d: i for i, d in enumerate(D.dates)}
    pair = np.array([(pos[d - dt.timedelta(days=1)], i) for i, d in enumerate(D.dates) if on[i] and d - dt.timedelta(days=1) in pos])
    lag, per = np.zeros((2, len(at))), np.zeros((2, 2 * P, len(at)))
    for n in range(1, len(at)):
        x = w[..., at[n]].astype(np.float64)
        d = (x[on] ** 2).mean((0, 2))
        for k, h in enumerate((slice(0, P), slice(P, 2 * P))):
            lag[k, n] = ((x[pair[:, 0]][:, h] * x[pair[:, 1]][:, h]).mean((0, 2)) / d[h]).mean()
        per[0, :, n], per[1, :, n] = d, (x[~on] ** 2).mean((0, 2)) if (~on).any() else np.nan

    drawn = laws(w, on, at, D.rows, z, a.balanced, D.xyz, a.places)
    print(f"fitted on {sorted(set(year[on].tolist()))}; variance on the other years over it: " + "; ".join(
        f"{g} " + " ".join(f"{np.mean([(per[1][q][:, lo:hi + 1] / per[0][q][:, lo:hi + 1]).mean() for q in [np.asarray(q)]]):.2f}" for lo, hi in BANDS.values())
        for g, q in groups(D.rows)))
    for k, h in enumerate(WHAT):
        print(f"correlation from one day to the next, {h}, degree 1 …: " + " ".join(f"{v:.2f}" for v in lag[k, 1:]))
    file = f"runs/topo/day_operator/{a.name}.pt"
    os.makedirs(os.path.join(ROOT, "runs/topo/day_operator"), exist_ok=True)
    keep = {**drawn, "lag1": lag.clip(0, 0.95), "inv": z["inv"], "deg": D.deg, "when": "end"}
    if a.panel:
        heights(D, w, lambda i: np.exp(0.5 * (s[i].astype(np.float32).reshape(len(i), 2 * P, -1) @ W.T)), keep, np.where(year == a.year)[0][::3])
    torch.save(keep, os.path.join(ROOT, file))
    if a.keep:  # for the operator's fit (day_operator.py --force)
        f = os.path.join(ROOT, a.collection, f"force_{a.name}")
        np.save(f + ".npy", w)
        np.savez(f + ".npz", **keep, P=P, train=a.train, left=a.left, panel=a.panel or "")
    _, js = tables_of(a.world)
    js["pi_field"]["noise"] = 0.0
    js["pi_field"].pop("creation_map", None)
    js.pop("energy_exchange", None)
    js["operator"] = {"file": file}
    if a.panel:
        js["end_panel"] = {"file": f"{a.out_dir}/{a.panel}.pt"}
    open(os.path.join(ROOT, f"runs/topo/{a.name}.arg"), "w").write(f"{a.name}={json.dumps(js)}")
    print(f"world → runs/topo/{a.name}.arg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "score", "predict", "together", "creation"])
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--left", default="f5")
    ap.add_argument("--name", default="e1")
    ap.add_argument("--out-dir", default="runs/topo/day_end")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--only", type=int, nargs="+", help="fit: the years among --train that the network sees")
    ap.add_argument("--begin", help="fit: go on from the weights of this network (one of many years, day_units.py) instead of from nothing")
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--balanced", action="store_true", help="creation: the temperature and pressure that go with the created vorticity are drawn with it")
    ap.add_argument("--places", type=int, default=0, help="creation: a covariance for every band of scales on so many places (162)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, help="fit: the largest step (default 2e-3 · 64 / width: without normalisation layers the largest stable one falls with the width)")
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--steps", choices=["adamw", "muon"], default="adamw", help="fit: how the network steps (muon.py)")
    ap.add_argument("--faster", type=float, default=1.0, help="fit: muon's orthogonal steps against --lr")
    ap.add_argument("--full", action="store_true", help="fit: single instead of half precision")
    ap.add_argument("--precision", type=float, default=0.5, help="weight of the precision's likelihood beside the mean's share")
    ap.add_argument("--counts", choices=sorted(COUNTS), default="rows", help="fit: what the mean's loss is counted in (``Counted``)")
    ap.add_argument("--panel", help="creation: the network whose mean and precision come first (its predict)")
    ap.add_argument("--panels", nargs="+", help="together: the networks that become one panel; predict: the networks that are asked")
    ap.add_argument("--world", default="runs/topo/f5.arg", help="creation: the world that takes it")
    ap.add_argument("--on", type=int, nargs="+", help="creation: the years its covariance is fitted on (default --train)")
    ap.add_argument("--core", nargs="+", help="together: those of the networks that the core gets (default all); the others only tell the days that these were fitted on")
    ap.add_argument("--sized", nargs="+", help="predict: the networks that tell the size too (default all)")
    ap.add_argument("--keep", action="store_true", help="creation: keep ŵ of all days, <collection>/force_<name>.npy")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"fit": fit, "score": score, "predict": predict, "together": together, "creation": creation}[a.mode](a)


if __name__ == "__main__":
    main()
