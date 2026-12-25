"""Panel 1 from many years: units of four years, one after the other on the disk (design.md §65.41).

What a network of panel 1 (``day_end.py``) still lacks is days to learn from: the share of the error it leaves falls with every unit
of four years. A unit's analyses, one-day forecasts and rows take 11 GB, thirty years of them fit neither on the disk nor in the
memory. What a fit reads of a day is half a megabyte: the maps the network is shown and the maps it is asked for, both in
bytes. So a unit is collected (``day_frame.py collect --compact``), turned into these two files here, and removed again.

The older units are for the networks alone. The annihilation, the yearly cycles and the units of the rows are those of the later
years (``--tables``, ``--like``), and no network that is fitted on the older units has seen a day of the later ones, so all of these tell
what the panel leaves of days it does not know, which is what the creation and the flow have to learn from (``day_end.py together``).

    python scripts/topo/day_units.py reference --collection runs/topo/frame/it1 --left f7 --train 2009 … 2016 --like e3an
    python scripts/topo/day_units.py make --collection runs/topo/frame/u3 --tables runs/topo/frame/pi_f7.pt --unit u3
    python scripts/topo/day_units.py check --unit u3 --nets e3an e3bn
    python scripts/topo/day_units.py in_bytes --units u4 u5    # units of before 12-25, written in half precision
    python scripts/topo/day_units.py earlier --units u3 u4    # how the analysis changed in the six hours before every start (§65.63)
    python scripts/topo/day_units.py make --collection runs/topo/frame/s2009 --starts data/era5_5p625_06utc_calm --hour 6 --apart held --unit s2009    # days that begin at another hour (§65.68)
    python scripts/topo/day_units.py fit --units u3 u4 --width 128 --counts scores --epochs 12 --name e4w
    python scripts/topo/day_units.py fit --units u3 u4 --begin e6w --earlier --hide .33 --epochs 12 --name e9w    # shown those six hours too
    python scripts/topo/day_units.py places --begin e3an e3aw --units u3 u4 --name q3a    # the last layer of both read as one, place by place
    python scripts/topo/day_units.py join --begin q8d e6d e8d --name e8c    # networks that have learnt all the years as one panel
    python scripts/topo/day_units.py join --begin e6a e6b q6a q6b --remade runs/topo/fine/g2.pt runs/topo/fine/g2_2017.pt --name e6l    # for later days
"""
from __future__ import annotations

import argparse
import datetime as dt
import mmap
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_end as de  # noqa: E402
import day_frame as df  # noqa: E402
from day_noise import offset_of, tables_of  # noqa: E402
from ncore.stochastic.panel import EARLIER, season, start_channels  # noqa: E402

ROOT = df.ROOT
STATIC = ("land_sea_mask", "geopotential_at_surface", "lat")
KEPT = ("P", "M", "rows", "deg", "size", "area", "lat", "lon", "to_modes", "to_grid", "cells_to_grid", "xyz")


def beside(file):
    """Where the sizes of a file in bytes are."""
    return str(file)[:-4] + ".size.npy"


class Bytes:
    """A file of maps [T, C, …] to be filled by the day, in whole numbers of one byte: 127 of them to the largest value of each map, so that the
    rounding is about a hundredth of what the map varies by. Half the room of half precision, on the disk and in the memory."""

    def __init__(self, file, shape):
        self.file, self.shape, self.v, self.size = file, shape, np.lib.format.open_memmap(file, "w+", np.int8, shape), np.ones(shape[:2], np.float32)

    def __setitem__(self, i, v):
        size = np.abs(v).reshape(*v.shape[:2], -1).max(-1).astype(np.float32) / 127
        self.size[i] = np.where(size > 0, size, 1)
        self.v[i] = np.rint(v / self.size[i].reshape(*size.shape, *[1] * (v.ndim - 2)))

    def flush(self):
        self.v.flush()
        np.save(beside(self.file), self.size)


class Files:
    """Arrays on the disk [T_k, …] read as one, by the day; those written as ``Bytes`` come back in their own units."""

    def __init__(self, files):
        self.m = [np.load(f, mmap_mode="r") for f in files]
        self.size = [np.load(beside(f)) if os.path.exists(beside(f)) else None for f in files]
        self.at = np.cumsum([0] + [len(m) for m in self.m])
        self.shape = (int(self.at[-1]), *self.m[0].shape[1:])
        self.dtype = self.m[0].dtype if all(s is None for s in self.size) else np.float32

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        i = np.asarray(i)
        out = np.empty((len(i), *self.shape[1:]), self.dtype)
        for k, (m, size) in enumerate(zip(self.m, self.size)):
            on = np.where((i >= self.at[k]) & (i < self.at[k + 1]))[0]
            order = on[np.argsort(i[on])]
            j = i[order] - self.at[k]
            out[order] = m[j] if size is None else m[j] * size[j].reshape(len(j), m.shape[1], *[1] * (m.ndim - 2))
        return out

    def ahead(self, i):
        """Asks the disk for the days ``i`` without waiting for them. All units together no longer fit into the memory, and a day that is read when it is needed is
        read page by page."""
        for k, m in enumerate(self.m):
            one = m.nbytes // len(m)
            for j in np.sort(i[(i >= self.at[k]) & (i < self.at[k + 1])]) - self.at[k]:
                at = m.offset % mmap.ALLOCATIONGRANULARITY + int(j) * one
                start = at - at % mmap.PAGESIZE
                m._mmap.madvise(mmap.MADV_WILLNEED, start, at + one - start)


class OnGrid:
    """Rows on the modes [T, K, M] as maps [T, K, H · W] in units of ``unit`` [K], made when a day is asked for."""

    def __init__(self, v, ref, unit):
        self.v, self.G, self.unit = v, ref["to_grid"], unit[:, None].astype(np.float32)

    def __getitem__(self, i):
        return (self.v[i] @ self.G) / self.unit


def begins(a, unit):
    """[T]: when the days of a unit begin (UTC)."""
    z = np.load(os.path.join(ROOT, a.units_dir, unit, "days.npz"))
    return z["dates"].astype("datetime64[h]") + np.timedelta64(int(z["hour"]) if "hour" in z.files else 18, "h")


def put(a, ref, unit, dates, arrival, last, w):
    """The files of a unit: X [T, C, H, W], what the network is shown (``day_end.channels``: the start's maps, the rows of the
    arrival and of what the day before needed), and target [T, 2P, H · W], what it is asked for. ``arrival``, ``last``, ``w``: the
    rows [T, …, M] on the modes. The days begin at ``--hour`` UTC of their dates."""
    out, H, W, keep = os.path.join(ROOT, a.units_dir, unit), len(ref["lat"]), len(ref["lon"]), ref["keep"]
    os.makedirs(out, exist_ok=True)
    maps = {(y, v): np.load(os.path.join(ROOT, a.starts, str(y), f"{v}.npy"), mmap_mode="r") for y in sorted({d.year for d in dates}) for v in keep["start"]}
    then = [OnGrid(arrival, ref, keep["arrival"]), OnGrid(last, ref, keep["last"])]
    left, X, target = OnGrid(w, ref, ref["size"] / ref["area"] ** 0.5), None, None
    for i in np.array_split(np.arange(len(dates)), -(-len(dates) // 64)):
        yday = [dates[k].timetuple().tm_yday - 1 for k in i]
        got = {v: np.stack([maps[dates[k].year, v][j] for k, j in zip(i, yday)]).astype(np.float32) for v in keep["start"]}
        x = np.concatenate([start_channels(got, season(yday), keep["start"], ref["levels"]), *(v[i].reshape(len(i), -1, H, W) for v in then)], 1)
        if X is None:
            X, target = (Bytes(os.path.join(out, f"{k}.npy"), (len(dates), *s)) for k, s in (("X", x.shape[1:]), ("target", (w.shape[1], H * W))))
        X[i], target[i] = x, left[i]
    X.flush(), target.flush()
    np.savez(os.path.join(out, "days.npz"), dates=np.array([d.isoformat() for d in dates]), hour=a.hour)
    print(f"{unit}: {len(dates)} days {dates[0]} … {dates[-1]}, X {X.shape}, target {target.shape}", flush=True)


def reference(a):
    """What the units have in common, from the later years' collection: the cycles and units of the maps, the rows, what the loss is
    counted in; two units to judge a fit by, the held-out days ("held") and the unseen year; and with ``--parts`` the later years
    themselves, in as many units as there are names, without the held-out days."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    D, like = de.Days(a), torch.load(os.path.join(ROOT, a.out_dir, f"{a.like}.pt"), map_location="cpu", weights_only=False)
    unit = (D.size / D.area**0.5).astype(np.float32)
    if like["train"] != a.train or not np.allclose(like["unit"], unit, rtol=1e-4):
        raise SystemExit(f"{a.like} was fitted on other years or in other units")
    ref = {**{k: getattr(D, k) for k in KEPT}, "st": {k: D.st[k] for k in STATIC}, "levels": [int(v) for v in D.st["levels"]], "keep": like["keep"],
           "left": a.left, "collection": a.collection, "train": a.train}
    ref["counts"] = {k: de.Counted(a, D, s).on_grid(D, torch.from_numpy(unit), OnGrid(D.w, ref, unit)) for k, s in de.COUNTS.items()}
    os.makedirs(os.path.join(ROOT, a.units_dir), exist_ok=True)
    torch.save(ref, os.path.join(ROOT, a.units_dir, "reference.pt"))
    held, year = de.held_out(D), np.array([d.year for d in D.dates])
    own = [np.setdiff1d(np.where(np.isin(year, y))[0], held) for y in np.array_split(a.train, max(1, len(a.parts)))]
    for name, i in (("held", held), (str(a.year), np.where(year == a.year)[0]), *zip(a.parts, own)):
        put(a, ref, name, [D.dates[k] for k in i], D.arrival[i], D.last[i], D.w[i])


def common(a):
    import torch
    return torch.load(os.path.join(ROOT, a.units_dir, "reference.pt"), map_location="cpu", weights_only=False)


def make(a):
    """The two files of a unit from its collection: the annihilation of ``--tables`` acts on the collected forecasts, what it leaves is
    what the network is asked for. The first day of a run of days has none before it and is left out, and so is every day that shares
    hours with one of the unit ``--apart``: the held-out days have to stay unseen when the same years are cut at another hour."""
    import torch
    from ncore.stochastic.annihilation import Blocks, slices
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0, ref = time.time(), common(a)
    b = torch.load(os.path.join(ROOT, a.tables), map_location="cpu", weights_only=False)
    law, z, P, M = b["annihilation"], df.load(a.collection, ()), ref["P"], ref["M"]
    if np.abs(z["inv"] @ ref["cells_to_grid"].T - ref["to_grid"]).max() > 1e-4 * np.abs(ref["to_grid"]).max():
        raise SystemExit("the unit was collected in another basis of the modes")
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    S = season([d.timetuple().tm_yday - 1 for d in dates]).astype(np.float64)
    fwd, xbar = torch.as_tensor(z["fwd"]).double(), torch.as_tensor(b["xbar"]).double()
    xbar = torch.cat([xbar, torch.zeros(3, P - xbar.shape[1], xbar.shape[2], dtype=xbar.dtype)], 1)
    modes = lambda c: (c.double() @ fwd).numpy()  # noqa: E731
    own = offset_of(b, z["fwd"]) - offset_of(tables_of(z["world"])[0], z["fwd"])  # as in day_annihilation.py
    own = np.concatenate([own, np.zeros((3, P - own.shape[1], M))], 1)
    anomaly = lambda x, C: x - np.tensordot(S, C, 1).astype(np.float32)  # noqa: E731
    rows = lambda name, h=None: df.rows_of(a.collection, name, h, True)[0]  # noqa: E731
    need = [modes(law["rest"][h]) + own for h in range(4)]  # the yearly cycles of the errors and of the forecasts of the collection's world
    said = [modes(law["forecast"][h] - xbar) - own for h in range(4)]
    x, last = anomaly(rows("start"), modes(law["start"] - xbar)), anomaly(rows("err", 3), need[3])
    at = {d: i for i, d in enumerate(dates)}
    day = np.array([i for i, d in enumerate(dates) if d - dt.timedelta(days=1) in at])
    if a.apart:
        begin = np.array([dates[i].isoformat() for i in day]).astype("datetime64[h]") + np.timedelta64(a.hour, "h")
        shared = np.abs(begin[:, None] - begins(a, a.apart)).min(1) < np.timedelta64(24, "h")
        print(f"{shared.sum()} of {len(day)} days share hours with the days of {a.apart} and are left out", flush=True)
        day = day[~shared]
    prev = np.array([at[dates[i] - dt.timedelta(days=1)] for i in day])
    last = last[prev]
    deg, blocks = slices(z["deg"]), Blocks(z["inv"], z["fwd"], z["deg"])
    w = np.zeros((len(day), 2 * P, M), np.float32)  # what is left: the day's end, the mean of the day
    for h in range(4):
        e, o = rows("err", h)[day], rows("truth", h)[day]
        f = o - e - np.tensordot(S[day], said[h], 1).astype(np.float32)
        e -= np.tensordot(S[day], need[h], 1).astype(np.float32)
        for i in np.array_split(np.arange(len(day)), -(-len(day) // 64)):
            c = torch.cat([blocks(torch.from_numpy(v)) for v in (f[i], x[day[i]], last[i])], 1)
            y = torch.from_numpy(e[i])
            for n, q in enumerate(deg):
                y[..., q] -= law["D"][h, n].float() @ c[..., q]
            if h == 3:
                w[i, :P] = y.numpy()
            w[i, P:] += y.numpy() / 4
        if h == 3:
            arrival = o - np.tensordot(S[day], said[3] + need[3], 1).astype(np.float32) - w[:, :P]
    print(f"what the annihilation leaves ({time.time() - t0:.0f} s)", flush=True)
    put(a, ref, a.unit, [dates[i] for i in day], arrival, last, w)
    size = (w.astype(np.float64) ** 2).sum(-1).mean(0) / ref["size"] ** 2
    print("variance of what is left over that of the later years, day's end and mean of the day: "
          + "  ".join(f"{k} {size[:P][r0:r1].mean():.2f} {size[P:][r0:r1].mean():.2f}" for k, (r0, r1) in ref["rows"].items()) + f" ({time.time() - t0:.0f} s)")


def in_bytes(a):
    """The files of the units ``--units`` written anew as ``Bytes``, one after the other in its place."""
    for u in a.units:
        for k in ("X", "target"):
            f = os.path.join(ROOT, a.units_dir, u, f"{k}.npy")
            if os.path.exists(beside(f)):
                continue
            v, new = np.load(f, mmap_mode="r"), f[:-4] + ".new.npy"
            b, off = Bytes(new, v.shape), 0.0
            for i in np.array_split(np.arange(len(v)), -(-len(v) // 64)):
                x = v[i].astype(np.float32)
                b[i] = x
                off = max(off, float((np.abs(x - b.v[i] * b.size[i].reshape(len(i), x.shape[1], *[1] * (x.ndim - 2))).reshape(*x.shape[:2], -1).max(-1) / b.size[i]).max()))
            b.flush()
            if off > 0.51:  # a rounding is at most half a step
                raise SystemExit(f"{u} {k}: {off} steps off")
            os.replace(new, f)
            os.replace(beside(new), beside(f))
        print(f"{u}: in bytes", flush=True)


def earlier(a):
    """earlier.npy beside the files of the units ``--units``: how the analysis changed in the six hours before the start of every day (12 → 18 UTC, or before the hour
    at which the days of the unit begin), both without the standing tide of their hour, as the starts are. u, v, T, q, z on the levels and the surface pressure
    [T, 5 L + 1, H, W] in their own units (``Bytes``). Read straight from the public archive, a variable of a year at a time: nothing else of it touches the disk.
    ``--six`` DIR: from the 6-hourly analyses that are on the disk."""
    from hourly import streamed, tide_season
    record, t0 = streamed(a.workers) if a.six == "archive" else lambda y, v: np.load(os.path.join(ROOT, a.six, str(y), f"{v}.npy"), mmap_mode="r"), time.time()
    for u in a.units:
        file = os.path.join(ROOT, a.units_dir, u, "earlier.npy")
        if os.path.exists(beside(file)):
            continue
        begin = begins(a, u)
        dates, hour, out = begin.astype("datetime64[D]").tolist(), int(begin[0].astype(int) % 24), None
        if hour < 6:
            raise SystemExit(f"{u}: the six hours before {hour:02d} UTC lie in the day before")
        tide = [np.load(os.path.join(ROOT, a.starts, f"tide_{h:02d}.npz")) for h in (hour - 6, hour)]
        for y in sorted({d.year for d in dates}):
            on, x = np.array([k for k, d in enumerate(dates) if d.year == y]), []
            day = [dates[k].timetuple().tm_yday - 1 for k in on]
            for v in EARLIER:
                six = record(y, v)
                S = tide_season(len(six) // 4)[day]
                was, now = (six[h::4][day] - np.tensordot(S, w[v], 1).astype(np.float32) for h, w in zip((hour // 6 - 1, hour // 6), tide))
                x.append((now.clip(0) - was.clip(0) if v == "q" else now - was).reshape(len(on), -1, *six.shape[-2:]))
            x = np.concatenate(x, 1)
            if out is None:
                out = Bytes(file, (len(dates), *x.shape[1:]))
            out[on] = x
            print(f"{u}: the six hours before the starts of {y} ({time.time() - t0:.0f} s)", flush=True)
        out.flush()


def of_units(a, ref, units):
    """The files of ``units`` read as one: the maps shown X and asked for, and what a network needs to know of the days; ``earlier``: the files of the six
    hours before their starts and where [T] every day is in them (-1: its unit has none)."""
    file = lambda u, k: os.path.join(ROOT, a.units_dir, u, k)  # noqa: E731
    X, target = (Files([file(u, k) for u in units]) for k in ("X.npy", "target.npy"))
    dates = [dt.date.fromisoformat(str(d)) for u in units for d in np.load(file(u, "days.npz"))["dates"]]
    there = [os.path.exists(beside(file(u, "earlier.npy"))) for u in units]
    on = np.repeat(there, np.diff(X.at))
    more = Files([file(u, "earlier.npy") for u, t in zip(units, there) if t]) if any(there) else None
    return X, target, types.SimpleNamespace(**{k: ref[k] for k in KEPT}, st=ref["st"], dates=dates, doy=np.array([d.timetuple().tm_yday - 1 for d in dates]),
                                            earlier=(more, np.where(on, np.cumsum(on) - 1, -1)))


def left(N, count, target, ix, batch=32):
    """What the mean of the network N leaves of the days ``ix``, on the grid and without factors by degree, over what is asked for."""
    import torch
    got = {k: [0.0, 0.0] for k in count.share}
    with torch.no_grad():
        for j in np.array_split(ix, -(-len(ix) // batch)):
            m, y = N.maps(j)[0], torch.from_numpy(target[j].astype(np.float32))
            m = m - (m @ count.area)[..., None]
            for k, v in got.items():
                v[0] += float(count.square(k, y - m).mean(1).sum())
                v[1] += float(count.square(k, y).mean(1).sum())
    return {k: v[0] / v[1] for k, v in got.items()}


def check(a):
    """Are the days of a unit like the later ones? Networks of the later years (``--nets``) are asked about days of the unit and of the unseen
    year, neither of which they know: they have to leave as much of the one as of the other."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref = common(a)
    for u in (a.unit, str(a.year)):
        X, target, D = of_units(a, ref, [u])
        ix = np.linspace(0, len(X) - 1, min(a.days, len(X))).astype(int)
        size = (target[ix].astype(np.float32) ** 2).mean((0, 2))
        print(f"{u}: {len(X)} days, {D.dates[0]} to {D.dates[-1]}; variance of what is asked for, day's end and mean of the day: "
              + "  ".join(f"{k} {size[:ref['P']][r0:r1].mean():.2f} {size[ref['P']:][r0:r1].mean():.2f}" for k, (r0, r1) in ref["rows"].items()), flush=True)
        for name in a.nets:
            ck = torch.load(os.path.join(ROOT, a.out_dir, f"{name}.pt"), map_location="cpu", weights_only=False)
            if {D.dates[i].year for i in ix} & set(ck.get("only") or ck["train"]):
                print(f"  {name} has seen these years")
                continue
            N = de.known(D, X, ck)
            print(f"  share left by {name}: " + "  ".join(f"{k} {v:.3f}" for k, v in left(N, ref["counts"]["scores"], target, ix).items()), flush=True)


SATELLITES = dt.date(1979, 1, 1)


def of_the_north(dates, lat, lon, edge):
    """([2, H · W], [T]): how much the cells count, and which of the two maps is a day's. Before the satellites the analyses of the southern hemisphere were put right
    by observations that no state could foretell, while those of the northern had their radiosondes: of such days what lies north of the latitude ``edge`` counts,
    over ten degrees more and more."""
    north = np.repeat(np.clip((lat - edge) / 10 + 0.5, 0, 1), len(lon)).astype(np.float32)
    return np.stack([np.ones_like(north), north]), np.array([d < SATELLITES for d in dates]).astype(int)


def fit(a):
    """A network from the units ``--units``; the held-out days of the later years choose its epoch, the unseen year is read at the end."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    os.makedirs(os.path.join(ROOT, a.out_dir), exist_ok=True)
    ref = common(a)
    X, target, D = of_units(a, ref, [*a.units, "held", str(a.year)])
    dates = D.dates
    tr, held, te = np.split(np.arange(len(dates)), X.at[-3:-1])
    where = None
    if min(dates[i] for i in tr) < SATELLITES:
        if a.old_north is None:
            raise SystemExit(f"days before {SATELLITES}: north of which latitude do they count (--old-north)?")
        where = of_the_north(dates, D.lat, D.lon, a.old_north)
        print(f"{where[1].sum()} days before {SATELLITES} count north of {a.old_north:.0f} degrees, {100 * float(where[0][1] @ ref['counts'][a.counts].area.numpy()):.0f} % of the globe", flush=True)
    if a.remade:
        if any((begins(a, u).astype(int) % 24 != 18).any() for u in a.units):
            raise SystemExit("the fine part is known of starts at 18 UTC only")
        X = de.Remade(X, dates, [os.path.join(ROOT, f) for f in a.remade], ref["keep"]["start"], ref["levels"])
        tr, held, te = (ix[X.there[ix]] for ix in (tr, held, te))
        print(f"the start's fine part as {a.remade[0]} knows it from the day before", flush=True)
    if a.earlier:
        if D.earlier[0] is None:
            raise SystemExit("none of the units has the six hours before its starts (day_units.py earlier)")
        was = torch.load(os.path.join(ROOT, a.out_dir, f"{a.begin}.pt"), map_location="cpu", weights_only=False).get("earlier") if a.begin else None
        X = de.Earlier(X, D, was and was["size"], tr)
        X.hide[tr] = a.hide
        print(f"the six hours before the start: known of {(X.where[tr] >= 0).sum()} of the days fitted, {(X.where[held] >= 0).sum()} held out, {(X.where[te] >= 0).sum()} read; "
              f"{a.hide:.2f} of the days fitted are shown without them", flush=True)
    torch.manual_seed(a.seed)
    N, count = de.Net(D, X, a.width, a.blocks, a.drop), ref["counts"][a.counts]
    seen, years = de.begun(a, N, ref["keep"]) if a.begin else [], sorted({dates[i].year for i in tr})
    N.net.turns = a.turns or N.net.turns
    print(f"{len(tr)} days of {years[0]}–{years[-1]} ({len(years)} years) fitted{f' from {a.begin}' if seen else ''}, {len(held)} held out, {len(te)} read; {X.shape[1] + 6} channels, "
          f"{sum(p.numel() for p in N.net.parameters()) / 1e6:.2f} M weights", flush=True)
    de.learn(a, N, count, target, tr, held, where)
    a.left, a.collection, a.train = ref["left"], ref["collection"], ref["train"]
    de.written(a, D, N, ref["keep"], sorted({*years, *seen}))
    for name, ix in (("held-out days", held), (str(a.year), te)):
        print(f"share left by the mean on the grid, without factors by degree, {name}: "
              + "  ".join(f"{k} {v:.4f}" for k, v in left(N, ref["counts"]["scores"], target, ix).items()), flush=True)
        if a.earlier:
            X.hide[ix] = 1
            print("  without the six hours before the start: " + "  ".join(f"{k} {v:.4f}" for k, v in left(N, ref["counts"]["scores"], target, ix).items()), flush=True)
    if a.remade:
        X.there[:] = False
        print("shown nature's own fine part, held-out days: " + "  ".join(f"{k} {v:.4f}" for k, v in left(N, ref["counts"]["scores"], target, held).items()), flush=True)


def places(a):
    """The network ``--begin`` with a readout of every place's own (``day_end.by_place``) from the units ``--units``, which it has not seen: a
    network like any other, that has seen its own years and theirs. Several networks get one readout together (``panel.Several``).
    ``--hide 1``: for the later days of a forecast, that have no six hours before the start."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, t0 = common(a), time.time()
    X, target, D = of_units(a, ref, [*a.units, "held", str(a.year)])
    tr, held, te = np.split(np.arange(len(D.dates)), X.at[-3:-1])
    one = isinstance(a.begin, str)
    cks = [torch.load(os.path.join(ROOT, a.out_dir, f"{n}.pt"), map_location="cpu", weights_only=False) for n in ([a.begin] if one else a.begin)]
    a.width, a.blocks = (cks[0][k] if one else [ck[k] for ck in cks] for k in ("width", "blocks"))
    early = [ck["earlier"]["size"] for ck in cks if ck.get("earlier")]
    if early:
        X = de.Earlier(X, D, early[0])
        X.hide[:] = a.hide
    N, years, count = de.Net(D, X, a.width, a.blocks, 0.0), sorted({D.dates[i].year for i in tr}), ref["counts"]["scores"]
    seen = de.begun(a, N, ref["keep"])
    if set(seen) & set(years):
        raise SystemExit(f"{a.begin} has seen some of the years {years}")
    N.net.eval()
    N.net.half = not a.full
    said = lambda: "  |  ".join(f"{name}: " + "  ".join(f"{k} {v:.4f}" for k, v in left(N, count, target, ix).items()) for name, ix in (("held-out days", held), (str(a.year), te)))  # noqa: E731
    print(f"share left by the mean of {a.begin} on the grid, without factors by degree, {said()}", flush=True)
    N.place = de.by_place(N, count, target, tr, held)
    print(f"with a readout of every place's own from {len(tr)} days of {years[0]}–{years[-1]}: {said()} ({time.time() - t0:.0f} s)\n  ridge, the median over the rows: "
          + "  ".join(f"{k} {float(N.place['ridge'][[*q, *(ref['P'] + np.asarray(q))]].median()):.1f}" for k, q in de.groups(ref["rows"])), flush=True)
    a.left, a.collection, a.train = ref["left"], ref["collection"], ref["train"]
    de.written(a, D, N, ref["keep"], sorted({*years, *seen}))


def join(a):
    """The networks ``--begin`` as one panel (NAME.pt, ``panel.Panels``): the held-out days give every row and degree of every network the factor that is right
    there, as in ``day_end.together``. With ``--remade`` a panel for the later days of a forecast: of starts as these files make them the networks know less.
    A network without bounds of its ln σ² gets them from the same days and those of the year that is only read. Kept with the panel: the power that is asked
    for and that it leaves on the held-out days, by row and degree ("asked", "left")."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, t0 = common(a), time.time()
    X, target, D = of_units(a, ref, ["held", str(a.year)])
    held, te = np.split(np.arange(len(D.dates)), [X.at[1]])
    if a.remade:
        X = de.Remade(X, D.dates, [os.path.join(ROOT, f) for f in a.remade], ref["keep"]["start"], ref["levels"])
        held, te = (ix[X.there[ix]] for ix in (held, te))
    at = {str(d): i for i, d in enumerate(df.load(ref["collection"], ())["dates"])}
    left, ix = np.load(os.path.join(ROOT, ref["collection"], f"left_{ref['left']}.npy"), mmap_mode="r"), np.concatenate([held, te])
    w = np.stack([np.asarray(left[at[D.dates[i].isoformat()]], np.float32).reshape(2 * D.P, -1) for i in ix])
    file, said, sized = lambda n: os.path.join(ROOT, a.out_dir, f"{n}.pt"), [], []  # noqa: E731
    for n in a.begin:
        ck = torch.load(file(n), map_location="cpu", weights_only=False)
        N = de.known(D, X, ck, not a.remade)
        with torch.no_grad():
            m, s = (np.concatenate(v) for v in zip(*([x.numpy() for x in N.ask(i)] for i in np.array_split(ix, -(-len(ix) // 32)))))
        said.append(m * (1.0 if ck.get("gain") is None else ck["gain"][:, D.deg].astype(np.float32)))
        sized.append(ck.get("place") is None)
        if ck.get("range") is None:
            s = s.reshape(len(ix), 2 * D.P, len(D.lat), -1)
            torch.save({**ck, "range": np.stack([s.min((0, 3)), s.max((0, 3))], -1)}, file(n))
        print(f"{n} asked ({time.time() - t0:.0f} s)", flush=True)
    H, count, unit = len(held), ref["counts"]["scores"], (D.size / D.area**0.5).astype(np.float32)[:, None]
    g = de.factors([m[:H] for m in said], w[:H], D.deg)
    by = lambda v: np.stack([(v[..., D.deg == n].astype(np.float64) ** 2).sum((0, 2)) for n in range(int(D.deg.max()) + 1)], 1) / H  # noqa: E731
    rest = w[:H] - sum(m[:H] * f[:, D.deg].astype(np.float32) for m, f in zip(said, g))
    torch.save({"panels": [f"{n}.pt" for n in a.begin], "weight": g, "sized": sized, "asked": by(w[:H]), "left": by(rest)}, file(a.name))

    def share(m, f, days):
        got = np.zeros((2, len(count.share)))
        for j in np.array_split(days, -(-len(days) // 32)):
            y = torch.from_numpy(target[ix[j]].astype(np.float32))
            r = y - torch.from_numpy(sum(x[j] * q[:, D.deg].astype(np.float32) for x, q in zip(m, f)) @ D.to_grid / unit)
            got += [[float(count.square(k, v).mean(1).sum()) for k in count.share] for v in (r, y)]
        return "  ".join(f"{k} {v:.4f}" for k, v in zip(count.share, got[0] / got[1]))

    for name, days in (("held-out days", np.arange(H)), (str(a.year), np.arange(H, len(ix)))):
        for n, m in zip(a.begin, said):
            print(f"share left by the mean, {name}, {n}: {share([m], de.factors([m[:H]], w[:H], D.deg), days)}", flush=True)
        print(f"share left by the mean, {name}, {a.name}: {share(said, g, days)}  ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["reference", "make", "earlier", "in_bytes", "check", "fit", "places", "join"])
    ap.add_argument("--collection", default="runs/topo/frame/it1")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--left", default="f7")
    ap.add_argument("--train", type=int, nargs="+", default=[2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--like", default="e3an", help="reference: a network of the later years, whose units the maps get")
    ap.add_argument("--parts", nargs="+", default=[], help="reference: names for units of the later years themselves (u1 u2)")
    ap.add_argument("--tables", default="runs/topo/frame/pi_f7.pt", help="make: the tables with the annihilation")
    ap.add_argument("--unit", help="make, check: the unit's name")
    ap.add_argument("--nets", nargs="+", default=["e3an", "e3bn"], help="check: networks of the later years")
    ap.add_argument("--days", type=int, default=192, help="check: how many days of each are read")
    ap.add_argument("--units", nargs="+", help="fit, places: the units it learns from")
    ap.add_argument("--units-dir", default="runs/topo/units")
    ap.add_argument("--out-dir", default="runs/topo/day_end")
    ap.add_argument("--name", default="e4w")
    ap.add_argument("--begin", nargs="+", help="fit: go on from the weights of this network instead of from nothing; places: the networks that get a readout together; join: those of one panel")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--blocks", type=int, nargs="+", default=1, help="fit: residual blocks on every grid, or on the finest, the middle and the coarsest")
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, nargs="+", default=16, help="fit: the days a step sees, or several numbers, each for its part of the epochs (4 8 16 for a network from nothing)")
    ap.add_argument("--lr", type=float, help="the largest step (default 2e-3 · 64 / width)")
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--steps", choices=["adamw", "muon"], default="adamw", help="fit: how the network steps (muon.py)")
    ap.add_argument("--turns", type=int, help="fit: 4: the globe is turned by 0 … 3 cells, at random in the fit and by all of them in use (panel.UNet; default: as the network --begin, or not)")
    ap.add_argument("--faster", type=float, default=1.0, help="fit: muon's orthogonal steps against --lr")
    ap.add_argument("--full", action="store_true", help="single instead of half precision")
    ap.add_argument("--precision", type=float, default=0.5, help="weight of the precision's likelihood beside the mean's share")
    ap.add_argument("--counts", choices=sorted(de.COUNTS), default="scores")
    ap.add_argument("--earlier", action="store_true", help="fit: show the network also how the analysis changed in the six hours before the start (day_units.py earlier)")
    ap.add_argument("--hide", type=float, default=0.0, metavar="SHARE", help="fit, places: that share of the days is shown without them, as the later days of a forecast are")
    ap.add_argument("--remade", nargs="+", metavar="FILE", help="fit, join: for the later days of a forecast, whose start has no more fine detail than this fine part "
                    "knows; and what its law leaves of the years that it has not seen (runs/topo/fine/f2.pt runs/topo/fine/f2_2017.pt)")
    ap.add_argument("--old-north", type=float, metavar="LAT", help="fit: of days before the satellites (1979) only what lies north of this latitude counts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="earlier: pieces of the archive fetched at a time")
    ap.add_argument("--hour", type=int, default=18, help="make: that of --starts (UTC), at which the days begin")
    ap.add_argument("--apart", metavar="UNIT", help="make: days that share hours with the days of this unit are left out (held)")
    ap.add_argument("--six", default="archive", help="earlier: the 6-hourly analyses, a directory or the public archive")
    a = ap.parse_args()
    for k in ("begin", "blocks", "batch"):  # one of them is no list
        if isinstance(getattr(a, k), list) and len(getattr(a, k)) == 1:
            setattr(a, k, getattr(a, k)[0])
    {"reference": reference, "make": make, "earlier": earlier, "in_bytes": in_bytes, "check": check, "fit": fit, "places": places, "join": join}[a.mode](a)


if __name__ == "__main__":
    main()
