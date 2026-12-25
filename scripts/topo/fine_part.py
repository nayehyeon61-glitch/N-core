"""Collect and fit the fine part (ncore/stochastic/fine.py, design.md §65.32 (9), §65.40): what the grid's fields hold beyond the
state of the core, ρ(x) = x − D(E(x)), and what is known of it a day later.

``collect``: ρ of the 18 UTC start of every day and of the mean of the day after [T, 66, lat, lon] (z t u v q at 13 levels, sp;
in the units of ``fine.SCALE``). ``fit``: for every field the season of the place, a factor per degree on the start's ρ (what
is still there) and on the state's own word (what the way over the mesh takes off), for the end of the day and for its mean,
least squares over the years of ``--train``; and what every one of their days leaves, from which the members draw. ``--year``
is unseen: the rms error of ρ as it was (the start's carried along) and as it is now.

``--columns``: then the whole column. The way over the mesh is above all a way through the vertical, from pressure levels to the
core's layers and back, a linear interpolation twice: it takes the bends off a profile, and what it takes shows in the other levels,
in temperature and pressure together, and hangs on the height of the ground. So for every cell of the grid what the factors
leave is regressed on what is known there of all fields and levels: the start's ρ and the state's own words of the start, of the
day's mean and of its end (ridge). The years of ``--train`` in units of four, each told by the law of the others, leave the draws:
what a day leaves that the law has not seen.

    python scripts/topo/fine_part.py collect --part 0/4     (NCORE_STARTS = the 18 UTC starts; four processes, a minute each)
    python scripts/topo/fine_part.py fit --name f1
    python scripts/topo/fine_part.py fit --name f2 --columns --rests runs/topo/residue runs/topo/residue_2005 --train 2005 … 2016
    python scripts/topo/fine_part.py tell --name f2 --years 2017    (what the law leaves of a year that it has not seen)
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
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.stochastic.fine import FIELDS, SCALE, harmonics, stack  # noqa: E402
from ncore.stochastic.panel import season  # noqa: E402

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
NAMES = [f"{v}{p}" for v in FIELDS[:-1] for p in LEVELS] + ["sp"]
SHOWN = ("z500", "z850", "t500", "t850", "u250", "u850", "v250", "q700", "sp")
DAY = dt.timedelta(days=1)


def daily(a, dates, v):
    """The daily means of the field ``v`` [len(dates), (L,) lat, lon]."""
    y = {k: np.load(os.path.join(ROOT, a.daily, str(k), f"{v}.npy"), mmap_mode="r") for k in sorted({d.year for d in dates})}
    return np.stack([np.asarray(y[d.year][d.timetuple().tm_yday - 1], np.float32) for d in dates])


def collect(a):
    import torch

    import residual_memory as rm
    years = a.years or [min(a.train), a.year]
    first, last = dt.date(min(years), 1, 1), dt.date(max(years), 12, 30)
    days = [first + i * DAY for i in range((last - first).days + 1)]
    i, n = (int(x) for x in a.part.split("/"))
    days = days[len(days) * i // n:len(days) * (i + 1) // n]
    fc, _, _ = rm.world(argparse.Namespace(data=a.daily, world=a.world))
    m = fc.models["w"]
    out = os.path.join(ROOT, a.rests[0])
    os.makedirs(out, exist_ok=True)
    A = {k: np.lib.format.open_memmap(os.path.join(out, f"{k}.{i}.npy"), mode="w+", dtype=np.float16, shape=(len(days), len(NAMES), len(fc.lat), len(fc.lon)))
         for k in ("start", "mean")}
    rest = lambda x: (stack(x) - stack(m.own_word(x))).view(len(x["sp"]), -1, len(fc.lat), len(fc.lon)).numpy()  # noqa: E731
    t0 = time.time()
    with torch.no_grad():
        for j in range(0, len(days), 12):
            ds = days[j:j + 12]
            x, _ = fc.initial_state([d.isoformat() for d in ds])
            y = {v: torch.tensor(daily(a, [d + DAY for d in ds], v)).to(x[v].dtype) for v in FIELDS}
            y.update({k: x[k] for k in x if k not in y})
            A["start"][j:j + len(ds)], A["mean"][j:j + len(ds)] = rest(x), rest(y)
    for v in A.values():
        v.flush()
    np.save(os.path.join(out, f"days.{i}.npy"), np.array([d.isoformat() for d in days]))
    print(f"{len(days)} days ({time.time() - t0:.0f} s)", flush=True)


class Rests:
    """The collected fine parts of the directories ``where``. ``days``: those whose next day is there too (a unit of years may
    end where the next one has not begun). ``of(c)`` → {"start", "end", "mean"}: the channel's ρ at the start of those days, at their end
    (the start of the next one) and in the mean of the day [T, cells]."""

    def __init__(self, where):
        parts = [(os.path.join(ROOT, r), int(f.split(".")[1])) for r in where for f in os.listdir(os.path.join(ROOT, r)) if f.startswith("days.")]
        days = [dt.date.fromisoformat(str(d)) for r, p in parts for d in np.load(os.path.join(r, f"days.{p}.npy"))]
        at = {d: i for i, d in enumerate(days)}
        if len(at) < len(days):
            raise SystemExit("a day is there twice in the collection")
        self.days = [d for d in sorted(at) if d + DAY in at]
        self.i, self.j = (np.array([at[d + k * DAY] for d in self.days]) for k in (0, 1))
        self.R = {k: [np.load(os.path.join(r, f"{k}.{p}.npy"), mmap_mode="r") for r, p in parts] for k in ("start", "mean")}
        self.shape = self.R["start"][0].shape[2:]

    def of(self, c):
        s, m = (np.concatenate([x[:, c] for x in self.R[k]]).astype(np.float32).reshape(-1, self.shape[0] * self.shape[1]) for k in ("start", "mean"))
        return {"start": s[self.i], "end": s[self.j], "mean": m[self.i]}


def units_of(years):
    """[T] → the numbers of the units of four years that follow one another (one unit: every year is told by the law of all)."""
    at = sorted(set(years.tolist()))
    of = {y: k for k, u in enumerate([at[i:i + 4] for i in range(0, len(at), 4)]) for y in u}
    return np.array([of[y] for y in years])


def columns(X, E, unit, ridge):
    """The ridge regression, in every cell, of what the factors leave, E [T, 2C, G], on what is known in the column, X [T, K, G].
    ``unit`` [T]: the unit of years of a day, −1: a day of no fit. The law of all units [G, K, 2C]; E becomes what a day leaves
    under the law of the units it is not in. ``ridge``: a share of every predictor's own variance in the cell."""
    import torch
    T, K, G = X.shape
    U = [torch.from_numpy(np.where(unit == u)[0]) for u in range(unit.max() + 1)]
    law = np.empty((G, K, E.shape[1]), np.float32)
    for j in np.array_split(np.arange(G), -(-G // 64)):
        x, y = (torch.from_numpy(v[:, :, j[0]:j[-1] + 1].astype(np.float32)).permute(2, 0, 1).contiguous() for v in (X, E))
        xs, ys = ([v[:, u] for u in U] for v in (x, y))
        g, f = (torch.stack([a.transpose(1, 2) @ b for a, b in zip(xs, v)]) for v in (xs, ys))

        def solve(on):
            a = g[on].sum(0)
            a = a + torch.diag_embed(ridge * torch.diagonal(a, dim1=1, dim2=2) + 1e-6 * len(unit))
            return torch.cholesky_solve(f[on].sum(0), torch.linalg.cholesky(a))
        whole = solve(list(range(len(U))))
        left = y - x @ whole
        for k, u in enumerate(U):
            if len(U) > 1:
                left[:, u] = ys[k] - xs[k] @ solve([q for q in range(len(U)) if q != k])
        law[j], E[:, :, j[0]:j[-1] + 1] = whole.numpy(), left.permute(1, 2, 0).numpy()
    return law


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    D = Rests(a.rests)
    days, (H, W) = D.days, D.shape
    T, nxt = len(days), [d + DAY for d in days]
    lat, lon = -90.0 + 180.0 * (np.arange(H) + 0.5) / H, 360.0 * np.arange(W) / W
    to_coef, to_grid, deg = (x.astype(np.float32) if x.ndim == 2 else x for x in harmonics(lat, lon, a.top))
    yday = lambda ds: np.array([d.timetuple().tm_yday - 1 for d in ds])  # noqa: E731
    S = {"start": season(yday(days)), "next": season(yday(nxt))}
    year = np.array([d.year for d in days])
    train, test = np.isin(year, a.train), year == a.year
    C, K = len(NAMES), a.top + 1
    ck = {"lat": lat, "lon": lon, "top": a.top, "names": NAMES, "train": a.train, "doy": yday([d for d, t in zip(days, train) if t]),
          "rest": {k: np.zeros((3, C, H * W), np.float32) for k in ("start", "mean", "end")}, "own": {k: np.zeros((3, C, H * W), np.float32) for k in ("start", "mean", "end")},
          "alpha": {k: np.zeros((C, K), np.float32) for k in ("mean", "end")}, "phi": {k: np.zeros((C, K), np.float32) for k in ("mean", "end")},
          "beyond": {k: np.zeros(C, np.float32) for k in ("mean", "end")}}
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    w = np.repeat(np.cos(np.deg2rad(lat)), W)
    w = (w / w.sum()).astype(np.float32)
    ms = lambda e: float((e**2 @ w).mean())  # noqa: E731
    E = np.empty((T, 2 * C, H * W), np.float16)  # what the factors leave: the mean of the day, its end
    X, sd = (np.empty((T, 4 * C, H * W), np.float16), np.ones(4 * C, np.float32)) if a.columns else (None, None)
    whole, field = {}, None
    result = {"train": a.train, "year": a.year, "rms error, unseen: carried along | now": {}}
    for c, name in enumerate(NAMES):
        v = name.rstrip("0123456789")
        k = None if v == "sp" else LEVELS.index(int(name[len(v):]))
        if v != field:  # the analyses themselves: the starts and the daily means
            starts, means = ({y: np.load(os.path.join(ROOT, r, str(y), f"{v}.npy"), mmap_mode="r") for y in sorted({d.year for d in days + nxt})} for r in (a.starts, a.daily))
            field = v
        at = lambda f, d: f[d.year][d.timetuple().tm_yday - 1] if k is None else f[d.year][d.timetuple().tm_yday - 1, k]  # noqa: E731
        whole["mean"] = np.stack([np.asarray(at(means, d), np.float32) for d in nxt]).reshape(T, -1) / SCALE[v]
        whole["end"] = np.stack([np.asarray(at(starts, d), np.float32) for d in nxt]).reshape(T, -1) / SCALE[v]
        rest = D.of(c)

        def anomaly(x, when, keep):
            keep[:, c] = np.linalg.lstsq(S[when][train].astype(np.float64), x[train], rcond=None)[0]
            return x - S[when] @ keep[:, c]
        x = anomaly(rest["start"], "start", ck["rest"]["start"])
        cx = x @ to_coef.T
        bx = x - cx @ to_grid.T
        known = [x]
        if a.columns:
            whole["start"] = np.stack([np.asarray(at(starts, d), np.float32) for d in days]).reshape(T, -1) / SCALE[v]
            known.append(anomaly(whole["start"] - rest["start"], "start", ck["own"]["start"]))
        for i, q in enumerate(("mean", "end")):
            y = anomaly(rest[q], "next", ck["rest"][q])
            u = anomaly(whole[q] - rest[q], "next", ck["own"][q])
            cy, cu = y @ to_coef.T, u @ to_coef.T
            for n in range(K):
                m = deg == n
                A = np.stack([cx[train][:, m].ravel(), cu[train][:, m].ravel()], 1).astype(np.float64)
                ck["alpha"][q][c, n], ck["phi"][q][c, n] = np.linalg.solve(A.T @ A + 1e-9 * np.trace(A.T @ A) * np.eye(2), A.T @ cy[train][:, m].ravel())
            by = y - cy @ to_grid.T
            ck["beyond"][q][c] = (bx[train] * by[train]).sum() / (bx[train] ** 2).sum()
            E[:, i * C + c] = y - (cx * ck["alpha"][q][c][deg] + cu * ck["phi"][q][c][deg]) @ to_grid.T - ck["beyond"][q][c] * bx
            known.append(u)
        result["rms error, unseen: carried along | now"][name] = [ms((rest["start"] - rest[q])[test]) ** 0.5 * SCALE[v] for q in ("mean", "end")]
        if a.columns:
            for i, u in enumerate(known):
                sd[i * C + c] = u[train].std()
                X[:, i * C + c] = u / sd[i * C + c]
    factors = [[ms(E[test, i * C + c].astype(np.float32)) for i in (0, 1)] for c in range(C)]
    if a.columns:
        on = np.where(train)[0]
        ck["limit"] = np.max([np.abs(X[i].astype(np.float32)).reshape(len(i), 4 * C, H, W).max((0, 3)) for i in np.array_split(on, -(-len(on) // 64))], 0)
        ck["limit"] = np.maximum(ck["limit"], ck["limit"][:, ::-1])
        unit = np.full(T, -1)
        unit[on] = units_of(year[on])
        ck["columns"], ck["sd"] = columns(X, E, unit, a.ridge).astype(np.float16), sd
    left = np.lib.format.open_memmap(os.path.join(out, f"{a.name}_left.npy"), mode="w+", dtype=np.float16, shape=(int(train.sum()), 2, C, H * W))
    for i in np.array_split(np.arange(len(left)), -(-len(left) // 64)):
        left[i] = E[np.where(train)[0][i]].reshape(len(i), 2, C, -1)
    left.flush()
    for c, name in enumerate(NAMES):
        row, u = result["rms error, unseen: carried along | now"][name], SCALE[name.rstrip("0123456789")]
        now = [ms(E[test, i * C + c].astype(np.float32)) for i in (0, 1)]
        drawn = [ms(left[:, i, c].astype(np.float32)) for i in (0, 1)]
        result["rms error, unseen: carried along | now"][name] = row = [row[0], now[0] ** 0.5 * u, row[1], now[1] ** 0.5 * u]
        if name in SHOWN:
            print(f"{name:5s} rms error of the fine part, {a.year}: mean of the day {row[0]:.3g} -> {row[1]:.3g} ({(row[1] / row[0]) ** 2:.2f} of the square), its end {row[2]:.3g} -> {row[3]:.3g} "
                  f"({(row[3] / row[2]) ** 2:.2f}); of what the factors leave {now[0] / factors[c][0]:.2f} | {now[1] / factors[c][1]:.2f} stays, the draws have {drawn[0] / now[0]:.2f} | {drawn[1] / now[1]:.2f} of its variance", flush=True)
    torch.save(ck, os.path.join(out, f"{a.name}.pt"))
    json.dump(result, open(os.path.join(out, f"{a.name}.json"), "w"), indent=1)



def tell(a):
    """What the law ``--name`` leaves of the days of ``--years``, which its fit has not seen, beside the law: NAME_YEARS.pt and its _left.npy, for
    ``day_end.Remade``; not for the members' draws, which belong to the years of the fit."""
    import torch

    import residual_memory as rm
    from ncore.stochastic.fine import FinePart, unstack
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    days = [d for y in a.years for d in (dt.date(y, 1, 1) + i * DAY for i in range(365))]
    fc, _, _ = rm.world(argparse.Namespace(data=a.daily, world=a.world))
    m, law, out = fc.models["w"], FinePart(None, os.path.join(ROOT, a.out_dir, f"{a.name}.pt"), draw=False), os.path.join(ROOT, a.out_dir, "_".join([a.name, *map(str, a.years)]))
    left, t0 = np.lib.format.open_memmap(f"{out}_left.npy", mode="w+", dtype=np.float16, shape=(len(days), 2, len(NAMES), len(fc.lat) * len(fc.lon))), time.time()
    with torch.no_grad():
        for i in np.array_split(np.arange(len(days)), -(-len(days) // 12)):
            ds = [days[k] for k in i]
            x, end = (fc.initial_state([(d + k * DAY).isoformat() for d in ds])[0] for k in (0, 1))
            mean = {**end, **{v: torch.tensor(daily(a, [d + DAY for d in ds], v)).to(end[v].dtype) for v in FIELDS}}
            own = m.own_word(x)
            rest = stack(x) - stack(own)
            told = law(x, own, *(unstack(stack(m.own_word(y)) + rest, y) for y in (mean, end)), torch.tensor([d.timetuple().tm_yday - 1 for d in ds]))
            left[i] = torch.stack([stack(y) - stack(z) for y, z in zip((mean, end), told)], 1).numpy()
    left.flush()
    torch.save({"doy": np.array([d.timetuple().tm_yday - 1 for d in days]), "train": a.years}, f"{out}.pt")
    print(f"{len(days)} days ({time.time() - t0:.0f} s); rms of what is left at the day's end: "
          + "  ".join(f"{n} {float(np.sqrt(np.square(left[:, 1, NAMES.index(n)].astype(np.float32)).mean())) * SCALE[n.rstrip('0123456789')]:.3g}" for n in SHOWN), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["collect", "fit", "tell"])
    ap.add_argument("--daily", default="data/era5_5p625_daily")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--world", default="runs/topo/f5.arg")
    ap.add_argument("--rests", nargs="+", default=["runs/topo/residue"])
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--years", type=int, nargs="+", help="collect: these years instead of those of --train to --year")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--out-dir", default="runs/topo/fine")
    ap.add_argument("--name", default="f1")
    ap.add_argument("--top", type=int, default=31, help="the harmonics on the grid that get a factor of their own")
    ap.add_argument("--columns", action="store_true", help="after the factors a law for every cell on all fields and levels known there")
    ap.add_argument("--ridge", type=float, default=0.01)
    a = ap.parse_args()
    {"collect": collect, "fit": fit, "tell": tell}[a.mode](a)


if __name__ == "__main__":
    main()
