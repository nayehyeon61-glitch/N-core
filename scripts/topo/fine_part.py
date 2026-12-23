"""Collect and fit the fine part (ncore/stochastic/fine.py, design.md §65.32 (9)): what the grid's fields hold beyond the state of
the core, ρ(x) = x − D(E(x)), and what is known of it a day later.

``collect``: ρ of the 18 UTC start of every day and of the mean of the day after [T, 66, lat, lon] (z t u v q at 13 levels, sp;
in the units of ``fine.SCALE``). ``fit``: for every field the season of the place, a factor per degree on the start's ρ (what
is still there) and on the state's own word (what the way over the mesh takes off), for the end of the day and for its mean,
least squares over the four years of ``--train``; and what every one of their days leaves, from which the members draw. ``--year``
is unseen: the rms error of ρ as it was (the start's carried along) and as it is now.

    python scripts/topo/fine_part.py collect --part 0/4     (NCORE_STARTS = the 18 UTC starts; four processes, a minute each)
    python scripts/topo/fine_part.py fit --name f1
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


def daily(a, dates, v):
    """The daily means of the field ``v`` [len(dates), (L,) lat, lon]."""
    y = {k: np.load(os.path.join(ROOT, a.daily, str(k), f"{v}.npy"), mmap_mode="r") for k in sorted({d.year for d in dates})}
    return np.stack([np.asarray(y[d.year][d.timetuple().tm_yday - 1], np.float32) for d in dates])


def collect(a):
    import torch

    import residual_memory as rm
    first, last = dt.date(min(a.train), 1, 1), dt.date(a.year, 12, 30)
    days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    i, n = (int(x) for x in a.part.split("/"))
    days = days[len(days) * i // n:len(days) * (i + 1) // n]
    fc, _, _ = rm.world(argparse.Namespace(data=a.daily, world=a.world))
    m = fc.models["w"]
    out = os.path.join(ROOT, a.rests)
    os.makedirs(out, exist_ok=True)
    A = {k: np.lib.format.open_memmap(os.path.join(out, f"{k}.{i}.npy"), mode="w+", dtype=np.float16, shape=(len(days), len(NAMES), len(fc.lat), len(fc.lon)))
         for k in ("start", "mean")}
    rest = lambda x: (stack(x) - stack(m.own_word(x))).view(len(x["sp"]), -1, len(fc.lat), len(fc.lon)).numpy()  # noqa: E731
    t0 = time.time()
    with torch.no_grad():
        for j in range(0, len(days), 12):
            ds = days[j:j + 12]
            x, _ = fc.initial_state([d.isoformat() for d in ds])
            y = {v: torch.tensor(daily(a, [d + dt.timedelta(days=1) for d in ds], v)).to(x[v].dtype) for v in FIELDS}
            y.update({k: x[k] for k in x if k not in y})
            A["start"][j:j + len(ds)], A["mean"][j:j + len(ds)] = rest(x), rest(y)
    for v in A.values():
        v.flush()
    np.save(os.path.join(out, f"days.{i}.npy"), np.array([d.isoformat() for d in days]))
    print(f"{len(days)} days ({time.time() - t0:.0f} s)", flush=True)


def fit(a):
    import torch
    src = os.path.join(ROOT, a.rests)
    parts = sorted(int(f.split(".")[1]) for f in os.listdir(src) if f.startswith("days."))
    days = [dt.date.fromisoformat(str(d)) for p in parts for d in np.load(os.path.join(src, f"days.{p}.npy"))]
    if any((q - p).days != 1 for p, q in zip(days, days[1:])):
        raise SystemExit("the days of the collection do not follow one another")
    R = {k: [np.load(os.path.join(src, f"{k}.{p}.npy"), mmap_mode="r") for p in parts] for k in ("start", "mean")}
    T, (H, W) = len(days) - 1, R["start"][0].shape[2:]  # the end of a day is the start of the next one
    lat, lon = -90.0 + 180.0 * (np.arange(H) + 0.5) / H, 360.0 * np.arange(W) / W
    to_coef, to_grid, deg = (x.astype(np.float32) if x.ndim == 2 else x for x in harmonics(lat, lon, a.top))
    nxt = [d + dt.timedelta(days=1) for d in days[:T]]
    yday = lambda ds: np.array([d.timetuple().tm_yday - 1 for d in ds])  # noqa: E731
    S = {"start": season(yday(days[:T])), "next": season(yday(nxt))}
    train, test = np.array([d.year in a.train for d in days[:T]]), np.array([d.year == a.year for d in days[:T]])
    C, K = len(NAMES), a.top + 1
    ck = {"lat": lat, "lon": lon, "top": a.top, "names": NAMES, "train": a.train, "doy": yday([d for d, t in zip(days, train) if t]),
          "rest": {k: np.zeros((3, C, H * W), np.float32) for k in ("start", "mean", "end")}, "own": {k: np.zeros((3, C, H * W), np.float32) for k in ("mean", "end")},
          "alpha": {k: np.zeros((C, K), np.float32) for k in ("mean", "end")}, "phi": {k: np.zeros((C, K), np.float32) for k in ("mean", "end")},
          "beyond": {k: np.zeros(C, np.float32) for k in ("mean", "end")}}
    out = os.path.join(ROOT, a.out_dir)
    os.makedirs(out, exist_ok=True)
    left = np.lib.format.open_memmap(os.path.join(out, f"{a.name}_left.npy"), mode="w+", dtype=np.float16, shape=(int(train.sum()), 2, C, H * W))
    w = np.repeat(np.cos(np.deg2rad(lat)), W)
    w = (w / w.sum()).astype(np.float32)
    ms = lambda e: float((e**2 @ w).mean())  # noqa: E731
    whole, field = {}, None
    result = {"train": a.train, "year": a.year, "rms error, unseen: carried along | now": {}}
    for c, name in enumerate(NAMES):
        v = name.rstrip("0123456789")
        k = None if v == "sp" else LEVELS.index(int(name[len(v):]))
        if v != field:  # the analyses themselves: the starts and the daily means
            starts = {y: np.load(os.path.join(ROOT, a.starts, str(y), f"{v}.npy"), mmap_mode="r") for y in sorted({d.year for d in days})}
            means = {y: np.load(os.path.join(ROOT, a.daily, str(y), f"{v}.npy"), mmap_mode="r") for y in sorted({d.year for d in days})}
            field = v
        at = lambda f, d: f[d.year][d.timetuple().tm_yday - 1] if k is None else f[d.year][d.timetuple().tm_yday - 1, k]  # noqa: E731
        whole["mean"] = np.stack([np.asarray(at(means, d), np.float32) for d in nxt]).reshape(T, -1) / SCALE[v]
        whole["end"] = np.stack([np.asarray(at(starts, d), np.float32) for d in nxt]).reshape(T, -1) / SCALE[v]
        s = np.concatenate([x[:, c] for x in R["start"]]).astype(np.float32).reshape(T + 1, -1)
        rest = {"start": s[:-1], "end": s[1:], "mean": np.concatenate([x[:, c] for x in R["mean"]]).astype(np.float32).reshape(T + 1, -1)[:-1]}

        def anomaly(x, when, keep):
            keep[:, c] = np.linalg.lstsq(S[when][train].astype(np.float64), x[train], rcond=None)[0]
            return x - S[when] @ keep[:, c]
        x = anomaly(rest["start"], "start", ck["rest"]["start"])
        cx = x @ to_coef.T
        bx = x - cx @ to_grid.T
        row = []
        for i, q in enumerate(("mean", "end")):
            y = anomaly(rest[q], "next", ck["rest"][q])
            u = anomaly(whole[q] - rest[q], "next", ck["own"][q])
            cy, cu = y @ to_coef.T, u @ to_coef.T
            for n in range(K):
                m = deg == n
                X = np.stack([cx[train][:, m].ravel(), cu[train][:, m].ravel()], 1).astype(np.float64)
                ck["alpha"][q][c, n], ck["phi"][q][c, n] = np.linalg.solve(X.T @ X + 1e-9 * np.trace(X.T @ X) * np.eye(2), X.T @ cy[train][:, m].ravel())
            by = y - cy @ to_grid.T
            ck["beyond"][q][c] = (bx[train] * by[train]).sum() / (bx[train] ** 2).sum()
            e = y - (cx * ck["alpha"][q][c][deg] + cu * ck["phi"][q][c][deg]) @ to_grid.T - ck["beyond"][q][c] * bx
            left[:, i, c] = e[train]
            row += [ms((rest["start"] - rest[q])[test]) ** 0.5 * SCALE[v], ms(e[test]) ** 0.5 * SCALE[v]]
        result["rms error, unseen: carried along | now"][name] = row
        if name in ("z500", "z850", "t500", "t850", "u250", "u850", "v250", "q700", "sp"):
            print(f"{name:5s} rms error of the fine part, {a.year}: mean of the day {row[0]:.3g} -> {row[1]:.3g} ({(row[1] / row[0]) ** 2:.2f} of the square), its end {row[2]:.3g} -> {row[3]:.3g} "
                  f"({(row[3] / row[2]) ** 2:.2f})", flush=True)
    left.flush()
    torch.save(ck, os.path.join(out, f"{a.name}.pt"))
    json.dump(result, open(os.path.join(out, f"{a.name}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["collect", "fit"])
    ap.add_argument("--daily", default="data/era5_5p625_daily")
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--world", default="runs/topo/f5.arg")
    ap.add_argument("--rests", default="runs/topo/residue")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--out-dir", default="runs/topo/fine")
    ap.add_argument("--name", default="f1")
    ap.add_argument("--top", type=int, default=31, help="the harmonics on the grid that get a factor of their own")
    a = ap.parse_args()
    {"collect": collect, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
