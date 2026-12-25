"""The board of the refined field: the persistent pairs of the 1.5° field, seen from the cells of the 5.625° grid
(design.md §65.31).

감자 (12-24 01:22–01:27): the operator has to learn p(z | (y|x)). x is the coarse state, y the field that panel 1
refines it to, z the combination of the topology of that refined field, and then how the combination changes in time.

``board``: every 6 hours, for relative vorticity and temperature on 250, 500 and 850 hPa of the 1.5° analyses
(``fetch``), the departure from the climate of that place, season and hour, and all its highs and lows: the pairs of
the 0-dimensional persistent homology on the grid closed over the poles. A pair's depth is its persistence over the
departure's own rms at that latitude. Per 5.625° cell and row it keeps

    high, low    the depth of the deepest high / low whose centre lies in the cell (0: none)
    owner        every point lies in the basin of one high and of one low: the depth of the deeper one, a high's positive,
                 a low's negative, in the mean of the cell
    east, north, variance    moments of the refined field about its cell mean: its slopes and its variance (what a
                             refinement holds apart from the topology)

written as half floats: <out>/<year>.npy [times, 6 rows, 6, 32, 64]; and where in its cell the deepest high and the deepest low lies (design.md §65.45), to
the north and to the east of the centre, 254 to a cell: <out>/<year>.place.npy [times, 6 rows, 2, 2, 32, 64].

The strongest high and the strongest low of the globe never die, so they have no depth and the board lacks them. ``--season`` lets them end at the
season's value; ``mend`` puts them into boards made without it (``--of``), which takes seconds a year (design.md §65.51).

    python scripts/topo/refined_board.py fetch --years 2013 2014 …
    OMP_NUM_THREADS=1 python scripts/topo/refined_board.py board --years 2013 --part 0/4
    python scripts/topo/refined_board.py mend --years 2013 --of runs/topo/board --out runs/topo/board_full
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.stochastic.refined import KEPT, LEVELS, ROWS, Board  # noqa: E402

STORED = {"vo": ("vorticity", 1e5, 0.0), "t": ("temperature", 1.0, -250.0)}  # stored = value · scale + shift (half floats)


def fetch(a):
    """Relative vorticity and temperature of the 1.5° store, 6-hourly, on LEVELS."""
    import ncore.data.wb2_download as w
    w.STORE = w.STORES["1.5"]
    os.makedirs(a.fine, exist_ok=True)
    meta = w._meta()
    lev = w._read_1d("level", meta).astype(int).tolist()
    ks = [lev.index(p) for p in LEVELS]
    np.savez(os.path.join(a.fine, "static.npz"), lat=w._read_1d("latitude", meta), lon=w._read_1d("longitude", meta), levels=np.array(LEVELS))
    for y in a.years:
        os.makedirs(os.path.join(a.fine, str(y)), exist_ok=True)
        i0, i1 = w._time_index(meta, y)
        for short, (name, scale, shift) in STORED.items():
            path = os.path.join(a.fine, str(y), short + ".npy")
            if os.path.exists(path):
                continue
            t0 = time.time()
            rest = meta[f"{name}/.zarray"]["shape"][1:]
            out = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16, shape=(i1 - i0, len(ks), rest[-1], rest[-2]))
            for j0 in range(i0, i1, 96):
                j1 = min(i1, j0 + 96)
                out[j0 - i0:j1 - i0] = (w._fetch_range(name, meta, j0, j1, a.workers)[:, ks] * scale + shift).astype(np.float16)
            out.flush()
            del out
            os.replace(path + ".tmp.npy", path)
            print(y, short, f"{time.time() - t0:.0f} s", flush=True)


def evenings(a):
    """The analyses of 18 UTC alone, from which the forecasts of the day's frame set out (``closer.analyses``): of the days ``--days`` or of every
    day of ``--years``. The files have the shape of a whole year and room on the disk for what is in them; an hour not fetched is 0."""
    import concurrent.futures as cf
    import datetime as dt

    import ncore.data.wb2_download as w
    w.STORE = w.STORES["1.5"]
    meta = w._meta()
    lev = w._read_1d("level", meta).astype(int).tolist()
    ks = [lev.index(p) for p in LEVELS]
    days = [dt.date.fromisoformat(d) for d in a.days or ()]
    for y in sorted({d.year for d in days}) or a.years:
        os.makedirs(os.path.join(a.fine, str(y)), exist_ok=True)
        i0, i1 = w._time_index(meta, y)
        at = i0 + 3 + 4 * np.array([d.timetuple().tm_yday - 1 for d in days if d.year == y] or np.arange((i1 - i0) // 4))
        t0 = time.time()
        for short, (name, scale, shift) in STORED.items():
            path, za = os.path.join(a.fine, str(y), short + ".npy"), meta[f"{name}/.zarray"]
            if os.path.exists(path):
                out = np.lib.format.open_memmap(path, mode="r+")
            else:
                out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(i1 - i0, len(ks), za["shape"][-1], za["shape"][-2]))
            todo = np.array([j for j in at if not out[j - i0].any()], int)

            def chunk(c, n=za["chunks"][0]):
                x = w._decode(w._get(f"{w.STORE}/{name}/{c}.0.0.0"), za)
                for j in todo[todo // n == c]:
                    out[j - i0] = (np.swapaxes(x[j - c * n, ks], -1, -2) * scale + shift).astype(np.float16)

            with cf.ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(chunk, np.unique(todo // za["chunks"][0])))
            out.flush()
        print(f"{y}: {len(at)} evenings ({time.time() - t0:.0f} s)", flush=True)


def read(a, year, i):
    """[times i, 6 rows, lat, lon] in 1e-5/s and K − 250."""
    return np.concatenate([np.load(os.path.join(a.fine, str(year), f"{v}.npy"), mmap_mode="r")[i].astype(np.float32) for v in STORED], 1)


def season(day):
    w = 2 * np.pi * np.asarray(day, float) / 365.25
    return np.stack([np.ones_like(w), np.cos(w), np.sin(w)], 1)


def reference(a):
    """What the pairs are taken of: the departure from the climate of the years ``--ref`` (mean and annual cycle at
    every point, for each of the four hours by itself, so neither the ground's standing vortices nor the day's
    heating counts as a structure), and its unit, the rms of the departure at every latitude. (clim [4, 3, 6, lat,
    lon], sd [6, lat])"""
    path = os.path.join(a.out, "reference.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["clim"], z["sd"]
    G, B = np.zeros((4, 3, 3)), 0.0
    for y in a.ref:
        T = np.load(os.path.join(a.fine, str(y), "vo.npy"), mmap_mode="r").shape[0]
        for i in range(0, T, 40):
            x = read(a, y, slice(i, min(T, i + 40)))
            S = season(np.arange(i, i + len(x)) / 4)
            if not isinstance(B, np.ndarray):
                B = np.zeros((4, 3, *x.shape[1:]))
            for h in range(4):
                k = np.arange(i, i + len(x)) % 4 == h
                G[h] += S[k].T @ S[k]
                B[h] += np.tensordot(S[k].T, x[k], 1)
    clim = np.stack([np.linalg.solve(G[h], B[h].reshape(3, -1)).reshape(B[h].shape) for h in range(4)]).astype(np.float32)
    s, n = 0.0, 0
    for y in a.ref:
        T = np.load(os.path.join(a.fine, str(y), "vo.npy"), mmap_mode="r").shape[0]
        for i in range(0, T, 29):
            s, n = s + (anomaly(a, y, slice(i, i + 1), clim).astype(np.float64) ** 2).mean((0, -1)), n + 1
    sd = np.sqrt(s / n)  # [6, lat]
    sd[:, [0, -1]] = sd[:, [1, -2]]  # a pole row is one point
    sd = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9.0, mode="valid"), 1, sd).astype(np.float32)
    np.savez(path + ".tmp.npz", clim=clim, sd=sd)
    os.replace(path + ".tmp.npz", path)
    return clim, sd


def anomaly(a, year, i, clim):
    x = read(a, year, i)
    k = np.arange(i.start, i.start + len(x))
    S = season(k / 4).astype(np.float32)
    return x - np.stack([np.tensordot(S[j], clim[k[j] % 4], 1) for j in range(len(x))])


def board(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    os.makedirs(a.out, exist_ok=True)
    clim, sd = reference(a)
    st, co = np.load(os.path.join(a.fine, "static.npz")), np.load(os.path.join(a.coarse, "static.npz"))
    B = Board(st["lat"].astype(float), st["lon"].astype(float), co["lat"].astype(float), co["lon"].astype(float), sd, season=a.season)
    p, n = (int(v) for v in a.part.split("/"))
    for y in a.years:
        T = np.load(os.path.join(a.fine, str(y), "vo.npy"), mmap_mode="r").shape[0]
        lo, hi = T * p // n, T * (p + 1) // n
        path = os.path.join(a.out, f"{y}.p{p}of{n}")
        if os.path.exists(path + ".npy") and os.path.exists(path + ".place.npy"):
            continue
        out, place = np.zeros((hi - lo, len(ROWS), len(KEPT), *B.shape), np.float16), np.zeros((hi - lo, len(ROWS), 2, 2, *B.shape), np.int8)
        t0 = time.time()
        for i in range(lo, hi, a.batch):
            j = min(hi, i + a.batch)
            x, at = B(anomaly(a, y, slice(i, j), clim), places=True)
            out[i - lo:j - lo], place[i - lo:j - lo] = x.numpy().astype(np.float16), (254 * at).round().to(torch.int8).numpy()
            if (i - lo) // a.batch % 20 == 0:
                print(f"{y} part {a.part}: {j - lo}/{hi - lo} times ({time.time() - t0:.0f} s)", flush=True)
        kept = {"": out, ".place": place}
        for k, v in kept.items():
            np.save(path + ".tmp.npy", v)
            os.replace(path + ".tmp.npy", f"{path}{k}.npy")
        print(f"{y} part {a.part} done ({time.time() - t0:.0f} s)", flush=True)
        ps = [os.path.join(a.out, f"{y}.p{k}of{n}") for k in range(n)]
        if all(os.path.exists(f"{q}{k}.npy") for q in ps for k in kept):
            for k in kept:
                whole = np.concatenate([np.load(f"{q}{k}.npy") for q in ps])
                assert len(whole) == T
                np.save(os.path.join(a.out, f"{y}.tmp.npy"), whole)
                os.replace(os.path.join(a.out, f"{y}.tmp.npy"), os.path.join(a.out, f"{y}{k}.npy"))
            json.dump({"rows": ROWS, "kept": KEPT, "times": T, "season": bool(a.season)}, open(os.path.join(a.out, "about.json"), "w"))
            print(f"{y} whole", flush=True)


def with_season(out):
    """Do the boards in the directory ``out`` have the strongest high and low of every field?"""
    path = os.path.join(out, "about.json")
    return os.path.exists(path) and bool(json.load(open(path)).get("season", False))


def mended(x, sd, B, board, place):
    """The boards [T, 6, 6, H, W] and places [T, 6, 2, 2, H, W] of the fields x [T, 6, lat, lon] that ``B`` (without ``season``) has made, with the
    strongest high and low of every field in them, whose depth is what they depart from the season."""
    T, C = len(x), B.C
    f = (x / np.asarray(sd)[None, :, :, None]).reshape(T * len(ROWS), -1).astype(np.float32)
    board, place = np.array(board), np.array(place)
    c, dy, dx, at = B.c.numpy(), B.dy.numpy(), B.dx.numpy(), np.arange(len(f))
    for k, g in enumerate((f, -f)):  # KEPT begins with the highs and the lows
        v = g.argmax(1)
        depth = g[at, v].astype(np.float16)
        d, p = board[:, :, k].reshape(-1, C), place[:, :, k].reshape(len(f), 2, C)
        on = depth > d[at, c[v]]
        d[at[on], c[v[on]]] = depth[on]
        p[at[on], :, c[v[on]]] = np.round(254 * 0.5 * np.stack([dy[v[on]], dx[v[on]]], 1)).astype(np.int8)
        board[:, :, k], place[:, :, k] = d.reshape(board[:, :, k].shape), p.reshape(place[:, :, k].shape)
    return board, place


def mend(a):
    assert a.of and os.path.realpath(a.of) != os.path.realpath(a.out), "--of: the boards to be mended, --out: another directory"
    os.makedirs(a.out, exist_ok=True)
    z = np.load(os.path.join(a.of, "reference.npz"))
    clim, sd = z["clim"], z["sd"]
    if not os.path.exists(os.path.join(a.out, "reference.npz")):
        np.savez(os.path.join(a.out, "reference.npz"), clim=clim, sd=sd)
    json.dump({"rows": ROWS, "kept": KEPT, "season": True, "mended": a.of}, open(os.path.join(a.out, "about.json"), "w"))
    st, co = np.load(os.path.join(a.fine, "static.npz")), np.load(os.path.join(a.coarse, "static.npz"))
    B = Board(st["lat"].astype(float), st["lon"].astype(float), co["lat"].astype(float), co["lon"].astype(float), sd)
    for y in a.years:
        t0, old = time.time(), [np.load(os.path.join(a.of, f"{y}{k}.npy"), mmap_mode="r") for k in ("", ".place")]
        T, more = len(old[0]), 0
        new = [np.lib.format.open_memmap(os.path.join(a.out, f"{y}{k}.tmp.npy"), "w+", v.dtype, v.shape) for k, v in zip(("", ".place"), old)]
        for i in range(0, T, 16):
            j = slice(i, min(T, i + 16))
            b, p = mended(anomaly(a, y, j, clim), sd, B, old[0][j], old[1][j])
            more += int((b != old[0][j]).sum())
            new[0][j], new[1][j] = b, p
        for k, v in zip(("", ".place"), new):
            v.flush()
            os.replace(os.path.join(a.out, f"{y}{k}.tmp.npy"), os.path.join(a.out, f"{y}{k}.npy"))
        print(f"{y}: {more} of {2 * len(ROWS) * T} strongest highs and lows put in ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fetch", "evenings", "board", "mend"])
    ap.add_argument("--days", nargs="+", help="evenings: these days (YYYY-MM-DD) alone")
    ap.add_argument("--years", type=int, nargs="+", default=[2013, 2014, 2015, 2016, 2017, 2018, 2019])
    ap.add_argument("--ref", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--fine", default=os.path.join(ROOT, "data", "era5_1p5_topo"))
    ap.add_argument("--coarse", default=os.path.join(ROOT, "data", "era5_5p625_daily"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "topo", "board"))
    ap.add_argument("--season", action="store_true", help="board: the strongest high and low end at the season's value")
    ap.add_argument("--of", help="mend: the directory of the boards made without --season")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"fetch": fetch, "evenings": evenings, "board": board, "mend": mend}[a.mode](a)


if __name__ == "__main__":
    main()
