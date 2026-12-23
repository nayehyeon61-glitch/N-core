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

written as half floats: <out>/<year>/board.npy [times, 6 rows, 6, 32, 64].

    python scripts/topo/refined_board.py fetch --years 2013 2014 …
    OMP_NUM_THREADS=1 python scripts/topo/refined_board.py board --years 2013 --part 0/4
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
LEVELS = (250, 500, 850)
ROWS = tuple(f"{v}{p}" for v in ("vo", "t") for p in LEVELS)
KEPT = ("high", "low", "owner", "east", "north", "variance")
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


def cells(lat, lon, clat, clon):
    """For every point of the fine grid: its coarse cell, its offset from the cell's centre (in half widths) to the
    east and north, its area."""
    j = np.clip(np.round((lat - clat[0]) / (clat[1] - clat[0])).astype(int), 0, len(clat) - 1)
    i = np.round((lon - clon[0]) / (clon[1] - clon[0])).astype(int) % len(clon)
    dy = (lat - clat[j]) / (clat[1] - clat[0]) * 2
    dx = ((lon - clon[i] + 180) % 360 - 180) / (clon[1] - clon[0]) * 2
    area = np.cos(np.deg2rad(lat)).clip(0.005)
    J, I = np.meshgrid(j, i, indexing="ij")
    return (J * len(clon) + I).ravel(), np.broadcast_to(dx, J.shape).ravel(), np.broadcast_to(dy[:, None], J.shape).ravel(), np.broadcast_to(area[:, None], J.shape).ravel()


class Board:
    """The fields of a batch of times [F, 6, lat, lon] → what every coarse cell shows of their pairs and moments."""

    def __init__(self, lat, lon, clat, clon, sd):
        import torch
        from ncore.manifold.persistence import MergeForest, grid_edges
        self.shape, self.C = (len(clat), len(clon)), len(clat) * len(clon)
        self.forest = MergeForest(grid_edges(len(lat), len(lon)), len(lat) * len(lon))
        c, dx, dy, w = cells(lat, lon, clat, clon)
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x))  # noqa: E731
        self.c, self.dx, self.dy, self.w = t(c), t(dx).float(), t(dy).float(), t(w).float()
        self.sd = t(np.repeat(np.asarray(sd)[:, :, None], len(lon), 2).reshape(len(sd), -1)).float()  # [6, V]
        self.mass = torch.zeros(self.C).index_add_(0, self.c, self.w)

    def __call__(self, x):
        import torch
        F, R = x.shape[:2]
        f = torch.as_tensor(x).reshape(F, R, -1) / self.sd[None]
        V = f.shape[-1]
        g = f.reshape(F * R, V)
        out = torch.zeros(F * R, len(KEPT), self.C)
        owner = []
        for k, sign in enumerate((-1.0, 1.0)):  # highs are the lows of −f
            t = self.forest.lows(sign * g)
            d = t.death - t.birth
            d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))  # the oldest component never dies: no depth
            v = t.vertex
            slot = t.field * self.C + self.c[v]
            best = torch.zeros(F * R * self.C).scatter_reduce(0, slot, d.float(), "amax")
            out[:, k] = best.view(F * R, self.C)
            owner.append(d[t.node].view(F * R, V).float())  # the depth of the pair whose basin a point lies in
        own = torch.where(owner[0] >= owner[1], owner[0], -owner[1])
        mean = lambda y: torch.zeros(F * R, self.C).index_add_(1, self.c, y * self.w) / self.mass  # noqa: E731
        out[:, 2] = mean(own)
        m = mean(g)
        r = g - m[:, self.c]
        out[:, 3], out[:, 4], out[:, 5] = mean(r * self.dx), mean(r * self.dy), mean(r * r)
        return out.view(F, R, len(KEPT), *self.shape)


def board(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    os.makedirs(a.out, exist_ok=True)
    clim, sd = reference(a)
    st, co = np.load(os.path.join(a.fine, "static.npz")), np.load(os.path.join(a.coarse, "static.npz"))
    B = Board(st["lat"].astype(float), st["lon"].astype(float), co["lat"].astype(float), co["lon"].astype(float), sd)
    p, n = (int(v) for v in a.part.split("/"))
    for y in a.years:
        T = np.load(os.path.join(a.fine, str(y), "vo.npy"), mmap_mode="r").shape[0]
        lo, hi = T * p // n, T * (p + 1) // n
        path = os.path.join(a.out, f"{y}.p{p}of{n}")
        if os.path.exists(path + ".npy"):
            continue
        out = np.zeros((hi - lo, len(ROWS), len(KEPT), *B.shape), np.float16)
        t0 = time.time()
        for i in range(lo, hi, a.batch):
            j = min(hi, i + a.batch)
            out[i - lo:j - lo] = B(anomaly(a, y, slice(i, j), clim)).numpy().astype(np.float16)
            if (i - lo) // a.batch % 20 == 0:
                print(f"{y} part {a.part}: {j - lo}/{hi - lo} times ({time.time() - t0:.0f} s)", flush=True)
        np.save(path + ".tmp.npy", out)
        os.replace(path + ".tmp.npy", path + ".npy")
        print(f"{y} part {a.part} done ({time.time() - t0:.0f} s)", flush=True)
        ps = [os.path.join(a.out, f"{y}.p{k}of{n}.npy") for k in range(n)]
        if all(os.path.exists(q) for q in ps):
            whole = np.concatenate([np.load(q) for q in ps])
            assert len(whole) == T
            np.save(os.path.join(a.out, f"{y}.tmp.npy"), whole)
            os.replace(os.path.join(a.out, f"{y}.tmp.npy"), os.path.join(a.out, f"{y}.npy"))
            json.dump({"rows": ROWS, "kept": KEPT, "times": T}, open(os.path.join(a.out, "about.json"), "w"))
            print(f"{y} whole", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fetch", "board"])
    ap.add_argument("--years", type=int, nargs="+", default=[2013, 2014, 2015, 2016, 2017, 2018, 2019])
    ap.add_argument("--ref", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--fine", default=os.path.join(ROOT, "data", "era5_1p5_topo"))
    ap.add_argument("--coarse", default=os.path.join(ROOT, "data", "era5_5p625_daily"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "topo", "board"))
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"fetch": fetch, "board": board}[a.mode](a)


if __name__ == "__main__":
    main()
