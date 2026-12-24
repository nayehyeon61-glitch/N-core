"""Which persistent pairs of the refined field go together, and what a combination turns into on the next day (design.md §65.39).

감자 (12-24 01:27): the operator has to know the combination of the topology and the dynamics by which it changes in time. A cell of 5.625°
has twelve kinds of pairs: the vorticity's cyclonic and anticyclonic ones (the highs of the northern half are the lows of the southern) and
the temperature's warm and cold ones, at 250, 500 and 850 hPa; a pair is deep if it is deeper than four fifths of the pairs of its kind in
2013–2016. Measured on nature's boards of every day of these years, and on the boards that the members of a forecast carry on:

  together   the correlation of deep pairs of kind i and of kind j in the same cell (66 numbers)
  follows    the correlation of a deep pair of kind i today with one of kind j tomorrow, s cells farther east (144 · 7 numbers)
  around     the correlation of a deep pair of kind i with one of kind j in the next cell but one or two to the east or in the next one
             toward the pole, at the same time (144 · 3 numbers): how the pairs lie beside each other

in the tropics (|φ| < 30°) and outside them. A forecast whose topology moves as nature's does has nature's numbers on every day; the scores
are the slope of its numbers on nature's (1: as strong), their correlation (1: the same combinations) and, as the measure of what twelve
dates can tell, the same of nature's own boards on the forecast's days.

    python scripts/topo/board_combinations.py runs/topo/o2f_2017:o2f [--beside runs/topo/board_baseline/hres_2017.board.npy]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_net as dn  # noqa: E402

KINDS = [f"{r} {k}" for r in ("vo250", "vo500", "vo850") for k in ("cyclonic", "anticyclonic")] + [f"{r} {k}" for r in ("t250", "t500", "t850") for k in ("warm", "cold")]
EAST = range(-2, 5)  # cells of 5.625°
LAWS = ("together", "follows", "around")
LEADS = {"days 1–3": (0, 3), "days 4–7": (3, 7), "days 8–10": (7, 10)}


def as_kinds(z):
    """Boards [..., 12, H, W] with the vorticity's highs and lows of the southern half (the first rows) exchanged."""
    z, s = z.copy(), z.shape[-2] // 2
    south = z[..., :6, :s, :]
    z[..., :6, :s, :] = south[..., [1, 0, 3, 2, 5, 4], :, :]
    return z


def belts(H):
    lat = -90 + 180 * (np.arange(H) + 0.5) / H
    w = np.cos(np.deg2rad(lat))
    return {"tropics": w * (np.abs(lat) < 30), "outside": w * (np.abs(lat) >= 30)}


def correlation(x, y, w, shifts=(0,)):
    """[kinds, kinds, shifts]: the correlation of x [T, K, H, W] with y ``s`` cells farther east, over the times and the area ``w`` [H]."""
    w = w[:, None] / (w.sum() * x.shape[-1] * len(x))
    mx, my = ((v * w).sum((0, 2, 3)) for v in (x, y))
    sx, sy = (np.sqrt(m - m * m) for m in (mx, my))  # of zeros and ones
    a, out = (x * w).transpose(1, 0, 2, 3).reshape(x.shape[1], -1), []
    for s in shifts:
        out.append((a @ np.roll(y, -s, -1).transpose(1, 0, 2, 3).reshape(y.shape[1], -1).T - np.outer(mx, my)) / np.outer(sx, sy))
    return np.stack(out, -1)


def law(today, tomorrow, w):
    """(together [66], follows [144 · 7]) of the deep pairs of two days in a row [T, K, H, W]."""
    i, j = np.triu_indices(today.shape[1], 1)
    return correlation(tomorrow, tomorrow, w)[i, j, 0], correlation(today, tomorrow, w, EAST)


def around(x, w):
    """[kinds · kinds · 3]: the deep pairs of kind i in the cells of ``x`` [T, K, H, W] and those of kind j one and two cells to the east and one toward the pole."""
    h, H, inner = np.arange(x.shape[-2]), x.shape[-2], w.copy()
    poleward = np.clip(np.where(h < H // 2, h - 1, h + 1), 0, H - 1)
    inner[[0, -1]] = 0  # nothing is nearer to the pole than these
    return np.concatenate([correlation(x, x, w, (1, 2)), correlation(x, x[:, :, poleward], inner)], -1)


def beside(x, y):
    """(slope through zero of x on y, correlation)"""
    x, y = x.ravel(), y.ravel()
    return float(x @ y / (y @ y)), float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="DIR:world")
    ap.add_argument("--beside", nargs="*", default=[], help="boards of other forecasts for the same dates (``board_baseline.py``)")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    a = ap.parse_args()
    q = SimpleNamespace(board=a.board)
    read = lambda days: as_kinds(dn.board_channels(q, days, 0, ("high", "low")))  # noqa: E731
    first = dt.date(min(a.train), 1, 1)
    days = [first + dt.timedelta(days=k) for k in range((dt.date(max(a.train), 12, 31) - first).days + 1)]
    z = read(days)
    cut = np.array([np.quantile(v[v > 0], 0.8) for v in z[::6].transpose(1, 0, 2, 3).reshape(12, -1)], np.float32)[:, None, None]
    deep = lambda v: (v >= cut).astype(np.float32)  # noqa: E731
    z, areas = deep(z), belts(z.shape[-2])
    numbers = lambda x, y, w: (*law(x, y, w), around(y, w))  # noqa: E731
    nature = {b: numbers(z[:-1], z[1:], w) for b, w in areas.items()}
    halves = {b: [numbers(z[p][:-1], z[p][1:], w) for p in (slice(0, len(z) // 2), slice(len(z) // 2, None))] for b, w in areas.items()}
    for b in areas:
        two = [beside(x, y) for x, y in zip(*halves[b])]
        print(f"nature, two halves of the years, {b}: " + "; ".join(f"{k} slope {s:.2f} correlation {r:.3f}" for k, (s, r) in zip(LAWS, two)))
        t, i, j = nature[b][1], *np.triu_indices(12, 1)
        best = np.argsort(-np.abs(nature[b][0]))[:6]
        print("  most often together (or apart): " + "; ".join(f"{KINDS[i[n]]} + {KINDS[j[n]]} {nature[b][0][n]:+.2f}" for n in best))
        off = [(t[p, r, s], KINDS[p], KINDS[r], EAST[s]) for p in range(12) for r in range(12) for s in [int(np.abs(t[p, r]).argmax())] if p != r]
        print("  what follows another kind most: " + "; ".join(f"{p} → {r} {s:+d} cells {v:+.2f}" for v, p, r, s in sorted(off, key=lambda v: -abs(v[0]))[:6]))
    d, w = a.run.rsplit(":", 1)
    dates = [dt.date.fromisoformat(x) for x in json.load(open(os.path.join(d, "result.json")))["meta"]["dates"]]
    boards = {w: os.path.join(d, f"{w}.board.npy"), **{os.path.basename(p).split(".")[0]: p for p in a.beside}}
    boards = {k: as_kinds(np.load(p).astype(np.float32)) for k, p in boards.items()}  # [N, M, D, K, H, W]
    D = max(f.shape[2] for f in boards.values())
    true, out = np.stack([read([x + dt.timedelta(days=k) for x in dates]) for k in range(D + 1)], 1)[:, None], {}
    for what, f in {"nature on these days": true[:, :, 1:], **boards}.items():
        path = np.concatenate([np.repeat(true[:, :, :1], f.shape[1], 1), f], 2)  # from the board of the start
        for name, (k0, k1) in LEADS.items():
            k1 = min(k1, f.shape[2])
            today, tomorrow = (deep(path[:, :, s].reshape(-1, *path.shape[3:])) for s in (slice(k0, k1), slice(k0 + 1, k1 + 1)))
            for b, area in areas.items():
                v = {k: beside(x, y) for k, x, y in zip(LAWS, numbers(today, tomorrow, area), nature[b])}
                out[f"{what}, {name}, {b}"] = {k: list(x) for k, x in v.items()}
                print(f"{what:20s} {name:10s} {b:8s} " + " | ".join(f"{k}: slope {s:.2f} correlation {r:.3f}" for k, (s, r) in v.items()), flush=True)
    json.dump(out, open(os.path.join(d, f"{w}_combinations.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
