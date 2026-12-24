"""What makes a pair be born or die within six hours: the dynamics of the combinations as factors one can read (design.md §65.44).

감자 (12-24 01:27): the operator has to understand how a combination changes in time. ``board_combinations.py`` measures it as correlations,
in which a pair that lives on, one that is born and one that dies are mixed. Here they are told apart. Kinds of pairs and "deep" are
those of ``board_combinations.py``; a pair may move by a cell in six hours, so

  born    a deep pair where there was none of its kind six hours ago in the cell or in the eight around it
  died    a deep pair of which six hours later none of its kind is left in the cell or in the eight around it

and for every kind i that is there now, in the same cell or beside it, the factor by which it raises or lowers the rate at which kind j is born
there, or dies there, in the next six hours: 1, it does not matter. The errors are those of a jackknife over months (nature) or dates.
A forecast's boards of every six hours (NAME.hours.npy) are held against nature's on the same days: the slope of the logarithms of its
factors on nature's of 2013–2016, and their correlation.

    python scripts/topo/pair_lives.py [runs/topo/w5_2017:w5 …]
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
from board_combinations import KINDS, as_kinds, belts, beside  # noqa: E402

PLACES = {"2 W": (0, -2), "1 W": (0, -1), "here": (0, 0), "1 E": (0, 1), "2 E": (0, 2), "poleward": (1, 0), "equatorward": (-1, 0)}  # (cells toward the pole, cells to the east)


def near(x):
    """[T, K, H, W]: is there one in the cell or in the eight around it?"""
    x = x | np.roll(x, 1, -1) | np.roll(x, -1, -1)
    y = x.copy()
    y[..., 1:, :] |= x[..., :-1, :]
    y[..., :-1, :] |= x[..., 1:, :]
    return y


def at(x, place):
    """x as seen from every cell at the ``place`` (cells toward the pole of its half, cells to the east); nothing beyond the pole or the equator."""
    p, e = place
    x, h = np.roll(x, -e, -1), x.shape[-2] // 2
    if p == 0:
        return x
    y = np.zeros_like(x)
    south, north = x[..., :h, :], x[..., h:, :]
    if p > 0:
        y[..., 1:h, :], y[..., h:-1, :] = south[..., :-1, :], north[..., 1:, :]
    else:
        y[..., : h - 1, :], y[..., h + 1:, :] = south[..., 1:, :], north[..., :-1, :]
    return y


def count(now, later, w):
    """Two boards of deep pairs six hours apart [T, K, H, W] (bool) → {"born", "died": (events, chances)}, each [K, K, places + 1]: the area
    ``w`` [H] where kind j is born (could be), with kind i at the place; the last column has no condition."""
    W = w[:, None].astype(np.float32)
    flat = lambda v: v.transpose(1, 0, 2, 3).reshape(v.shape[1], -1)  # noqa: E731
    free, gone = ~near(now), now & ~near(later)
    out = {k: [np.zeros((now.shape[1], now.shape[1], len(PLACES) + 1)) for _ in range(2)] for k in ("born", "died")}
    seen = [flat(at(now, p)).astype(np.float32) for p in PLACES.values()]
    for k, pair in {"born": (later & free, free), "died": (gone, now)}.items():
        for n, v in enumerate(pair):
            v = flat(v * W)
            for s, x in enumerate(seen):
                out[k][n][:, :, s] = v @ x.T
            out[k][n][:, :, -1] = v.sum(1)[:, None]
    return {k: np.stack(v) for k, v in out.items()}  # [2, j, i, places + 1]


def factors(c):
    """counts [blocks, 2, j, i, places + 1] → (rate [j], the factors [j, i, places], the errors of their logarithms)"""
    rate = lambda t: t[0] / np.maximum(t[1], 1e-9)  # noqa: E731
    log = lambda t: np.log(np.maximum(rate(t)[..., :-1], 1e-9) / rate(t)[..., -1:])  # noqa: E731
    total = c.sum(0)
    each = np.stack([log(total - b) for b in c])
    return rate(total)[:, 0, -1], np.exp(log(total)), np.sqrt(((each - each.mean(0)) ** 2).sum(0) * (len(c) - 1) / len(c))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="DIR:world with the boards of every six hours")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--out", default="runs/topo/pair_lives.json")
    a = ap.parse_args()
    q = SimpleNamespace(board=a.board)

    def every_six(start, days):
        """The boards of the four hours of ``days`` days from 00 UTC of ``start`` on, in kinds [4 · days, K, H, W]."""
        ds = [start + dt.timedelta(days=k) for k in range(days)]
        x = np.stack([dn.board_channels(q, ds, b, ("high", "low")) for b in (18, 12, 6, 0)], 1)
        return as_kinds(x.reshape(4 * days, *x.shape[2:]))

    first = dt.date(min(a.train), 1, 1)
    z = as_kinds(dn.board_channels(q, [first + dt.timedelta(days=k) for k in range((dt.date(max(a.train), 12, 31) - first).days + 1)][::6], 0, ("high", "low")))
    cut = np.array([np.quantile(v[v > 0], 0.8) for v in z.transpose(1, 0, 2, 3).reshape(12, -1)], np.float32)[:, None, None]  # as board_combinations.py
    areas, law, out = belts(z.shape[-2]), {}, {"kinds": KINDS, "places": list(PLACES), "nature": {}}
    months = [dt.date(y, m, 1) for y in a.train for m in range(1, 13)]
    counts = {b: [] for b in areas}
    for m in months:
        x = every_six(m, ((m.replace(day=28) + dt.timedelta(days=4)).replace(day=1) - m).days) >= cut
        for b, w in areas.items():
            counts[b].append(count(x[:-1], x[1:], w))
    for b in areas:
        for k in ("born", "died"):
            r, f, e = law[b, k] = factors(np.stack([c[k] for c in counts[b]]))
            out["nature"][f"{b}, {k}"] = {"rate": r.tolist(), "factor": f.tolist(), "error": e.tolist()}
            print(f"\n{b}: how often a pair {'is born where none was near' if k == 'born' else 'dies'} within six hours, and what raises (lowers) it most")
            for j, name in enumerate(KINDS):
                o = [(i, s) for i in range(12) for s in range(len(PLACES)) if (i != j or (k == "died" and s in (0, 4))) and e[j, i, s] < 0.1]
                o.sort(key=lambda t: f[j][t])
                say = lambda t: f"{KINDS[t[0]]} {list(PLACES)[t[1]]} ×{f[j][t]:.2f}"  # noqa: E731
                print(f"  {name:20s} {100 * r[j]:5.1f} %   " + "; ".join(say(t) for t in o[::-1][: a.top]) + "   |   " + "; ".join(say(t) for t in o[: a.top]))

    def held(name, counts):
        for b in areas:
            for k in ("born", "died"):
                r, f, e = factors(np.stack([c[b][k] for c in counts]))
                r0, f0, e0 = law[b, k]
                own = np.zeros(f.shape, bool)
                own[np.arange(12), np.arange(12)] = True  # a kind beside itself: excluded by what "born" means
                ok = (e < 0.25) & (e0 < 0.1) & ~own
                s, c = beside(np.log(f[ok]), np.log(f0[ok]))
                out.setdefault(name, {})[f"{b}, {k}"] = {"rate": r.tolist(), "slope": s, "correlation": c, "numbers": int(ok.sum()), "factor": f.tolist(), "error": e.tolist()}
                print(f"{name:22s} {b:8s} {k}: rate over nature's {np.mean(r / r0):.3f} ({np.min(r / r0):.2f}–{np.max(r / r0):.2f}); its factors' slope {s:.2f}, correlation {c:.3f} ({ok.sum()} numbers)", flush=True)

    for run in a.runs:
        d, w = run.rsplit(":", 1)
        dates = [dt.date.fromisoformat(x) for x in json.load(open(os.path.join(d, "result.json")))["meta"]["dates"]]
        f = np.load(os.path.join(d, f"{w}.hours.npy"), mmap_mode="r")  # [N, M, D, 4, 12, H, W]
        print()
        ours, true = [], []
        for n, day in enumerate(dates):
            x = every_six(day + dt.timedelta(days=1), f.shape[2]) >= cut
            true.append({b: count(x[:-1], x[1:], area) for b, area in areas.items()})
            c = []
            for m in range(f.shape[1]):
                x = as_kinds(np.asarray(f[n, m], np.float32).reshape(-1, *f.shape[4:])) >= cut
                c.append({b: count(x[:-1], x[1:], area) for b, area in areas.items()})
            ours.append({b: {k: sum(v[b][k] for v in c) for k in ("born", "died")} for b in areas})
        held("nature on these days", true)
        held(w, ours)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
