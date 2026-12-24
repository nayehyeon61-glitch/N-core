"""The dynamics of the combination of the refined field's persistent pairs inside a forecast, six hours at a time (design.md §65.42).

감자 (12-24 01:27): the operator has to understand how the combination changes in time. A pair of the 1.5° field lives about six hours; an
operator that goes on in steps of six hours (``day_board.py --step 6``) leaves its board at every one of them (``ito_exchange.py --save-fields``:
<world>.hours.npy [dates, members, days, 4, 12, lat, lon], the first six hours after the start). Beside the boards of the analyses at the same hours:

  held     share of the area with a deep pair (deeper than four fifths of its kind in the years ``--train``)
  born     share of the deep pairs that were not there 6, 12, 18, 24 hours before
  placed   correlation of the members' mean board with the true one, both without the mean of the season and hour
  bound    the law of the combinations (``board_combinations.py``): which kinds are in a cell together, which follows which 6 and 24 hours
           later, and which lie in the cells around, slope and correlation of the forecast's numbers on nature's (the numbers: <world>_law.npz),
           beside what nature itself gives on the days of the forecast

    python scripts/topo/board_hours.py runs/topo/w4z_2017:w4z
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
import board_combinations as bc  # noqa: E402
import day_net as dn  # noqa: E402
from board_dynamics import alike, departing  # noqa: E402

BACK = 4  # steps of six hours
GROUPS = {"vorticity": slice(0, 6), "temperature": slice(6, 12)}


def dynamics(boards, w):
    """(area with deep pairs [S, K], born [S, BACK, K]) along ``boards`` [N, S + 1, K, H, W] of zeros and ones: the shares of the area ``w`` [H, W], and of
    the deep pairs those that were not there 1 … BACK steps before (NaN before the start)."""
    mean = lambda x: (x * w).sum((-2, -1)).mean(0)  # noqa: E731
    S = boards.shape[1] - 1
    held, born = np.stack([mean(boards[:, s]) for s in range(1, S + 1)]), np.full((S, BACK, boards.shape[2]), np.nan)
    for s in range(1, S + 1):
        for b in range(1, min(BACK, s) + 1):
            born[s - 1, b - 1] = mean(boards[:, s] & ~boards[:, s - b]) / np.maximum(held[s - 1], 1e-9)
    return held, born


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="DIR:world")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    a = ap.parse_args()
    d, name = a.run.rsplit(":", 1)
    dates = [dt.date.fromisoformat(x) for x in json.load(open(os.path.join(d, "result.json")))["meta"]["dates"]]
    f = np.load(os.path.join(d, f"{name}.hours.npy"), mmap_mode="r")
    f = f.reshape(*f.shape[:2], -1, *f.shape[4:])
    N, M, S, K, H, W = f.shape
    q, area = SimpleNamespace(board=a.board), sum(bc.belts(H).values())
    w = np.repeat(area[:, None], W, 1) / (area.sum() * W)
    read = lambda days, step: dn.board_channels(q, days, -6 * step, ("high", "low"))  # noqa: E731  ``step`` · 6 h after 18 UTC of the days
    # nature: the depth that counts as deep, and the law of the combinations in the years of the fit
    first = dt.date(min(a.train), 1, 1)
    some = [first + dt.timedelta(days=k) for k in range(0, (dt.date(max(a.train), 12, 28) - first).days, 3)]
    past = np.stack([read(some, s) for s in range(5)], 1)  # [days, 5, K, H, W]: 18 UTC and the four hours after it
    cut = np.array([np.quantile(v[v > 0], 0.8) for v in past[::2, 0].transpose(1, 0, 2, 3).reshape(K, -1)], np.float32)[:, None, None]
    kinds = lambda deep: bc.as_kinds(deep.reshape(-1, K, H, W).astype(np.float32))  # noqa: E731
    past = kinds(past >= cut).reshape(-1, 5, K, H, W)
    nature = {}
    for b, u in bc.belts(H).items():
        nature[b] = (*bc.law(past[:, 0], past[:, 1], u), bc.law(past[:, 0], past[:, 4], u)[1], bc.around(past[:, 1], u))
    # the same season and hour in those years
    lo, hi = first, dt.date(max(a.train), 12, 28)
    days = lambda y, s: [min(max(dt.date(y, x.month, min(x.day, 28)) + dt.timedelta(days=s), lo), hi) for x in dates]  # noqa: E731
    season = [departing(np.stack([read(days(y, s), h) for y in a.train for s in range(-10, 21, 3)], 1)) for h in range(4)]
    clim, off = (np.stack([season[(s + 1) % 4][k] for s in range(S)], 1) for k in (0, 1))  # [N, S, K, …]
    true = np.stack([read(dates, s) for s in range(S + 1)], 1)  # [N, S + 1, K, H, W]
    out, deep = {"dates": [str(x) for x in dates], "cut": cut.ravel().tolist()}, true >= cut
    windows = {f"days {x}–{y}": slice(4 * (x - 1), 4 * y) for x, y in ((1, 1), (2, 3), (4, 7), (8, 10)) if 4 * y <= S}

    def laws(path):
        """{(window, belt): the four laws} along ``path`` [N, S + 1, K, H, W] of zeros and ones."""
        v = {}
        for t, s in windows.items():
            back = max(s.start - 3, 0)
            six, day = ([kinds(path[:, i + k: s.stop + 1 - n + k]) for k in (0, n)] for i, n in ((s.start, 1), (back, 4)))
            v.update({(t, b): (*bc.law(*six, u), bc.law(*day, u)[1], bc.around(six[1], u)) for b, u in bc.belts(H).items()})
        return v

    mean, own, bound, control = np.zeros_like(true[:, 1:]), 0.0, {}, laws(deep)
    for m in range(M):  # each from the start's board
        path = np.concatenate([true[:, :1], f[:, m].astype(np.float32)], 1)
        mean += path[:, 1:] / M
        path = path >= cut
        own = own + np.concatenate([v.reshape(S, -1, K) for v in dynamics(path, w)], 1) / M
        for key, v in laws(path).items():
            bound[key] = [x / M + y for x, y in zip(v, bound.get(key, (0,) * len(v)))]
    r = alike(mean, true[:, 1:], clim, off, lambda v: (v * w).sum((-2, -1)))
    nat, own = dynamics(deep, w), (own[:, 0], own[:, 1:])
    out.update(held=[v[0].tolist() for v in (nat, own)], born=[v[1].tolist() for v in (nat, own)], placed=r.tolist(), bound={})
    print(f"{N} dates, {M} members, {S} steps of six hours")
    for g, k in GROUPS.items():
        for t, s in windows.items():
            v = [f"{x[0][s][:, k].mean():.3f}; " + " ".join(f"{u:.2f}" for u in np.nanmean(x[1][s][:, :, k], (0, 2))) for x in (nat, own)]
            print(f"  {g:11s} {t:10s} area with deep pairs; new after 6 12 18 24 h: nature {v[0]} | forecast {v[1]}")
        show = [n for n in (1, 2, 3, 4, 8, 12, 20, 28, 40) if n <= S]
        print(f"  {g:11s} placed after " + ", ".join(f"{6 * n} h {r[n - 1, k].mean():.2f}" for n in show))
    names = ("together", "6 h later", "24 h later", "around")
    np.savez(os.path.join(d, f"{name}_law.npz"), **{f"{b}, {t}, {k}": x for (b, t), v in {**{(b, "nature"): v for b, v in nature.items()},
                                                    **{(b, t): v for (t, b), v in bound.items()}}.items() for k, x in zip(names, v)})
    for (t, b), v in bound.items():
        v, u = ({k: bc.beside(p, n) for k, p, n in zip(names, x, nature[b])} for x in (v, control[t, b]))
        out["bound"][f"{t}, {b}"], out["bound"][f"{t}, {b}, nature's own days"] = v, u
        print(f"  {t:10s} {b:8s} slope (correlation), nature's own days: " + " | ".join(
            f"{k} {v[k][0]:.2f} ({v[k][1]:.3f}), {u[k][0]:.2f} ({u[k][1]:.3f})" for k in names), flush=True)
    json.dump(out, open(os.path.join(d, f"{name}_hours.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
