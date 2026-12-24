"""The lows of an ensemble's mean, taken from the mean of the fields and from the mean of the boards (design.md §65.50).

For every date and day of a forecast: the lows and highs (persistent pairs, as departures from the season) of nature, of every member, of the
members' mean field, and of the board that is proven to be nearest to all the members' (``ncore.manifold.mean_board``). A low of nature is found
if the board shows one of its own within ``--near`` kilometres, one for one. A mean field is flatter than weather and a board of four members has
pairs of a quarter of the depth, so every kind of board is asked for its deepest lows, as many as nature has on that lead over all the dates:

    both / all = found / (nature's + shown − found)

The brackets are 95 % of the draws of whole dates. The last lines take the pairs of the mean board as statements: of the lows that are deep in the
members that hold them, how many does nature have, by the number of members that hold the pair.

    python scripts/topo/mean_board.py runs/topo/w6_2017:w6 [more runs, judged together] [--fields z500 sp] [--out FILE.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_ends as de  # noqa: E402

from ncore.manifold.combination import best  # noqa: E402
from ncore.manifold.mean_board import best_mean, board, way  # noqa: E402
from ncore.manifold.persistence import grid_edges  # noqa: E402

ROWS = {"z500": 0, "sp": 4}  # of NAME.ends.npy
SPANS = ((1, 3), (4, 6), (7, 10))


def season(starts, field, day, levels, years=range(2009, 2017)):
    """[lat, lon]: the mean of the ``years`` over the 21 days around ``day`` (every second one)."""
    f, p = de.FIELD[field]
    k = (day.timetuple().tm_yday - 1 + np.arange(-10, 11, 2)) % 365
    past = (np.load(os.path.join(starts, str(y), f"{f}.npy"), mmap_mode="r")[k] for y in years)
    return np.mean([(a if p is None else a[:, levels.index(p)]).mean(0, dtype=np.float64) for a in past], 0)


def found(nature, shown, near):
    """How many of the pairs ``nature`` have one of ``shown`` within ``near`` km, one for one: as many as can be, and of those the nearest."""
    if not len(nature.sign) or not len(shown.sign):
        return 0
    km = way(nature.place, shown.place)
    i, j = np.nonzero(km < near)
    return int((best(i, j, 1e3 * near - km[i, j], len(nature.sign), len(shown.sign)) >= 0).sum())


def share(T):
    """[…, (found, nature's, shown)] → found over all, summed over all but the last axis."""
    f, n, s = T.reshape(-1, 3).sum(0)
    return f / max(1, n + s - f)


def read(run, name, field, starts, reach, unit, least, zone):
    """{kind: [dates][days] of the lows of one kind of board}; "a member" holds the M members' boards."""
    static = np.load(os.path.join(starts, "static.npz"))
    levels, lat, lon = [int(p) for p in static["levels"]], np.radians(static["lat"].astype(float)), np.radians(static["lon"].astype(float))
    la, lo = (v.ravel() for v in np.meshgrid(lat, lon, indexing="ij"))
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    among, edges = (np.abs(np.degrees(la)) > zone[0]) & (np.abs(np.degrees(la)) < zone[1]), grid_edges(len(lat), len(lon))
    of = lambda f: board(f.ravel(), edges, xyz, least, among)  # noqa: E731
    lows = lambda b: b.where(b.sign == 1)  # noqa: E731
    x = np.load(os.path.join(run, f"{name}.ends.npy"), mmap_mode="r")
    dates = [dt.date.fromisoformat(d[:10]) for d in json.load(open(os.path.join(run, "result.json")))["meta"]["dates"]]
    out = {k: [[] for _ in dates] for k in ("nature", "a member", "mean of the fields", "mean of the boards")}
    for n, start in enumerate(dates):
        for k in range(x.shape[2]):
            day = start + dt.timedelta(days=k + 1)
            clim = season(starts, field, day, levels)
            f = np.asarray(x[n, :, k, ROWS[field]], np.float64) - clim
            members = [of(v) for v in f]
            for kind, b in zip(out, (lows(of(de.analysis(starts, field, [day], levels)[0] - clim)), [lows(b) for b in members], lows(of(f.mean(0))),
                                     lows(best_mean(members, reach, unit)[0]))):
                out[kind][n].append(b)
    return out


def table(R, deep, near):
    """{kind: [days, dates, (found, nature's, shown)]}, every kind showing on every lead as many lows as nature has deeper than ``deep``."""
    out = {}
    nature = [[b.where(b.depth > deep) for b in days] for days in R["nature"]]
    for kind, V in R.items():
        if kind == "nature":
            continue
        V = [[b if isinstance(b, list) else [b] for b in days] for days in V]
        M, T = len(V[0][0]), np.zeros((len(V[0]), len(V), 3))
        for k in range(len(V[0])):
            want, depth = sum(len(days[k].sign) for days in nature), np.sort(np.concatenate([b.depth for days in V for b in days[k]]))[::-1]
            least = depth[min(M * want, len(depth)) - 1] if want and len(depth) else np.inf
            for n in range(len(V)):
                b = [v.where(v.depth >= least) for v in V[n][k]]
                T[k, n] = sum(found(nature[n][k], v, near) for v in b) / M, len(nature[n][k].sign), sum(len(v.sign) for v in b) / M
        out[kind] = T
    return out


def kept(R, deep, near):
    """[days, members, (true, said)]: the lows of the mean board that are deeper than ``deep`` in the members that hold them, by the number of
    those members; true, if nature has one there (of any depth)."""
    M = len(R["a member"][0][0])
    C = np.zeros((len(R["nature"][0]), M, 2))
    for true, said in zip(R["nature"], R["mean of the boards"]):
        for k, (y, b) in enumerate(zip(true, said)):
            by = np.round(b.held * M).astype(int) - 1
            for h in range(M):
                v = b.where((by == h) & (b.depth > deep * b.held))
                C[k, h] += found(y, v, near), len(v.sign)
    return C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="DIR:NAME", help="forecasts with NAME.ends.npy, judged together")
    ap.add_argument("--fields", nargs="+", default=["z500", "sp"], choices=list(ROWS))
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--reach", type=float, default=1000.0, help="km of a way that costs as much as one --unit of depth")
    ap.add_argument("--unit", type=float, default=900.0, help="m²/s² or Pa")
    ap.add_argument("--least", type=float, default=300.0, help="pairs shallower than this are left out")
    ap.add_argument("--deep", type=float, default=1000.0, help="nature's lows to be found are deeper than this")
    ap.add_argument("--near", type=float, default=700.0, help="km")
    ap.add_argument("--zone", type=float, nargs=2, default=(22.0, 75.0), metavar=("FROM", "TO"), help="degrees of latitude, both halves")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    result = {}
    for field in a.fields:
        boards = [read(*r.split(":"), field, a.starts, a.reach, a.unit, a.least, a.zone) for r in a.runs]
        parts = [table(R, a.deep, a.near) for R in boards]
        T, C = {k: np.concatenate([p[k] for p in parts], 1) for k in parts[0]}, sum(kept(R, a.deep, a.near) for R in boards)
        days, N = next(iter(T.values())).shape[:2]
        rng = np.random.default_rng(0)
        print(f"{field}: {int(next(iter(T.values()))[..., 1].sum())} lows of nature on {N} dates; found within {a.near:.0f} km over all, by day")
        for kind, t in T.items():
            print(f"  {kind:20s}" + " ".join(f"{share(t[k]):5.2f}" for k in range(days)))
        result[field] = {k: [share(t[d]) for d in range(days)] for k, t in T.items()}
        for lo, hi in SPANS:
            if hi > days:
                continue
            A, B = T["mean of the boards"][lo - 1:hi], T["mean of the fields"][lo - 1:hi]
            draws = [share(A[:, i]) - share(B[:, i]) for i in rng.integers(0, N, (a.draws, N))]
            band = np.percentile(draws, [2.5, 97.5])
            print(f"  days {lo}–{hi}: a member {share(T['a member'][lo - 1:hi]):.3f}, mean of the fields {share(B):.3f}, of the boards {share(A):.3f}, "
                  f"difference {share(A) - share(B):+.3f} ({band[0]:+.3f} … {band[1]:+.3f})")
            result[field][f"days {lo}-{hi}"] = {"member": share(T["a member"][lo - 1:hi]), "fields": share(B), "boards": share(A), "band": band.tolist()}
        for lo, hi in SPANS:
            if hi <= days:
                c = C[lo - 1:hi].sum(0)
                print(f"  days {lo}–{hi}: nature has the low that is held by " + ", ".join(f"{h + 1}: {t / max(1, n):.2f} (of {n:.0f})" for h, (t, n) in enumerate(c)))
                result[field][f"days {lo}-{hi}"]["held"] = c.tolist()
    if a.out:
        json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
