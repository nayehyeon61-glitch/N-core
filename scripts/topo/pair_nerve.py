"""The nerve of the pairs' combination: which pairs of different kinds belong together, what it does to their lives, and in which order a storm is put together
(design.md §65.45 (6) and (9)).

감자 (12-24 01:27, 17:12): how the combination changes in time is to be understood, and combining is a topological operation, not a sum of numbers.

Take the refined field's pairs as a cover of the globe. Two of different kinds overlap when the one lies where the partner of the other is to be expected, and the kinds
that a pair is bound to are the simplex of the nerve in which it stands. ``bind`` learns where partners lie: of the pairs of the kind l around one of the kind k, one
is its own with the chance p, at a normally distributed offset, and the others are strewn about (expectation-maximisation). Nothing else is put in.

``lives``   how often a pair has died six hours later, by how many kinds it is bound to and by which, against unbound ones of its kind, depth and latitude;
``cycle``   how the simplex around a cyclone at 500 hPa changes in six hours: which partner joins, which leaves, by who is there already.

The simplices are the vertices of a graph, a partner that joins or leaves is an edge. A = ln (how often forward / how often backward) is a 1-cochain on it, and how many
are in each state enters it as a coboundary. So the sum of A around a loop is a matter of the class [A] in H¹ of the graph alone. Where all loops sum to nothing time has
no direction (Kolmogorov's criterion; Schnakenberg's cycle affinities); what they sum to tells which partner comes first and by how much.

    python scripts/topo/pair_nerve.py pairs --years 2016 --part 0/4          # … 3/4: every pair of the refined field → runs/topo/chains/2016.p0of4.npz
    python scripts/topo/pair_nerve.py bind  --years 2016                     # → runs/topo/chains/nerve.npz
    python scripts/topo/pair_nerve.py lives --years 2017 --every 1
    python scripts/topo/pair_nerve.py cycle --years 2013 2014 2015 2016 --every 3 --groups 2

The boards (refined_board.py) have but the deepest pair of every kind in a cell; here all of them count. ``pairs`` needs the refined field (refined_board.py fetch, board),
the others the wind and the costs of the pairs, too (pair_chains.py winds, learn).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "topo")]
from ncore.manifold.combination import best  # noqa: E402
from ncore.stochastic.chain import Costs  # noqa: E402
from ncore.stochastic.refined import MOVES, ROWS  # noqa: E402

RADIUS, K = 6371.0, 2 * len(ROWS)
KINDS = [f"{r} {s}" for r in ROWS for s in (("cyclonic", "anticyclonic") if r.startswith("vo") else ("warm", "cold"))]
STORM = ("vo500 cyclonic", "vo250 cyclonic", "vo850 cyclonic", "t250 warm", "t500 cold")  # the first one is followed, the others join and leave
CLOSE = 260.0  # km: a relation says where the partner is if its offset is spread no wider than this


def on_sphere(lat, lon):
    a, o = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], -1)


def apart(lat0, lon0, lat1, lon1):
    """km to the east and to the north from the places 0 to the places 1."""
    north = np.deg2rad(lat1 - lat0) * RADIUS
    return np.deg2rad((lon1 - lon0 + 180) % 360 - 180) * RADIUS * np.cos(np.deg2rad(0.5 * (lat0 + lat1))), north


def find(a, batch: int = 8):
    """All pairs of the refined field that are deeper than .3: when, of which kind (highs and lows of the ROWS in turn), at which point, how deep."""
    import torch
    import refined_board as rb
    from ncore.manifold.persistence import MergeForest, grid_edges
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    b = argparse.Namespace(fine=os.path.join(ROOT, a.fine), out=os.path.join(ROOT, a.board))
    with np.load(os.path.join(b.out, "reference.npz")) as r, np.load(os.path.join(b.fine, "static.npz")) as s:
        clim, unit, H, W = r["clim"], torch.as_tensor(np.repeat(r["sd"][:, :, None], len(s["lon"]), 2)).float().flatten(1), len(s["lat"]), len(s["lon"])
    forest, (p, n) = MergeForest(grid_edges(H, W), H * W), (int(v) for v in a.part.split("/"))
    for y in a.years:
        T, got, t0 = np.load(os.path.join(b.fine, str(y), "vo.npy"), mmap_mode="r").shape[0], [], time.time()
        for i in range(T * p // n, T * (p + 1) // n, batch):
            x = torch.as_tensor(rb.anomaly(b, y, slice(i, min(T * (p + 1) // n, i + batch)), clim)).float()
            x = (x.reshape(len(x), len(ROWS), -1) / unit).flatten(0, 1)
            for low, sign in enumerate((-1.0, 1.0)):
                f = forest.lows(sign * x)
                depth = f.death - f.birth
                ok = torch.isfinite(depth) & (depth > 0.3)
                row = f.field[ok].numpy()
                got.append(((i + row // len(ROWS)).astype(np.int16), (2 * (row % len(ROWS)) + low).astype(np.int8), f.vertex[ok].numpy().astype(np.uint16), depth[ok].numpy().astype(np.float16)))
        got = [np.concatenate(v) for v in zip(*got)]
        order, path = np.lexsort((got[1], got[0])), os.path.join(ROOT, a.out, f"{y}.p{p}of{n}")
        np.savez(path + ".tmp.npz", **{k: v[order] for k, v in zip(("t", "kind", "vertex", "depth"), got)})
        os.replace(path + ".tmp.npz", path + ".npz")
        print(f"{y} part {a.part}: {len(order)} pairs ({time.time() - t0:.0f} s)", flush=True)


def pairs(a, year):
    """The pairs of a year's analyses, in the order of time and kind: t, kind (cyclonic ones even on both hemispheres), sign (the kind as it is stored), depth, lat, lon."""
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(ROOT, a.out, f"{year}.p*of*.npz")))]
    P = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "kind", "vertex", "depth")}
    keep = P["depth"] >= 0.3
    with np.load(os.path.join(ROOT, a.fine, "static.npz")) as s:
        lat, lon = s["lat"].astype(float), s["lon"].astype(float)
    v, sign = P["vertex"][keep], P["kind"][keep].astype(int)
    la = lat[v // len(lon)]
    return {"t": P["t"][keep].astype(int), "sign": sign, "kind": np.where((sign < K // 2) & (la < 0), sign ^ 1, sign), "depth": P["depth"][keep].astype(float), "lat": la, "lon": lon[v % len(lon)]}


def carried(P, wind, lat, lon):
    """(lat, lon) of the pairs after six hours in the ``wind`` {t: [6, H, W]} of the time after theirs, by the midpoint rule."""
    level, U = P["sign"] // 2 % 3, np.stack([wind[t] for t in np.unique(P["t"]) + 1])
    n = np.unique(P["t"], return_inverse=True)[1]

    def at(y, x):
        fy, fx = ((y - lat[0]) / (lat[1] - lat[0])).clip(0, len(lat) - 1.001), (x / (lon[1] - lon[0])) % len(lon)
        j, i = fy.astype(int), fx.astype(int)
        p, q = fy - j, fx - i
        return [sum(U[n, 2 * level + c, j + dj, (i + di) % len(lon)] * (p if dj else 1 - p) * (q if di else 1 - q) for dj in (0, 1) for di in (0, 1)) for c in (0, 1)]

    def go(u, v, hours):
        s = np.asarray(MOVES)[level] * hours * 3.6 / RADIUS
        return (P["lat"] + np.rad2deg(v * s)).clip(-90, 90), (P["lon"] + np.rad2deg(u * s / np.cos(np.deg2rad(P["lat"])).clip(0.05))) % 360

    return go(*at(*go(*at(P["lat"], P["lon"]), 3)), 6)


def followed(a, q, year, every, kinds=range(K)):
    """The pairs of every ``every``-th analysis of a year and of the ones after them, and for each of the former the number of the one as which it goes on in the best
    combination (−1: it has died; −2: it is one of the latter)."""
    from scipy.spatial import cKDTree
    P = pairs(a, year)
    with np.load(os.path.join(ROOT, a.starts, "static.npz")) as s, np.load(os.path.join(ROOT, a.out, "wind.npz")) as w:
        lat, lon, there = s["lat"].astype(float), s["lon"].astype(float), np.where(w["year"] == year)[0]
        wind = {int(w["index"][i]): u for i, u in zip(there, w["wind"][there]) if np.isfinite(u).all()}
    times = np.array([t for t in range(4, P["t"].max(), every) if t + 1 in wind])
    keep = np.isin(P["t"], np.r_[times, times + 1]) & np.isin(P["kind"], list(kinds))
    P = {k: v[keep] for k, v in P.items()}
    old = np.where(np.isin(P["t"], times))[0]
    y, x = carried({k: v[old] for k, v in P.items()}, wind, lat, lon)
    X = lambda la, lo, t, k: np.c_[on_sphere(la, lo), 10.0 * (K * t + k)]  # noqa: E731  only pairs of one time and kind are near each other
    near = cKDTree(X(y, x, P["t"][old] + 1, P["sign"][old])).sparse_distance_matrix(cKDTree(X(P["lat"], P["lon"], P["t"], P["sign"])), 2 * np.sin(600 / RADIUS / 2), output_type="ndarray")
    i, j, km = near["i"], near["j"], 2 * np.arcsin(near["v"] / 2) * RADIUS
    z, here, there = np.log1p(P["depth"]), Costs.group(P["sign"][old], y), Costs.group(P["sign"], P["lat"])
    way = np.exp(-0.5 * (km[:, None] / q.wide[here[i]]) ** 2) / (2 * np.pi * (q.wide[here[i]] / 1e3) ** 2)
    mate = np.full(len(z), -2)
    mate[old] = best(i, j, q.gain(here[i], Costs.depth(z[old][i]), Costs.depth(z[j]), there[j], way), len(old), len(z))
    return P, mate, times


def around(P, a, b, km):
    """Of the pairs a and b of one time all that are nearer than ``km``: (i, j, offsets [n, 2]: km to the east and toward the pole), by their numbers in a and b."""
    from scipy.spatial import cKDTree
    X = lambda n: np.c_[on_sphere(P["lat"][n], P["lon"][n]), 10.0 * P["t"][n]]  # noqa: E731
    near = cKDTree(X(a)).sparse_distance_matrix(cKDTree(X(b)), 2 * np.sin(km / RADIUS / 2), output_type="ndarray")
    i, j = near["i"], near["j"]
    east, north = apart(P["lat"][a[i]], P["lon"][a[i]], P["lat"][b[j]], P["lon"][b[j]])
    return i, j, np.stack([east, north * np.sign(P["lat"][a[i]])], 1)


def normal(x, mean, spread):
    """[n]: the normal law of the offsets x (km), per 10⁶ km²."""
    v = x - mean
    return np.exp(-0.5 * np.einsum("na,ab,nb->n", v, np.linalg.inv(spread), v)) / (2 * np.pi * np.sqrt(np.linalg.det(spread / 1e6)))


def partner(i, x, n, strewn, km: float = 400.0, rounds: int = 60):
    """(p, mean [2], covariance [2, 2]): with what chance one of the n pairs has a partner of its own among those at the offsets x (``i``: whose they are), and where it lies;
    ``strewn``: how many others there are in 10⁶ km²."""
    p, mean, spread = 0.5, np.zeros(2), np.eye(2) * km**2
    for _ in range(rounds):
        u = p * normal(x, mean, spread) / strewn
        own = u / (1 - p + np.bincount(i, u, n))[i]
        p = float(np.clip(own.sum() / n, 0.005, 0.98))
        mean = own @ x / own.sum()
        spread = ((x - mean) * own[:, None]).T @ (x - mean) / own.sum() + np.eye(2) * 30.0**2
    return p, mean, spread


def bind(a):
    """Where the partners lie, for every two kinds: p, mean, spread, strewn [K, K]."""
    law, t0 = dict(p=np.full((K, K), 0.01), mean=np.zeros((K, K, 2)), spread=np.tile(np.eye(2) * 400.0**2, (K, K, 1, 1)), strewn=np.ones((K, K))), time.time()
    lo, hi = max(a.belt[0] - 12, 0), min(a.belt[1] + 12, 90)
    area = 4 * np.pi * (RADIUS / 1e3) ** 2 * (np.sin(np.deg2rad(hi)) - np.sin(np.deg2rad(lo)))
    P, steps = [], 0
    for y in a.years:
        Q = pairs(a, y)
        keep = np.isin(Q["t"] % a.every, a.first) & (Q["depth"] > a.deep) & (np.abs(Q["lat"]) >= lo) & (np.abs(Q["lat"]) < hi)
        steps += len(np.unique(Q["t"][keep]))
        P.append({k: v[keep] + (10**5 * y if k == "t" else 0) for k, v in Q.items()})
    P = {k: np.concatenate([Q[k] for Q in P]) for k in P[0]}
    inside = (np.abs(P["lat"]) >= a.belt[0]) & (np.abs(P["lat"]) < a.belt[1])
    for k in range(K):
        for m in range(K):
            one, two = np.where((P["kind"] == k) & inside)[0], np.where(P["kind"] == m)[0]
            if k != m and min(len(one), len(two)) >= 200:
                i, _, x = around(P, one, two, 1500.0)
                law["strewn"][k, m] = len(two) / steps / area
                law["p"][k, m], law["mean"][k, m], law["spread"][k, m] = partner(i, x, len(one), law["strewn"][k, m])
    np.savez(os.path.join(ROOT, a.nerve), **law)
    print(f"{steps} analyses of {a.years}, pairs deeper than {a.deep:g} at {a.belt[0]:g}–{a.belt[1]:g}° ({time.time() - t0:.0f} s); relations that say where the partner is:")
    for k, m in zip(*np.where(near_enough(law) & (law["p"] > 0.05))):
        times = law["p"][k, m] / (2 * np.pi * np.sqrt(np.linalg.det(law["spread"][k, m] / 1e6))) / law["strewn"][k, m]
        print(f"  {KINDS[k]:18s} → {KINDS[m]:18s} {law['p'][k, m]:.2f}, {law['mean'][k, m, 0]:+.0f} km to the east, {law['mean'][k, m, 1]:+.0f} toward the pole, spread {wide(law)[k, m]:.0f} km,"
              f" {times:.0f} times as many as by chance")
    return law


def wide(law):
    return np.sqrt(np.trace(law["spread"], axis1=-2, axis2=-1) / 2)


def near_enough(law):
    return wide(law) < CLOSE


def bound(law, P, who, deep, kinds=range(K)):
    """[n, K]: how likely each of the pairs ``who`` has a partner of its own of the ``kinds`` among the pairs ``deep``."""
    out = np.zeros((len(who), K))
    for m in kinds:
        two = deep[P["kind"][deep] == m]
        for k in np.unique(P["kind"][who]):
            one = np.where(P["kind"][who] == k)[0]
            if k != m and len(two) and near_enough(law)[k, m]:
                i, _, x = around(P, who[one], two, 1300.0)
                u = np.bincount(i, law["p"][k, m] * normal(x, law["mean"][k, m], law["spread"][k, m]) / law["strewn"][k, m], len(one))
                out[one, m] = u / (1 - law["p"][k, m] + u)
    return out


def costs(a):
    with np.load(os.path.join(ROOT, a.costs)) as c:
        return Costs(**dict(c))


def inside(a, P, among):
    """The numbers of the pairs ``among`` that are deep and lie in the belt."""
    la = np.abs(P["lat"])
    return np.where(among & (P["depth"] > a.deep) & (la >= a.belt[0]) & (la < a.belt[1]))[0]


def lives(a, least: int = 60):
    """How often pairs die, by the simplex that they are in."""
    with np.load(os.path.join(ROOT, a.nerve)) as f:
        law = dict(f)
    simplex, dead, usual = [], [], []
    for y in a.years:
        P, mate, _ = followed(a, costs(a), y, a.every)
        who, deep = inside(a, P, mate > -2), np.where((mate > -2) & (P["depth"] > a.deep))[0]
        W, kind = bound(law, P, who, deep) > 0.5, P["kind"][who]
        cls = (kind * 12 + Costs.depth(np.log1p(P["depth"][who]))) * 4 + np.digitize(np.abs(P["lat"][who]), np.linspace(*a.belt, 5)[1:-1])
        d, alone = mate[who] < 0, ~W.any(1)
        rate = np.bincount(cls[alone], d[alone], K * 48) / np.maximum(np.bincount(cls[alone], minlength=K * 48), 1)
        simplex.append((W @ (1 << np.arange(K))) | (1 << kind)), dead.append(d), usual.append(rate[cls])
    simplex, dead, usual = (np.concatenate(v) for v in (simplex, dead, usual))
    size = np.array([bin(s).count("1") for s in simplex])
    ratio = lambda s: (dead[s].sum() / usual[s].sum(), np.sqrt(max(dead[s].sum(), 1)) / usual[s].sum(), int(s.sum()))  # noqa: E731
    print(f"{len(dead)} pairs of {a.years}: how often they die in six hours, against unbound ones of the same kind, depth and latitude")
    out = {n: ratio(size == n + 1 if n < 3 else size > 3) for n in range(4) if (size > n).any()}
    for n, r in out.items():
        print(f"  bound to {n}{'+' if n == 3 else ''} kinds: ×{r[0]:.3f} ±{r[1]:.3f} ({r[2]})")
    for s, n in sorted(zip(*np.unique(simplex[size > 1], return_counts=True)), key=lambda v: -v[1]):
        if n >= least:
            r = ratio(simplex == s)
            print(f"  ×{r[0]:.2f} ±{r[1]:.2f} ({r[2]}): " + " + ".join(KINDS[k] for k in range(K) if s >> k & 1))
    return out


def turns(a, years):
    """(C [2ⁿ, 2ⁿ], D [2ⁿ]): how often the simplex around a pair of the first kind of STORM went over into which in six hours, and in which the pair died."""
    with np.load(os.path.join(ROOT, a.nerve)) as f:
        law = dict(f)
    first, *rest = (KINDS.index(s) for s in STORM)
    C, D = np.zeros((2 ** len(rest),) * 2), np.zeros(2 ** len(rest))
    for y in years:
        P, mate, _ = followed(a, costs(a), y, a.every, (first, *rest))
        who, deep = inside(a, P, (mate > -2) & (P["kind"] == first)), np.where(P["depth"] > a.deep)[0]
        state = lambda n: (bound(law, P, n, deep, rest)[:, rest] > 0.5) @ (1 << np.arange(len(rest)))  # noqa: E731
        on, now = mate[who] >= 0, state(who)
        np.add.at(C, (now[on], state(mate[who[on]])), 1)
        np.add.at(D, now[~on], 1)
    return C, D


def loop(C, one: int, two: int):
    """(sum, its standard error) of ln (forward / backward) around the loop none → one → both → two → none, whatever the other partners do."""
    has = (np.arange(len(C))[:, None] >> np.array([one, two])) & 1
    at = [np.where((has == s).all(1))[0] for s in ((0, 0), (1, 0), (1, 1), (0, 1))]
    F = np.array([[C[np.ix_(x, y)].sum() for y in at] for x in at]) + 0.5
    edge = [(k, (k + 1) % 4) for k in range(4)]
    return sum(np.log(F[x, y] / F[y, x]) for x, y in edge), np.sqrt(sum(1 / F[x, y] + 1 / F[y, x] for x, y in edge))


def cycle(a):
    """Which partner joins and which leaves by who is there, and which comes first."""
    groups = [(list(map(int, y)), turns(a, list(map(int, y)))) for y in np.array_split(a.years, a.groups)]
    C, D = (sum(g[1][k] for g in groups) for k in (0, 1))
    rest, has = STORM[1:], (np.arange(len(C))[:, None] >> np.arange(len(STORM) - 1)) & 1
    print(f"{int(C.sum() + D.sum())} steps of six hours of a {STORM[0]} pair deeper than {a.deep:g} at {a.belt[0]:g}–{a.belt[1]:g}°, {a.years}")
    for s in sorted(range(len(C)), key=lambda s: (has[s].sum(), s)):
        n = C[s].sum()
        if n > 100:
            f = C[s] @ has / n
            print(f"  with {' + '.join(r for r, h in zip(rest, has[s]) if h) or 'nobody'}: dies {D[s] / (n + D[s]):.3f}; " + "; ".join(
                f"{r} {'leaves' if h else 'joins'} {1 - v if h else v:.3f}" for r, h, v in zip(rest, has[s], f)) + f" ({int(n)})")
    print("around the loop none → A → A and B → B → none, by the years; the first to join is the first to leave")
    out = {}
    for i in range(len(rest)):
        for j in range(i + 1, len(rest)):
            v, e = out[rest[i], rest[j]] = loop(C, i, j)
            one, two = (rest[i], rest[j]) if v > 0 else (rest[j], rest[i])
            by_years = ", ".join("{:+.2f} ±{:.2f}".format(*loop(g[1][0], i, j)) for g in groups)
            print(f"  {rest[i]:15s} {rest[j]:15s} {by_years}; all {v:+.3f} ±{e:.3f}: {one} before {two}, {np.exp(abs(v)):.2f} times as often as the other way round")
    return C, D, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pairs", "bind", "lives", "cycle"])
    ap.add_argument("--starts", default="data/era5_5p625_18utc_calm")
    ap.add_argument("--fine", default="data/era5_1p5_topo", help="the refined field")
    ap.add_argument("--board", default="runs/topo/board", help="pairs: where the refined field's reference is")
    ap.add_argument("--out", default="runs/topo/chains", help="the pairs at their places, and their wind")
    ap.add_argument("--part", default="0/1", help="pairs: which part of each year")
    ap.add_argument("--costs", default="runs/topo/chains/costs.npz")
    ap.add_argument("--nerve", default="runs/topo/chains/nerve.npz")
    ap.add_argument("--years", type=int, nargs="+", default=[2016])
    ap.add_argument("--every", type=int, default=3, help="every so many-th analysis")
    ap.add_argument("--first", type=int, default=1, help="bind: the first of them")
    ap.add_argument("--deep", type=float, default=0.8)
    ap.add_argument("--belt", type=float, nargs=2, default=(25.0, 65.0), metavar=("LOW", "HIGH"), help="latitudes, on both hemispheres")
    ap.add_argument("--groups", type=int, default=1, help="cycle: the years in so many groups, each told for itself too")
    a = ap.parse_args()
    {"pairs": find, "bind": bind, "lives": lives, "cycle": cycle}[a.mode](a)


if __name__ == "__main__":
    main()
