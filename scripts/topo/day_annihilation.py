"""The annihilation of the day's end from the collected days (ncore/stochastic/annihilation.py, design.md §65.32).

e_h = D_h [f_h, x] + r_h, with ``--last`` D_h [f_h, x, e₋₁], e₋₁ what the day before needed at its end: least squares per
degree over the years ``--train`` with a ridge chosen for every degree by leaving one of them out in turn; the days of the
other years are the test. Writes the world ``--name`` (the tables of ``--world`` and D) and with ``--keep`` what is left at the
day's end and of the mean of the day, <collection>/left_<name>.npy [days, 2, P, M], which is what is to be created at random
(zero on days without a day before).

``--vapour`` takes the specific humidity in as rows of its own (``day_frame.py vapour``): 40 instead of 27, all read for all.

    python scripts/topo/day_frame.py truth --out runs/topo/frame/it0        # once: the analyses of the four hours
    python scripts/topo/day_annihilation.py --collection runs/topo/frame/it0 --world runs/topo/f2.arg --last --name f5 --keep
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
import day_frame as df  # noqa: E402
from day_noise import offset_of, tables_of  # noqa: E402

ROOT = df.ROOT
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
RIDGES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1)


def solve(G, H, lam):
    g = G + lam * np.diag(np.diag(G)) + 1e-9 * np.trace(G) / len(G) * np.eye(len(G))
    return np.linalg.solve(g, H.T).T


def left(D, G, H, E):
    """Σ (e − D c)² by row, from the sums G = Σ c cᵀ, H = Σ e cᵀ, E = Σ e²."""
    return E - 2 * (D * H).sum(1) + ((D @ G) * D).sum(1)


def groups(rows):
    for f, (r0, r1) in rows.items():
        yield from [(f, [r0])] if r1 - r0 == 1 else zip((f + " top", f + " mid", f + " low"), np.array_split(np.arange(r0, r1), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--world", required=True)
    ap.add_argument("--name", default="f4")
    ap.add_argument("--last", action="store_true", help="read what the day before needed too")
    ap.add_argument("--vapour", action="store_true", help="rows of the specific humidity too")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    import torch
    from ncore.stochastic.annihilation import Blocks, slices
    from ncore.stochastic.panel import season
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0 = time.time()
    z = df.load(a.collection, ())
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    year = np.array([d.year for d in dates])
    train = np.isin(year, a.train)
    S = season([d.timetuple().tm_yday - 1 for d in dates]).astype(np.float64)
    at = slices(z["deg"])
    N, blocks = len(at) - 1, Blocks(z["inv"], z["fwd"], z["deg"])
    x, rows = df.rows_of(a.collection, "start", vapour=a.vapour)
    T, P, M = x.shape
    n_read = 3 if a.last else 2
    Q = n_read * Blocks.n * P
    Cx = df.yearly(x, S, train)
    sx = np.sqrt((x[train].astype(np.float64) ** 2).mean((0, 2)))[None, :, None].astype(np.float32)
    x /= sx
    b, js = tables_of(a.world)
    own = offset_of(b, z["fwd"]) - offset_of(tables_of(z["world"])[0], z["fwd"])  # what the world adds to what the collection's hands out
    own = np.concatenate([own, np.zeros((3, P - own.shape[1], M))], 1)
    D, Cf, Ce = np.zeros((4, N + 1, P, Q), np.float32), np.zeros((4, 3, P, M)), np.zeros((4, 3, P, M))
    keep = np.lib.format.open_memmap(os.path.join(ROOT, a.collection, f"left_{a.name}.npy"), "w+", np.float32, (T, 2, P, M)) if a.keep else None
    unit = np.tile(sx[0, :, 0], n_read * Blocks.n)
    before, ok = None, np.ones(T, bool)
    if a.last:
        at_date = {d: i for i, d in enumerate(dates)}
        prev = np.array([at_date.get(d - dt.timedelta(days=1), -1) for d in dates])
        ok = prev >= 0
        last = df.rows_of(a.collection, "err", 3, a.vapour)[0]
        df.yearly(last, S, train)
        last /= sx
        before = lambda i: torch.from_numpy(last[prev[i]] * ok[i][:, None, None])  # noqa: E731
    parts = [np.where((year == y) & ok)[0] for y in a.train] + [np.where(~train & ok)[0]]
    for h in range(4):
        e = df.rows_of(a.collection, "err", h, a.vapour)[0]
        f = df.rows_of(a.collection, "truth", h, a.vapour)[0]
        f -= e
        Ce[h] = df.yearly(e, S, train) - own
        Cf[h] = df.yearly(f, S, train) + own
        f /= sx
        e /= sx
        read = lambda i: torch.cat([blocks(v) for v in (torch.from_numpy(f[i]), torch.from_numpy(x[i]), *([before(i)] if a.last else []))], 1)  # noqa: E731
        G, H, E, O = (np.zeros((len(parts), N + 1, *s)) for s in ((Q, Q), (P, Q), (P,), (P,)))
        for k, days in enumerate(parts):
            for i in np.array_split(days, -(-len(days) // 64)):
                c, y = read(i), torch.from_numpy(e[i])
                for n in range(1, N + 1):
                    u, v = c[..., at[n]].transpose(0, 1).flatten(1), y[..., at[n]].transpose(0, 1).flatten(1)
                    G[k, n] += (u @ u.T).numpy()
                    H[k, n] += (v @ u.T).numpy()
                    E[k, n] += v.square().sum(1).numpy()
                    O[k, n] += (v + torch.from_numpy(f[i])[..., at[n]].transpose(0, 1).flatten(1)).square().sum(1).numpy()
        t, m = len(a.train), range(1, N + 1)
        # the ridge of a degree: the best for it and its two neighbours, the rows by their share
        share = np.zeros((len(RIDGES), N + 1))
        for j, lam in enumerate(RIDGES):
            r = sum(np.stack([left(solve(G[o, n].sum(0), H[o, n].sum(0), lam), G[k, n], H[k, n], E[k, n]) for n in m])
                    for k in range(t) for o in [[j_ for j_ in range(t) if j_ != k]])
            share[j, 1:] = (r / E[:t].sum(0)[1:]).mean(1)
        near = np.stack([share[:, [n for n in (q - 1, q, q + 1) if 1 <= n <= N]].mean(1) for q in m], 1)
        lam = np.concatenate([[1.0], np.array(RIDGES)[near.argmin(0)]])
        d = np.stack([np.zeros((P, Q))] + [solve(G[:t, n].sum(0), H[:t, n].sum(0), lam[n]) for n in m])
        D[h] = d * sx[0] / unit[None, None]
        print(f"after {df.HOURS[h]} h: ridge by degree {' '.join(f'{v:g}' for v in lam[1:])}; {len(parts[-1])} unseen days: share of the error's square left | "
              f"variance of what is handed out + of what is left, over ERA5's   {'   '.join(BANDS)} ({time.time() - t0:.0f} s)")
        res = np.stack([np.zeros(P)] + [left(d[n], G[t, n], H[t, n], E[t, n]) for n in m])
        # var o = var(f + D c) + var r + 2 cov(f + D c, r): what the two add up to is told by the unseen days themselves
        cross = np.stack([np.zeros(P)] + [(H[t, n][:, :P] - d[n] @ G[t, n][:, :P]).diagonal() + (H[t, n] * d[n]).sum(1) - ((d[n] @ G[t, n]) * d[n]).sum(1) for n in m])
        for g, q in groups(rows):
            c = []
            for lo, hi in BANDS.values():
                s = lambda v: v[lo:hi + 1][:, q].sum(0)  # noqa: E731
                c.append(f"{(s(res) / s(E[t])).mean():.2f} | {((s(O[t]) - 2 * s(cross)) / s(O[t])).mean():.2f}")
            print(f"  {g:9s} " + "   ".join(c), flush=True)
        if keep is not None:
            dd = torch.tensor(d, dtype=torch.float32)
            for i in np.array_split(np.arange(T), -(-T // 64)):
                c, y = read(i), torch.from_numpy(e[i])
                for n in range(N + 1):
                    y[..., at[n]] -= dd[n] @ c[..., at[n]]
                y = y.numpy() * sx * ok[i][:, None, None]
                if h == 3:
                    keep[i, 0] = y
                keep[i, 1] += y / 4
    if keep is not None:
        keep.flush()
    inv = z["inv"].astype(np.float64)
    xbar = torch.as_tensor(b["xbar"]).double()
    xbar = torch.cat([xbar, torch.zeros(3, P - xbar.shape[1], xbar.shape[2], dtype=xbar.dtype)], 1)
    cycle = lambda C: xbar + torch.tensor(C @ inv)  # noqa: E731
    b["annihilation"] = {"D": torch.tensor(D), "forecast": torch.stack([cycle(c) for c in Cf]).float(), "start": cycle(Cx).float(),
                         "rest": torch.tensor(Ce @ inv).float(), "train": a.train, "collection": a.collection}
    if a.vapour:
        b["annihilation"]["vapour"] = torch.tensor(np.load(os.path.join(ROOT, a.collection, "vapour.npz"))["variance"])
    path = f"runs/topo/frame/pi_{a.name}.pt"
    torch.save(b, os.path.join(ROOT, path))
    js["pi_field"]["tables"] = path
    open(os.path.join(ROOT, f"runs/topo/{a.name}.arg"), "w").write(f"{a.name}={json.dumps(js)}")
    print(f"tables → {path}\nworld → runs/topo/{a.name}.arg ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
