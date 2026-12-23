"""The annihilation of the day's end from the collected days (ncore/stochastic/annihilation.py, design.md §65.32).

e_h = D_h [f_h, x] + r_h: least squares per degree over the years ``--train`` with a ridge chosen by leaving one of them out in
turn; the days of the other years are the test. Writes the world ``--name`` (the tables of ``--world`` and D) and with
``--keep`` what is left, <collection>/left_<name>.npy [days, 4, P, M], which is what is to be created at random.

    python scripts/topo/day_frame.py truth --out runs/topo/frame/it0        # once: the analyses of the four hours
    python scripts/topo/day_annihilation.py --collection runs/topo/frame/it0 --world runs/topo/f2.arg --name f4 --keep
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
RIDGES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)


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
    rows, at = z["rows"], slices(z["deg"])
    N, blocks = len(at) - 1, Blocks(z["inv"], z["fwd"], z["deg"])
    x = df.load(a.collection, ("start",), take=lambda v: v[:, 0])["start"]
    T, P, M = x.shape
    Q = 2 * Blocks.n * P
    Cx = df.yearly(x, S, train)
    sx = np.sqrt((x[train].astype(np.float64) ** 2).mean((0, 2)))[None, :, None].astype(np.float32)
    x /= sx
    b, js = tables_of(a.world)
    own = offset_of(b, z["fwd"]) - offset_of(tables_of(z["world"])[0], z["fwd"])  # what the world adds to what the collection's hands out
    D, Cf = np.zeros((4, N + 1, P, Q), np.float32), np.zeros((4, 3, P, M))
    keep = np.lib.format.open_memmap(os.path.join(ROOT, a.collection, f"left_{a.name}.npy"), "w+", np.float32, (T, 4, P, M)) if a.keep else None
    unit = np.tile(sx[0, :, 0], 2 * Blocks.n)
    parts = [np.where(year == y)[0] for y in a.train] + [np.where(~train)[0]]
    for h in range(4):
        e = df.load(a.collection, ("err",), handed=True, take=lambda v: v[:, h])["err"]
        f = df.load(a.collection, ("truth",), take=lambda v: v[:, h])["truth"]
        f -= e
        df.yearly(e, S, train)
        Cf[h] = df.yearly(f, S, train) + own
        f /= sx
        e /= sx
        both = lambda i: torch.cat([blocks(torch.from_numpy(f[i])), blocks(torch.from_numpy(x[i]))], 1)  # noqa: E731
        G, H, E, O = (np.zeros((len(parts), N + 1, *s)) for s in ((Q, Q), (P, Q), (P,), (P,)))
        for k, days in enumerate(parts):
            for i in np.array_split(days, -(-len(days) // 64)):
                c, y = both(i), torch.from_numpy(e[i])
                for n in range(1, N + 1):
                    u, v = c[..., at[n]].transpose(0, 1).flatten(1), y[..., at[n]].transpose(0, 1).flatten(1)
                    G[k, n] += (u @ u.T).numpy()
                    H[k, n] += (v @ u.T).numpy()
                    E[k, n] += v.square().sum(1).numpy()
                    O[k, n] += (v + torch.from_numpy(f[i])[..., at[n]].transpose(0, 1).flatten(1)).square().sum(1).numpy()
        t, m = len(a.train), range(1, N + 1)
        score = {}
        for lam in RIDGES:
            r = sum(np.stack([left(solve(G[o].sum(0)[n], H[o].sum(0)[n], lam), G[k, n], H[k, n], E[k, n]) for n in m])
                    for k in range(t) for o in [[j for j in range(t) if j != k]])
            score[lam] = float(np.mean([(r[lo - 1:hi].sum(0) / E[:t].sum(0)[lo:hi + 1].sum(0)).mean() for lo, hi in BANDS.values()]))
        lam = min(score, key=score.get)
        d = np.stack([np.zeros((P, Q))] + [solve(G[:t].sum(0)[n], H[:t].sum(0)[n], lam) for n in m])
        D[h] = d * sx[0] / unit[None, None]
        print(f"after {df.HOURS[h]} h: ridge {lam:g} ({', '.join(f'{v:.3f}' for v in score.values())}); {len(parts[-1])} unseen days: share of the error's square left | "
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
                c, y = both(i), torch.from_numpy(e[i])
                for n in range(N + 1):
                    y[..., at[n]] -= dd[n] @ c[..., at[n]]
                keep[i, h] = y.numpy() * sx
    if keep is not None:
        keep.flush()
    inv = z["inv"].astype(np.float64)
    cycle = lambda C: torch.as_tensor(b["xbar"]).double() + torch.tensor(C @ inv)  # noqa: E731
    b["annihilation"] = {"D": torch.tensor(D), "forecast": torch.stack([cycle(c) for c in Cf]).float(), "start": cycle(Cx).float(),
                         "train": a.train, "collection": a.collection}
    path = f"runs/topo/frame/pi_{a.name}.pt"
    torch.save(b, os.path.join(ROOT, path))
    js["pi_field"]["tables"] = path
    open(os.path.join(ROOT, f"runs/topo/{a.name}.arg"), "w").write(f"{a.name}={json.dumps(js)}")
    print(f"tables → {path}\nworld → runs/topo/{a.name}.arg ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
