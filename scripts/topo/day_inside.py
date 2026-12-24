"""What half a day of the flow makes of what is created at noon, and the map that gives its rows back the covariance they were drawn with
(``day_operator.DayOperator``, ``inside``; design.md §65.48).

The law of the creation says how the rows (temperature and wind of every layer, surface pressure, vapour) of what a day lacks lie together at the
day's end. A draw that enters at noon comes out of the flow with other proportions between them: kept row by row at the size of the law, its
temperatures and pressures still add up to half as much again of the height of 500 hPa. Of all linear maps between the rows of one degree
that give the covariance of the law, the one that moves them least is the optimal transport between the two Gaussians,

    T = D^(-1/2) (D^(1/2) W D^(1/2))^(1/2) D^(-1/2),      W: as the law draws them, D: as the flow leaves them.

    python scripts/topo/day_inside.py collect --world runs/topo/w5.arg --part 0/4 --out runs/topo/inside/b5     # … 3/4, day 1 of --dates dates
    python scripts/topo/day_inside.py map --out runs/topo/inside/b5 --name b5i                                 # → runs/topo/day_operator/b5i.pt
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import residual_memory as rm  # noqa: E402

ROOT = rm.ROOT


def collect(a):
    import torch
    from ncore.model.riemann_gcm import day_of_year
    kw = json.loads(open(a.world).read().partition("=")[2])
    for k in ("board", "refined"):  # the board changes nothing here
        kw["operator"].pop(k, None)
    kw["operator"]["inside"].pop("like", None)
    os.makedirs(os.path.join(ROOT, a.out), exist_ok=True)
    k, n = (int(v) for v in a.part.split("/"))
    world, t0 = os.path.join(ROOT, a.out, f"p{k}.arg"), time.time()
    with open(world, "w") as fh:
        fh.write(f"w={json.dumps(kw)}\n")
    fc, pi, _ = rm.world(argparse.Namespace(data=a.data, world=world))
    m = fc.models["w"]
    pi.noise, pi.ledger_every, m.exchange, pi.members = 0.0, 0, None, a.members
    pi.generator = torch.Generator().manual_seed(100 * a.seed + k)
    op, deg, had = m.operator, torch.as_tensor(m.operator.deg), []
    modes, whole = lambda v: v.double() @ op.fwd, op.grown_inside

    def seen(w, d):
        had.append((modes(w), modes(d)))
        return whole(w, d)

    op.grown_inside = seen
    days = [dt.date(a.year, 1, 1) + dt.timedelta(days=int(d)) for d in np.linspace(5, 360, a.dates)][k::n]
    R, N = op.rows, int(deg.max()) + 1
    W, D, H = np.zeros((N, R, R)), np.zeros((N, R, R)), []
    z500 = [int(v) for v in fc.levels].index(500)
    for i in range(0, len(days), a.batch):
        x, t = fc.initial_state([str(d) for d in days[i: i + a.batch]])
        with torch.no_grad():
            fc.pi_warm_start(x, t, members=a.members)
            x, t = {v: q.repeat_interleave(a.members, 0) for v, q in x.items()}, t.repeat_interleave(a.members, 0)
            m._last = None
            m(x, {"time": t, "cosz_offsets_h": fc.cosz})
            w, d = had.pop()
            for j in range(1, N):
                s = deg == j
                W[j] += torch.einsum("brm,bqm->rq", w[..., s], w[..., s]).numpy()
                D[j] += torch.einsum("brm,bqm->rq", d[..., s], d[..., s]).numpy()
            end, height = m.passed[-1], lambda s: m.diagnose(s)["z"][:, z500]
            z = height(m.shifted(end, (w[:, :op.P] @ op.inv).to(pi.inv.dtype), day_of_year(t))) - height(end)  # what the draw is worth of it
            H.append((w[:, :op.P].float().numpy(), modes(z).float().numpy()))
        print(f"{len(days[: i + a.batch])} of {len(days)} days ({time.time() - t0:.0f} s)", flush=True)
    np.savez(os.path.join(ROOT, a.out, f"p{k}.npz"), W=W, D=D, count=np.array([a.members * len(days) * (2 * j + 1) for j in range(N)]), deg=op.deg, days=np.array([str(d) for d in days]),
             drawn=np.concatenate([v[0] for v in H]), height=np.concatenate([v[1] for v in H]))


def root(C, power=0.5, least=1e-4):
    """[…, R, R]: C^power for symmetric matrices, no direction weaker than ``least`` of the mean."""
    e, U = np.linalg.eigh(C)
    e = np.maximum(e, least * e.mean(-1, keepdims=True))
    return (U * e[..., None, :] ** power) @ np.swapaxes(U, -1, -2)


def least_moving(D, W):
    """[…, R, R]: the map T with T D Tᵀ = W that moves the rows least (the optimal transport between the Gaussians N(0, D) and N(0, W))."""
    s = np.sqrt(np.diagonal(W, axis1=-2, axis2=-1))
    unit = s[..., :, None] * s[..., None, :]
    r, q = root(D / unit), root(D / unit, -0.5)
    return (q @ root(r @ (W / unit) @ r, 0.5, 1e-9) @ q) * (s[..., :, None] / s[..., None, :])


def near(C, count, wide=2):
    """Every degree with its neighbours, as many as there are of each."""
    out = np.zeros_like(C)
    for n in range(1, len(C)):
        at = np.clip(np.arange(n - wide, n + wide + 1), 1, len(C) - 1)
        out[n] = C[at].sum(0) / count[at].sum()
    return out


def make(a):
    import torch
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(ROOT, a.out, "p*.npz")))]
    W, D, count = (sum(p[k].astype(float) for p in parts) for k in ("W", "D", "count"))
    deg = parts[0]["deg"]
    W, D = near(W, count), near(D, count)
    size = np.sqrt(np.diagonal(W, axis1=1, axis2=2) / np.maximum(np.diagonal(D, axis1=1, axis2=2), 1e-300))  # what the operator does without the map
    now = D * size[:, :, None] * size[:, None, :]
    T = np.zeros_like(W)
    T[1:] = least_moving(D[1:], W[1:])
    # the height of 500 hPa is one linear sum of the rows in every degree: read off the draws
    x, y = np.concatenate([p["drawn"] for p in parts]), np.concatenate([p["height"] for p in parts])
    P, on = x.shape[1], deg > 0
    x, y = np.swapaxes(x[..., on], 1, 2).reshape(-1, P).astype(float), y[..., on].ravel().astype(float)
    unit = x.std(0)
    x = x / unit
    b = np.linalg.solve(x.T @ x + 1e-6 * len(x) * np.eye(P), x.T @ y)
    print(f"the height of 500 hPa as a sum of the rows: {1 - np.square(y - x @ b).mean() / y.var():.4f} of its variance")
    b = np.r_[b / unit, np.zeros(W.shape[1] - P)]
    z500 = lambda C: np.einsum("r,nrq,q->n", b, C, b)  # noqa: E731
    print(f"{int(count[1] / 3)} draws of {len(np.unique(np.concatenate([p['days'] for p in parts])))} days")
    print("variance at the day's end over that of the law, by degree (rows of the state; the mean over them):")
    bands = ((1, 5), (6, 12), (13, 20), (21, 30))
    over = lambda A, B: " ".join(f"{np.mean([np.trace(A[n][:P, :P] / np.sqrt(np.outer(np.diag(B[n])[:P], np.diag(B[n])[:P]))) / P for n in range(lo, hi + 1)]):.2f}" for lo, hi in bands)  # noqa: E731
    print(f"  as the flow leaves them {over(D, W)}; each row brought back to its size {over(now, W)}")
    ratio = lambda A: " ".join(f"{z500(A)[lo: hi + 1].sum() / z500(W)[lo: hi + 1].sum():.2f}" for lo, hi in bands)  # noqa: E731
    print(f"  of the height of 500 hPa: as the flow leaves it {ratio(D)}; row by row {ratio(now)}; with the map {ratio(np.einsum('nrq,nqs,nts->nrt', T, D, T))}")
    corr = lambda C: C / np.sqrt(np.einsum("nr,nq->nrq", np.diagonal(C, axis1=1, axis2=2), np.diagonal(C, axis1=1, axis2=2)) + 1e-300)  # noqa: E731
    cw, cd = corr(W), corr(D)
    print("  how alike the correlations between the rows are (1: the same): " + " ".join(f"{np.mean([np.corrcoef(cw[n][:P, :P].ravel(), cd[n][:P, :P].ravel())[0, 1] for n in range(lo, hi + 1)]):.2f}" for lo, hi in bands))
    check = np.einsum("nrq,nqs,nts->nrt", T, D, T)
    print("  the map gives the law's covariance to " + f"{np.abs(corr(check)[1:] - cw[1:]).max():.3f} in every correlation")
    move = lambda M: np.array([np.trace((M[n] - np.eye(len(D[n]))) @ D[n] @ (M[n] - np.eye(len(D[n]))).T / np.outer(np.sqrt(np.diag(W[n])), np.sqrt(np.diag(W[n])))) / len(D[n]) for n in range(1, len(D))])  # noqa: E731
    print(f"  moved, in units of the rows' variance: by the map {move(T).mean():.3f}, row by row {move(np.stack([np.diag(s) for s in size])).mean():.3f}")
    torch.save({"like": torch.tensor(T).float(), "deg": deg, "of": a.out, "days": np.concatenate([p["days"] for p in parts])}, os.path.join(ROOT, a.dir, f"{a.name}.pt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["collect", "map"])
    ap.add_argument("--world", default="runs/topo/w5.arg")
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--dates", type=int, default=16)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/topo/inside/b5")
    ap.add_argument("--name", default="b5i")
    ap.add_argument("--dir", default="runs/topo/day_operator")
    a = ap.parse_args()
    collect(a) if a.mode == "collect" else make(a)


if __name__ == "__main__":
    main()
