"""The random force and the random offset of a day, read through the core's response (design.md §65.30)

The errors of one-day forecasts of a deterministic world (``day_frame.py collect``), without the part that repeats every
year, are what a day creates and no one knows at its start. Two things make them: a force g that acts all day long and an
offset b between nature's state and the core's own, there after six hours and staying. The core damps, moves and grows
what is put into it, so the covariance S(n) of (g, b) over the 2 × 27 rows is estimated behind the response R, by stochastic
EM on the linear model

    e_h = R_h g + b + η,        (g, b) ~ N(0, S(n)),  η ~ N(0, N(n))        (η: what neither can say)

(draws from the posterior of every day → new S and N, repeated). The draws of the last round for all days are kept: they
are the forces and offsets of the days, for their memory (the correlation from one day to the next, per degree) and as
what the flow-matching operator learns to draw. ``--world`` makes a world whose day draws them from that Gaussian with its
memory (``DayOperator`` without a network), in place of the Π field's own random force and the Itô exchange: S holds all
the variance a day creates.

    python scripts/topo/day_noise.py --collection runs/topo/frame/it0 --world runs/topo/f2.arg --name n2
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

ROOT = df.ROOT
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


class Winds:
    """The flows of days for a response in the moving frame, from the files beside it (``moving_response.py flows``)."""

    def __init__(self, response, dates):
        folder = os.path.join(ROOT, os.path.dirname(response))
        self.x = [np.load(os.path.join(folder, f"flow_{k}.npy"), mmap_mode="r") for k in ("corners", "weights")]
        have = [str(d) for p in df.parts(folder) for d in np.load(os.path.join(p, "basis.npz"), allow_pickle=True)["dates"]]
        at = {d: i for i, d in enumerate(have)}
        self.at = np.array([at[str(d)] for d in dates])

    def __call__(self, i):
        import torch
        order = np.argsort(self.at[i])  # a memory map reads in order
        back = np.argsort(order)
        return tuple(torch.from_numpy(np.asarray(x[self.at[i][order]])[back].astype(t)) for x, t in zip(self.x, (np.int64, np.float32)))


def residual(a, z, dates, train):
    """The errors [T, 4P, M] without their yearly part (fitted on the training years), and that part."""
    from ncore.stochastic.panel import season
    T, _, P, M = z["err"].shape
    y = z["err"].reshape(T, 4 * P, M)
    C = df.yearly(y, season([d.timetuple().tm_yday - 1 for d in dates]).astype(np.float64), train)
    return y, C


def tables_of(world):
    """The tables of the Π field of a world's .arg file, and the world."""
    import torch
    js = json.loads(open(os.path.join(ROOT, world)).read().partition("=")[2])
    return torch.load(os.path.join(ROOT, js["pi_field"]["tables"]), map_location="cpu", weights_only=False), js


def offset_of(tables, fwd):
    """The standing offset [3, P, M] a world adds to what it hands out (0 without one), on the modes."""
    import torch
    b = tables.get("offset")
    return 0.0 if b is None else (torch.as_tensor(b).double() @ torch.as_tensor(fwd).double()).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--response", default="runs/topo/frame/it0/response_moving.npz")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--world", help="the world that takes the new force")
    ap.add_argument("--name", default="n1", help="runs/topo/<name>.arg, runs/topo/frame/pi_<name>.pt, runs/topo/day_operator/<name>.pt")
    ap.add_argument("--no-offset", action="store_true", help="the force alone, as a control")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--sample", type=int, default=192, help="days per round")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--start-noise", type=float, default=0.2, help="N of the first round, in units of the error's variance")
    ap.add_argument("--keep", action="store_true", help="keep the draws of all days (<collection>/force_<name>.npy)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    from ncore.stochastic.response import DayResponse, cholesky
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    z = df.load(a.collection, ("err",), handed=True)
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    train = np.array([d.year in a.train for d in dates])
    if not train.any():
        raise SystemExit("no day of the training years in this collection")
    y, C = residual(a, z, dates, train)
    R = DayResponse(os.path.join(ROOT, a.response), z["inv"])
    wind = Winds(a.response, dates) if R.moving else (lambda i: None)
    deg, P, N, rows = R.deg, R.P, R.N, z["rows"]
    halves = {"force": slice(0, P)} if a.no_offset else {"force": slice(0, P), "offset": slice(P, 2 * P)}
    size2 = np.stack([(y[train][:, :, deg == n].astype(np.float64) ** 2).mean((0, 2)) for n in range(N + 1)], 1)  # [4P, N + 1]
    unit = np.concatenate([R.amp, np.sqrt(size2[:P])])[: P * len(halves)]  # [p, N + 1]: a push's size, the error after 6 h
    size2[:, 0] = np.inf
    S = np.stack([np.diag(unit[:, n] ** 2) * (1.0 if a.no_offset else np.repeat([1.0, 0.25], P)) for n in range(N + 1)])
    noise = torch.tensor(a.start_noise * size2)
    gen = torch.Generator().manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr = np.where(train)[0]
    t0 = time.time()
    count = np.array([(deg == n).sum() for n in range(N + 1)])
    at = [slice(np.where(deg == n)[0][0], np.where(deg == n)[0][-1] + 1) for n in range(N + 1)]

    for k in range(a.rounds):
        L = cholesky(S)
        G, E, cnt = 0.0, 0.0, 0
        for i in np.array_split(rng.choice(tr, min(a.sample, len(tr)), replace=False), max(1, min(a.sample, len(tr)) // 48)):
            e, w = torch.tensor(y[i]), wind(i)
            u = R.invert(e, L, noise, a.steps, a.tol, draw=gen, flow=w)
            r = (e - R.errors(u, w)).double()
            u = u.double()
            G = G + np.stack([torch.einsum("bpm,bqm->pq", u[..., s], u[..., s]).numpy() for s in at])
            E = E + np.stack([r[..., s].square().sum((0, 2)).numpy() for s in at], 1)
            cnt += len(i)
        new = G / (count * cnt)[:, None, None]
        tr_ = lambda c, n, h: (np.diag(c[n])[h] / unit[h, n] ** 2).sum()  # noqa: E731
        move = {g: max(abs(np.log(tr_(new, n, h) / tr_(S, n, h))) for n in range(1, N + 1)) for g, h in halves.items()}
        S, noise = new, torch.tensor(np.maximum(E / (count * cnt), 1e-4 * size2))
        noise[:, 0] = np.inf
        print(f"round {k + 1}: {R.info['steps']} steps, largest change of a degree's variance (ln) " + ", ".join(f"{g} {v:.3f}" for g, v in move.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    # what they are, and what they leave unsaid
    nz = noise.numpy() / np.where(np.isfinite(size2), size2, 1)
    amp = np.sqrt(np.stack([np.diag(S[n]) for n in range(N + 1)], 1))  # [p, N + 1]
    size = np.sqrt(np.where(np.isfinite(size2), size2, 0))
    print("size of the force per day over the error after 24 h | of the offset over the error after 6 h | share of the errors that neither explains, after 6 / 24 h")
    for f, (r0, r1) in rows.items():
        for part, q in ([("", np.arange(r0, r1))] if r1 - r0 == 1 else zip((" top", " mid", " low"), np.array_split(np.arange(r0, r1), 3))):
            c = []
            for b, (lo, hi) in BANDS.items():
                n = np.arange(lo, hi + 1)
                w = 2 * n + 1
                ratio = lambda x, e: np.sqrt(((x[:, n] ** 2 * w).sum(1) / (e[:, n] ** 2 * w).sum(1)).mean())  # noqa: E731
                c.append(f"{b} {ratio(amp[q], size[3 * P + q]):.2f} | " + ("" if a.no_offset else f"{ratio(amp[P + q], size[q]):.2f} | ")
                         + f"{(nz[q][:, n] * w).sum(1).mean() / w.sum():.2f} {(nz[3 * P + q][:, n] * w).sum(1).mean() / w.sum():.2f}")
            print(f"  {f + part:9s} " + "   ".join(c))
    # the draws of all days and their memory
    L = cholesky(S)
    take = np.arange(len(y)) if a.keep else tr
    g = np.zeros((len(y), S.shape[1], len(deg)), np.float32)
    for i in np.array_split(take, max(1, len(take) // 48)):
        g[i] = R.invert(torch.tensor(y[i]), L, noise, a.steps, a.tol, draw=gen, flow=wind(i)).numpy()
    order = {d: i for i, d in enumerate(dates)}
    pair = np.array([(order[d - dt.timedelta(days=1)], i) for i, d in enumerate(dates) if d - dt.timedelta(days=1) in order and train[i]]).reshape(-1, 2)
    lag = np.zeros((len(halves), N + 1))
    if len(pair) > 20:
        for j, h in enumerate(halves.values()):
            for n in range(1, N + 1):
                x, w = (g[pair[:, c]][:, h, at[n]].astype(np.float64) / unit[h, n][None, :, None] for c in (0, 1))
                lag[j, n] = (x * w).sum() / np.sqrt((x**2).sum() * (w**2).sum())
        for j, h in enumerate(halves):
            print(f"correlation of the {h} from one day to the next, degree 1 …: " + " ".join(f"{v:.2f}" for v in lag[j, 1:]))
    lag = lag.clip(0, 0.95)
    out = os.path.join(ROOT, a.collection)
    np.savez(os.path.join(out, f"force_{a.name}.npz"), S=S, noise=noise.numpy(), lag1=lag, inv=z["inv"], deg=deg, P=P, train=a.train, response=a.response)
    if a.keep:
        np.save(os.path.join(out, f"force_{a.name}.npy"), g)
    if a.world:
        op = f"runs/topo/day_operator/{a.name}.pt"
        os.makedirs(os.path.join(ROOT, "runs/topo/day_operator"), exist_ok=True)
        torch.save({"S": S, "lag1": lag, "inv": z["inv"], "deg": deg}, os.path.join(ROOT, op))
        t, js = tables_of(a.world)
        # what still repeats every year in this world's own errors: the collection's part less what it gives back itself
        back = offset_of(t, z["fwd"]) - offset_of(tables_of(z["world"])[0], z["fwd"])
        standing = C - np.tile(np.broadcast_to(back, (3, P, C.shape[-1])), (1, 4, 1))
        t["response"] = {"file": a.response, "S": torch.tensor(S), "noise": noise, "steps": a.steps, "standing": torch.tensor(standing, dtype=torch.float32)}
        path = f"runs/topo/frame/pi_{a.name}.pt"
        torch.save(t, os.path.join(ROOT, path))
        js["pi_field"].update(tables=path, noise=0.0)
        js["pi_field"].pop("creation_map", None)
        js.pop("energy_exchange", None)
        js["operator"] = {"file": op}
        open(os.path.join(ROOT, f"runs/topo/{a.name}.arg"), "w").write(f"{a.name}={json.dumps(js)}")
        print(f"world → runs/topo/{a.name}.arg")


if __name__ == "__main__":
    main()
