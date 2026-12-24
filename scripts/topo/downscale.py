"""The refined field drawn on the board, p(y | x, z) (design.md §65.49, ``ncore/stochastic/downscale.py``): learned by flow matching on six-hourly 1.5° analyses.

``place``  heights and land of the 1.5° grid (the analyses themselves come from ``refined_board.py fetch``, their boards from ``refined_board.py board``)
``fit``    what nature's fields are like: the strength of every degree and what of it lies above those that the core carries (``--top``); then the flow, with and
           without the board
``judge``  on a year that the flow has not seen, all with the same coarse state: that state alone, normal fields of nature's strength on it, the flow without the
           board, the flow on the true board. CRPS and the mean's error on the 1.5° grid, strength by scale, and how well the drawn field has the board that it was given

    python scripts/topo/downscale.py place
    python scripts/topo/downscale.py fit --train 2013 2014 2015 2016 --name y1
    python scripts/topo/downscale.py judge --name y1 --year 2017
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "topo")]
from ncore.stochastic.refined import ROWS, Board, path  # noqa: E402
from refined_board import STORED, reference, season  # noqa: E402

BANDS = ((13, 25), (26, 40), (41, 60), (61, 100))


def place(a):
    import ncore.data.wb2_download as w
    w.STORE = w.STORES["1.5"]
    meta = w._meta()
    np.savez(os.path.join(a.fine, "place.npz"), **{v: np.swapaxes(w._decode(w._get(f"{w.STORE}/{v}/0.0"), meta[f"{v}/.zarray"]), 0, 1).astype(np.float32) for v in w.STATIC_VARS})


class Analyses:
    """Six-hourly fields of the 1.5° grid as departures from their climate, with their boards."""

    def __init__(self, a, years):
        self.clim, self.sd = reference(SimpleNamespace(out=a.board, fine=a.fine, ref=[]))
        self.f = {y: [np.load(os.path.join(a.fine, str(y), f"{v}.npy"), mmap_mode="r") for v in STORED] for y in years}
        self.z = {y: np.load(os.path.join(a.board, f"{y}.npy"), mmap_mode="r") for y in years}
        self.at = np.array([(y, i) for y in years for i in range(len(self.z[y]))])[:: a.every]
        g, c = np.load(os.path.join(a.fine, "static.npz")), np.load(os.path.join(a.coarse, "static.npz"))
        self.grid = dict(lat=g["lat"].astype(float), lon=g["lon"].astype(float), clat=c["lat"].astype(float), clon=c["lon"].astype(float))

    def __call__(self, k):
        """Of the times ``k``: the departures [B, R, h, w] (1e-5/s, K), S [B, 3], the hours 0 … 3, the boards [B, 2 R, H, W] as ln(1 + depth)."""
        import torch
        at = self.at[k]
        x = np.stack([np.concatenate([f[i] for f in self.f[y]]) for y, i in at]).astype(np.float32)
        S, hour = season(at[:, 1] / 4).astype(np.float32), at[:, 1] % 4
        for b in range(len(at)):
            x[b] -= np.tensordot(S[b], self.clim[hour[b]], 1)
        z = np.log1p(np.stack([self.z[y][i][:, :2] for y, i in at]).astype(np.float32))
        return torch.from_numpy(x), torch.from_numpy(S), hour, torch.from_numpy(z.reshape(len(at), -1, *z.shape[-2:]))


def about(D, a):
    """What ``Refiner`` keeps of nature: the covariance of the rows at every degree, the size of what the core does not hold, and that of the whole fields."""
    import torch
    from ncore.stochastic.downscale import Sphere
    k = np.linspace(0, len(D.at) - 1, a.sample).astype(int)
    y, S, hour, _ = D(k)
    sd, ball = torch.from_numpy(D.sd)[:, :, None], Sphere(D.grid["lat"], y.shape[-1])
    free = (((y - ball.low(y, a.top)) / sd).square() * ball.area[:, None]).sum(-2).mean((0, 2))
    c = torch.cat([ball.coef(v / sd) for v in y.split(16)])
    power = torch.einsum("brmn,bsmn->nrs", c, c.conj()).real / len(c)
    whole = y + torch.from_numpy(np.stack([np.tensordot(s, D.clim[h], 1) for s, h in zip(S.numpy(), hour)]))
    mean = (whole.mean((0, 3)) * ball.area).sum(-1) * torch.tensor([0.0 if r.startswith("vo") else 1.0 for r in ROWS])
    size = ((whole - mean[:, None, None]).square().mean((0, 3)) * ball.area).sum(-1).sqrt()
    g = np.load(os.path.join(a.fine, "place.npz"))
    la = np.broadcast_to(np.sin(np.deg2rad(D.grid["lat"]))[:, None], y.shape[-2:])
    static = np.stack([la, 1 - 2 * la**2, g["geopotential_at_surface"] / 2e4, g["land_sea_mask"]]).astype(np.float32)
    print(f"{len(D.at)} times; the share of every row above degree {a.top}: " + ", ".join(f"{r} {float(v):.3f}" for r, v in zip(ROWS, free)), flush=True)
    return dict(rows=ROWS, **D.grid, top=a.top, power=power.numpy(), clim=D.clim, sd=D.sd, free=free.sqrt().numpy(), full=torch.stack([mean, size]).numpy(),
                static=static, net=dict(width=a.width, blocks=a.blocks, drop=a.drop), about=vars(a))


def fit(a):
    import torch
    from muon import steps
    from ncore.stochastic.downscale import Refiner
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    out, part = os.path.join(a.out, f"{a.name}.pt"), os.path.join(a.out, f"{a.name}.part")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    D, t0 = Analyses(a, a.train), time.time()
    old = torch.load(part, map_location="cpu", weights_only=False) if os.path.exists(part) else None
    ck = about(D, a) if old is None else old["ck"]
    R = Refiner(ck)
    net, area = R.flow, (R.sphere.area / R.sphere.area.mean())[:, None]
    net.net.half = True
    net.to(memory_format=torch.channels_last)
    opt, each = steps(net, a.steps, a.lr, a.decay, a.faster), len(D.at) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=a.epochs * each, pct_start=0.1)
    slow, k0 = {n: p.detach().clone() for n, p in net.state_dict().items()}, 0
    if old is not None:
        net.load_state_dict(old["net"])
        opt.load_state_dict(old["opt"])
        sched.load_state_dict(old["sched"])
        slow, k0 = old["slow"], old["k"]
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights, {a.epochs} × {each} steps" + (f", goes on after {k0}" if k0 else ""), flush=True)
    seen, order = np.zeros((2, 2)), np.concatenate([np.random.default_rng([a.seed, e]).permutation(len(D.at))[: each * a.batch] for e in range(a.epochs)])
    for k in range(k0, a.epochs * each):
        y, S, hour, z = D(order[k * a.batch:(k + 1) * a.batch])
        B, told = len(y), torch.rand(len(y)) >= a.blind
        with torch.no_grad():
            known = R.known(R.low(y), S, hour, z, told)
            u = ((torch.arange(B) + torch.rand(B)) / B)[torch.randperm(B)]
            w, v = path(R.start(B), R.inside(y), u)
        opt.zero_grad()
        e = ((R.way(w, u, known, torch.rand(B) < 0.5) - v).square() * area).mean((1, 2, 3))
        e.mean().backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            opt.step()
        sched.step()
        with torch.no_grad():
            keep, size = min(a.slow, (1 + k) / (10 + k)), (v.square() * area).mean((1, 2, 3))
            for n, p in net.state_dict().items():
                slow[n].lerp_(p, 1 - keep)
            for j, on in enumerate((~told, told)):
                seen[j] += [float(e[on].sum()), float(size[on].sum())]
        if (k + 1) % max(1, each // a.says) == 0:
            print(f"  epoch {(k + 1) / each:.2f}: of the way's square is left {seen[0, 0] / max(seen[0, 1], 1e-9):.4f} without the board, {seen[1, 0] / seen[1, 1]:.4f} with it "
                  f"({time.time() - t0:.0f} s)", flush=True)
            seen[:] = 0
        if (k + 1) % each == 0 or k + 1 == a.epochs * each:
            torch.save(dict(ck=ck, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), slow=slow, k=k + 1), part + ".tmp")
            os.replace(part + ".tmp", part)
    torch.save(dict(ck, state=slow), out)
    os.remove(part)


def crps(x, y):
    """[…]: the CRPS of the members x [M, …] on y, as if they were drawn from an ensemble without end."""
    import torch
    M = len(x)
    s = x.sort(0).values
    rank = (2 * torch.arange(M).float() - M + 1).view(-1, *[1] * y.dim())
    return (x - y).abs().mean(0) - (rank * s).sum(0) / (M * max(M - 1, 1))


def judge(a):
    import torch
    from ncore.stochastic.downscale import Refiner
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    R, D = Refiner(os.path.join(a.out, f"{a.name}.pt")).eval(), Analyses(a, [a.year])
    R.flow.net.half = True
    B = Board(D.grid["lat"], D.grid["lon"], D.grid["clat"], D.grid["clon"], D.sd, moments=False)
    area, K = R.sphere.area[:, None] / 240, 2 * len(ROWS)
    ways = {"coarse": None, "normal": (0, None), "flow": (a.steps, None), "flow on the board": (a.steps, 1.0)}
    if a.guide != 1.0:
        ways[f"flow on the board × {a.guide}"] = (a.steps, a.guide)
    S = {n: dict(crps=0.0, error=0.0, spread=0.0, power=0.0, board=0.0) for n in ways}
    true = dict(power=0.0, size=0.0, board=0.0)
    g, t0 = torch.Generator().manual_seed(a.seed), time.time()
    times = np.linspace(2, len(D.at) - 3, a.times).astype(int)

    def pairs(y):  # deepest high and low of every cell, ln(1 + depth)
        return torch.log1p(B(y)[:, :, :2].flatten(1, 2))

    def like(z, z0):  # sums over the cells outside of the poles, by kind: z, z0, z², z0², z z0, how many are deep, how many of the deep ones are met
        z, z0 = z[..., 2:-2, :], z0[..., 2:-2, :]
        d, d0 = z > np.log(1.8), z0 > np.log(1.8)
        return torch.stack([v.float().mean((0, 2, 3)) for v in (z, z0, z * z, z0 * z0, z * z0, d, d0, d & d0)])

    for k in times:
        y, s, hour, z = D([k])
        c = R.low(y)
        true["power"] += torch.stack([R.sphere.power(R.sphere.coef(y / R.sd))[0]]) / len(times)
        true["size"] += (y.square() * area).sum((-2, -1))[0] / len(times)
        start = torch.cat([R.start(1, g) for _ in range(a.draws)])
        many = lambda v: v.expand(a.draws, *v.shape[1:])  # noqa: E731
        for n, how in ways.items():
            if how is None:
                x = c
            elif how[0] == 0:
                x = c + start * R.sd * R.free
            else:
                x = R.draw(many(c), many(s), np.repeat(hour, a.draws), None if how[1] is None else many(z), how[0], start=start, guide=how[1] or 1.0)
            q = S[n]
            q["crps"] += (crps(x, y[0]) * area).sum((-2, -1)) / len(times)
            q["error"] += ((x.mean(0) - y[0]).square() * area).sum((-2, -1)) / len(times)
            q["spread"] += (x.var(0) * area).sum((-2, -1)) / len(times) if len(x) > 1 else 0.0
            q["power"] += R.sphere.power(R.sphere.coef(x / R.sd)).mean(0) / len(times)
            q["board"] += like(pairs(x[:2]), many(z)[:2]) / len(times)
    rows, res = [*ROWS], {}
    print(f"{a.name} on {len(times)} times of {a.year}, {a.draws} draws each ({time.time() - t0:.0f} s); rows " + " ".join(rows))
    line = lambda v, f=".3f": " ".join(format(float(x), f) for x in v)  # noqa: E731
    for n, q in S.items():
        base = S["normal"]
        res[n] = {k: np.asarray(v).tolist() for k, v in q.items() if not isinstance(v, float)}
        print(f"{n:24s} CRPS {line(q['crps'] / true['size'].sqrt())} of the fields' size, over the normal fields' {line(q['crps'] / base['crps'])} | error of the mean² {line(q['error'] / true['size'], '.4f')}"
              + (f" | spread² over it {line(q['spread'] / q['error'], '.2f')}" if n != "coarse" else ""))
        print(f"{'':24s} strength over nature's, " + "; ".join(f"n{lo}–{hi} " + line(q["power"][:, lo:hi + 1].sum(1) / true["power"][0][:, lo:hi + 1].sum(1), ".2f") for lo, hi in BANDS))
        m, m0, zz, z0, zx, d, d0, hit = q["board"]
        cor = (zx - m * m0) / ((zz - m * m) * (z0 - m0 * m0)).sqrt()
        print(f"{'':24s} its board beside the given one, high and low of every row: correlation {line(cor, '.2f')} | deep pairs over nature's {line(d / d0, '.2f')} | of the given deep ones "
              f"there {line(hit / d0, '.2f')} | of its own given {line(hit / d.clamp_min(1e-9), '.2f')}")
        res[n]["board"] = dict(correlation=cor.tolist(), deep=(d / d0).tolist(), there=(hit / d0).tolist(), given=(hit / d.clamp_min(1e-9)).tolist())
    assert K == len(cor)
    json.dump(dict(about=vars(a), rows=rows, true={k: np.asarray(v).tolist() for k, v in true.items() if not isinstance(v, float)}, ways=res),
              open(os.path.join(a.out, f"{a.name}.{a.year}.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["place", "fit", "judge"])
    ap.add_argument("--name", default="y1")
    ap.add_argument("--fine", default="data/era5_1p5_topo", help="what refined_board.py fetch writes")
    ap.add_argument("--board", default="runs/topo/board", help="what refined_board.py board writes")
    ap.add_argument("--coarse", default="data/era5_5p625_6h")
    ap.add_argument("--out", default="runs/topo/downscale")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--year", type=int, default=2017, help="judge")
    ap.add_argument("--every", type=int, default=1, help="only every this many of the times")
    ap.add_argument("--top", type=int, default=25, help="fit: the highest degree that the core carries")
    ap.add_argument("--sample", type=int, default=96, help="fit: times from which the strengths are taken")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=0.01)
    ap.add_argument("--steps", default=None, help="fit: how the network steps, adamw or muon (muon.py); judge: steps along the flow")
    ap.add_argument("--faster", type=float, default=0.3)
    ap.add_argument("--blind", type=float, default=0.25, help="fit: how often the flow is not told the board")
    ap.add_argument("--slow", type=float, default=0.999, help="fit: the memory of the mean of the weights that is kept")
    ap.add_argument("--says", type=int, default=4, help="fit: reports in an epoch")
    ap.add_argument("--times", type=int, default=48, help="judge")
    ap.add_argument("--draws", type=int, default=8, help="judge")
    ap.add_argument("--guide", type=float, default=1.0, help="judge: also with the board's pull times this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.what == "judge":
        args.steps = int(args.steps or 6)
    elif args.what == "fit":
        args.steps = args.steps or "muon"
    {"place": place, "fit": fit, "judge": judge}[args.what](args)
