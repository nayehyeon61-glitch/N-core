"""The refined field drawn on the board, p(y | x, z) (design.md §65.49, ``ncore/stochastic/downscale.py``): learned by flow matching on six-hourly 1.5° analyses.

``place``  heights and land of the 1.5° grid (the analyses themselves come from ``refined_board.py fetch``, their boards from ``refined_board.py board``)
``fit``    what nature's fields are like: the strength of every degree and what of it lies above those that the core carries (``--top``); then the flow, with and
           without the board
``judge``  on a year that the flow has not seen, all with the same coarse state: that state alone, normal fields of nature's strength on it, the flow without the
           board, the flow on the true board. CRPS and the mean's error on the 1.5° grid, strength by scale, how well the drawn field has the board that it was given,
           and what the draws tell of the transport by the small scales that a core without them lacks: R = P F(y) − F(P y), F the equations' transport
``life``   how the noise goes on for six hours: the share of the wind that takes it along, what is left of it, and so what has to be created anew; and the same for
           the small scales themselves, the yardstick without a flow (STEPS)
``link``   how the core's own maps are read on the 1.5° grid, from the true states of a year (``--maps``: x [T, 7, H, W], the rows as the board's networks are told
           them, doy and hour: 6 (hour + 1) h after 18 UTC of the day doy, counted from 0)
``forecast``  the weather of an ensemble on the 1.5° grid (``--world DIR:NAME`` of ``ito_exchange.py --save-fields … --save-maps``): what its coarse
           states alone, normal fields, the flow without and with the members' boards are worth, with new noise at every hour and with the start's own that lives on

    python scripts/topo/downscale.py place
    python scripts/topo/downscale.py fit --train 2013 2014 2015 2016 --name y1
    python scripts/topo/downscale.py judge --name y1 --year 2017
    python scripts/topo/downscale.py life --name y1 --train 2013 2014 2015 2016
    python scripts/topo/downscale.py link --year 2017 --maps MAPS.npz
    python scripts/topo/downscale.py forecast --name y1 --world runs/topo/w6_2017:w6

A fit is a sixth faster where glibc keeps its memory: MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=4000000000 MALLOC_TOP_PAD_=67108864.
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
from refined_board import STORED, reference, season, with_season  # noqa: E402

BANDS = ((13, 25), (26, 40), (41, 60), (61, 100))
COARSE = ((1, 5), (6, 12), (13, 20), (21, 25))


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
        self.z, self.p = ({y: np.load(os.path.join(a.board, f"{y}{k}.npy"), mmap_mode="r") for y in years} for k in ("", ".place"))
        self.at = np.array([(y, i) for y in years for i in range(len(self.z[y]))])[:: a.every]
        g, c = np.load(os.path.join(a.fine, "static.npz")), np.load(os.path.join(a.coarse, "static.npz"))
        self.grid = dict(lat=g["lat"].astype(float), lon=g["lon"].astype(float), clat=c["lat"].astype(float), clon=c["lon"].astype(float))

    def __call__(self, k):
        """Of the times ``k``: the departures [B, R, h, w] (1e-5/s, K), S [B, 3], the hours 0 … 3, the boards [B, 6 R, H, W] with the places of their pairs."""
        import torch
        at = self.at[k]
        x = np.stack([np.concatenate([f[i] for f in self.f[y]]) for y, i in at]).astype(np.float32)
        S, hour = season(at[:, 1] / 4).astype(np.float32), at[:, 1] % 4
        for b in range(len(at)):
            x[b] -= sum(k * c for k, c in zip(S[b], self.clim[hour[b]]))  # a product of matrices would leave numpy's threads spinning beside torch's for 40 ms
        z = np.log1p(np.stack([self.z[y][i][:, :2] for y, i in at]).astype(np.float32))
        flat = lambda v: v.reshape(len(at), -1, *z.shape[-2:])  # noqa: E731
        z = np.concatenate([flat(z), flat(np.stack([self.p[y][i] for y, i in at])).astype(np.float32) / 254], 1)
        return torch.from_numpy(x), torch.from_numpy(S), hour, torch.from_numpy(z)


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


class Tally:
    """What the draws of one way are worth, summed over the times: ``add`` for draws x [M, R, h, w] of the field y [R, h, w] whose board is z [6 R, H, W]. With the
    ``climate`` [R, h, w] also what a coarse core lacks (``downscale.missing``) as the draws' mean tells it."""

    def __init__(self, R, cells):
        self.R, self.cells, self.area, self.n, self.s = R, cells, R.sphere.area[:, None] / R.sphere.w, 0, {}

    def add(self, x, y, z, climate=None):
        import torch
        from ncore.stochastic.downscale import missing
        M, m, R = len(x), x.mean(0), self.R
        over = lambda v: (v * self.area).sum((-2, -1))  # noqa: E731
        fine, was = (m - y) - R.low(m - y), y - R.low(y)
        z1, deep = torch.log1p(self.cells(x[:2])[:, :, :2].flatten(1, 2))[..., 2:-2, :], np.log(1.8)
        z0 = z[None, : z1.shape[1], 2:-2].expand_as(z1)
        new = dict(crps=over(crps(x, y)), error=over((m - y).square()), spread=over(x.var(0)) if M > 1 else torch.zeros(len(y)), size=over(y.square()),
                   fine=over(fine.square()) - (over((x - R.low(x)).var(0)) / M if M > 1 else 0.0), small=over(was.square()),
                   power=R.sphere.power(R.sphere.coef(x / R.sd)).mean(0), true=R.sphere.power(R.sphere.coef(y / R.sd)),
                   board=torch.stack([v.float().mean((0, 2, 3)) for v in (z1, z0, z1 * z1, z0 * z0, z1 * z0, z1 > deep, z0 > deep, (z1 > deep) & (z0 > deep))]))
        if climate is not None:
            t, a = R.sphere.coef(missing(R.sphere, y[None] + climate, R.top))[0], R.sphere.coef(missing(R.sphere, x + climate, R.top))
            by = R.sphere.power
            alone = by(a - a.mean(0)).sum(0) / max(M - 1, 1)  # of one draw about the mean of many
            new.update(lacks=by(t), tells=by(a).mean(0), wrong=by(a.mean(0) - t) - alone / M)
        self.s, self.n = {k: v + self.s.get(k, 0.0) for k, v in new.items()}, self.n + 1

    def worth(self):
        """Every number by row, as lists: ``left`` of the small scales' variance after the mean of many draws, ``strong``: strength over nature's by ``BANDS``."""
        q = {k: v / self.n for k, v in self.s.items()}
        m, m0, zz, z0, zx, d, d0, hit = q["board"]
        band = lambda v, on=BANDS: [v[:, lo:hi + 1].sum(1) for lo, hi in on]  # noqa: E731
        lacks = {} if "lacks" not in q else {k: np.stack([f(a, b) for a, b in zip(band(q[v], COARSE), band(q["lacks"], COARSE))])
                                             for k, v, f in (("tells", "tells", lambda a, b: a / b), ("knows", "wrong", lambda a, b: 1 - a / b))}
        return {k: np.asarray(v).tolist() for k, v in dict(
            crps=q["crps"], size=q["size"].sqrt(), error=q["error"], spread=q["spread"], left=q["fine"] / q["small"], strong=np.stack([a / b for a, b in zip(band(q["power"]), band(q["true"]))]),
            correlation=(zx - m * m0) / ((zz - m * m) * (z0 - m0 * m0)).clamp_min(1e-12).sqrt(), deep=d / d0, there=hit / d0, given=hit / d.clamp_min(1e-9), **lacks).items()}


def told(ways, base):
    """Prints a table of ``Tally.worth`` by way; the CRPS also beside that of the way ``base``."""
    line = lambda v, f=".3f": " ".join(format(float(x), f) for x in v)  # noqa: E731
    for n, q in ways.items():
        print(f"{n:34s} CRPS over the fields' size {line(np.divide(q['crps'], q['size']))}, over those of {base} {line(np.divide(q['crps'], ways[base]['crps']))} | "
              f"error of the mean² {line(np.divide(q['error'], np.square(q['size'])))}, spread² over it {line(np.divide(q['spread'], q['error']), '.2f')} | left of the small scales {line(q['left'], '.2f')}")
        print(f"{'':34s} strength over nature's " + "; ".join(f"n{lo}–{hi} " + line(v, ".2f") for (lo, hi), v in zip(BANDS, q["strong"])))
        print(f"{'':34s} its board beside the true one, high and low of every row: correlation {line(q['correlation'], '.2f')} | deep pairs over nature's {line(q['deep'], '.2f')} | of nature's deep "
              f"ones there {line(q['there'], '.2f')} | of its own nature's {line(q['given'], '.2f')}", flush=True)
        if "knows" in q:
            two = lambda k: "; ".join(f"n{lo}–{hi} " + line(v, ".2f") for (lo, hi), v in zip(COARSE, q[k]))  # noqa: E731
            print(f"{'':34s} what the coarse core lacks: the mean of many draws knows {two('knows')} | strength of one draw's over the true one's {two('tells')}", flush=True)


def opened(a, years):
    import torch
    from ncore.stochastic.downscale import Refiner
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    R, D = Refiner(os.path.join(a.out, f"{a.name}.pt")).eval(), Analyses(a, years)
    R.flow.net.half = True
    return R, D, Board(D.grid["lat"], D.grid["lon"], D.grid["clat"], D.grid["clon"], D.sd, moments=False, season=with_season(a.board))


def judge(a):
    import torch
    R, D, cells = opened(a, [a.year])
    ways = {"coarse": None, "normal": (0, None), "flow": (a.steps, None), "flow on the board": (a.steps, 1.0)}
    if a.guide != 1.0:
        ways[f"flow on the board × {a.guide}"] = (a.steps, a.guide)
    T, g, t0 = {n: Tally(R, cells) for n in ways}, torch.Generator().manual_seed(a.seed), time.time()
    many = lambda v: v.expand(a.draws, *v.shape[1:])  # noqa: E731
    for k in np.linspace(2, len(D.at) - 3, a.times).astype(int):
        y, s, hour, z = D([k])
        c, start = R.low(y), torch.cat([R.start(1, g) for _ in range(a.draws)])
        for n, how in ways.items():
            if how is None:
                x = c
            elif how[0] == 0:
                x = c + start * R.sd * R.free
            else:
                x = R.draw(many(c), many(s), np.repeat(hour, a.draws), None if how[1] is None else many(z), how[0], start=start, guide=how[1] or 1.0)
            T[n].add(x, y[0], z[0], R.climate(s, hour)[0])
    res = {n: t.worth() for n, t in T.items()}
    print(f"{a.name} on {a.times} times of {a.year}, {a.draws} draws each ({time.time() - t0:.0f} s); rows " + " ".join(ROWS))
    told(res, "normal")
    json.dump(dict(about=vars(a), rows=ROWS, bands=BANDS, ways=res), open(os.path.join(a.out, f"{a.name}.{a.year}.json"), "w"))


def life(a):
    import torch
    R, D, _ = opened(a, a.train)
    k = np.linspace(0, len(D.at) - 2, a.times).astype(int)
    k = np.array([i if D.at[i][0] == D.at[i + 1][0] else i - 1 for i in k])
    w, skies, t0 = {"noise": [], "linear": []}, [], time.time()
    for i in k:
        y, S, hour, z = D([i, i + 1])
        w["noise"].append(R.noise_of(y, S, hour, z, a.steps))
        w["linear"].append(R.inside(y))
        skies.append(R.sky(R.low(y), S, hour))
    skies, lives, out = [torch.stack(v) for v in zip(*skies)], {}, os.path.join(a.out, f"{a.name}.pt")  # each [pairs, 2, …]

    def seen(x, share, of):  # by degree, the products of the later noise with what the wind has brought, of that with itself, of the later with itself
        s = [0.0] * 3
        for b in np.array_split(of, max(1, len(of) // 8)):
            new, old = R.sphere.coef(x[b, 1] * R.free), R.brought(x[b, 0], *([v[b, j] for v in skies] for j in (0, 1)), share)
            for j, (p, q) in enumerate(((new, old), (old, old), (new, new))):
                s[j] = s[j] + torch.einsum("brmn,bsmn->nrs", p, q.conj()).real.double() / len(of)
        return s

    for n, x in w.items():
        x, shares = torch.stack(x), (0.4, 0.55, 0.7, 0.85, 1.0)
        known = lambda S, B: (torch.linalg.solve(B + 1e-9 * torch.eye(B.shape[-1]), S.mT).mT @ S.mT)[R.top + 1:].diagonal(dim1=-2, dim2=-1)  # noqa: E731
        best = torch.stack([known(*seen(x, torch.full((len(ROWS), 1, 1), v), np.arange(0, len(k), 3))[:2]).sum(0) for v in shares]).argmax(0)
        share = torch.tensor([shares[int(b)] for b in best])
        S, B, C = seen(x, share[:, None, None], np.arange(len(k)))
        lives[n], all_ = dict(share=share.numpy(), S=S.numpy(), D=B.numpy()), C[R.top + 1:].diagonal(dim1=-2, dim2=-1)
        part = lambda lo, hi: " ".join(f"{float(v):.2f}" for v in known(S, B)[lo - R.top - 1:hi - R.top].sum(0) / all_[lo - R.top - 1:hi - R.top].sum(0))  # noqa: E731, B023
        print(f"{n}: takes {' '.join(f'{float(v):.2f}' for v in share)} of the wind of its level; of its variance is known six hours before "
              + "; ".join(f"n{lo}–{hi} {part(lo, hi)}" for lo, hi in BANDS if lo > R.top) + f" ({time.time() - t0:.0f} s)", flush=True)
    torch.save(dict(torch.load(out, map_location="cpu", weights_only=False), lives=lives), out + ".tmp")
    os.replace(out + ".tmp", out)


def link(a):
    import torch
    from ncore.stochastic.downscale import Sphere
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    T, D, op = np.load(a.maps), Analyses(a, [a.year]), torch.load(a.operator, map_location="cpu", weights_only=False)
    at, R, N = 4 * T["doy"] + T["hour"] + 4, len(ROWS), a.top + 1
    use = np.flatnonzero(at < len(D.at))[:: a.every]
    size = np.asarray(op["size"], float)[[4, 7, 10, 17, 20, 23]] * ([1e5] * 3 + [1.0] * 3)
    fine, core = Sphere(D.grid["lat"], len(D.grid["lon"]), a.top), Sphere(D.grid["clat"], len(D.grid["clon"]), 30)
    X, Y, S, hour = [], [], [], []
    for b in np.array_split(use, max(1, len(use) // 32)):
        y, s, h, _ = D(at[b])
        X.append(core.coef(torch.from_numpy(T["x"][b][:, :R].astype(np.float32)) * torch.from_numpy(size).float()[:, None, None])[..., :N, :N])
        Y.append(fine.coef(y))
        S.append(s)
        hour.append(h)
    X, Y, S, hour = torch.cat(X), torch.cat(Y), torch.cat(S), np.concatenate(hour)
    of = {}
    for h in range(4):  # the two climates' difference, by hour of the day and season
        on = torch.from_numpy(hour == h)
        back = torch.linalg.pinv(S[on]).to(X.dtype)
        of[h] = [torch.tensordot(back, v[on], 1) for v in (X, Y)]
        for v, m in zip((X, Y), of[h]):
            v[on] -= torch.tensordot(S[on].to(v.dtype), m, 1)
    xy, xx, yy = ((p * q.conj()).real.sum((0, 2)).numpy() for p, q in ((Y, X), (X, X), (Y, Y)))  # [R, n]
    gain, offset = xy / np.maximum(xx, 1e-30), np.stack([(of[h][1] - of[h][0] * torch.from_numpy(xy / np.maximum(xx, 1e-30)).float()[:, None]).numpy() for h in range(4)])
    same = xy / np.sqrt(np.maximum(xx * yy, 1e-30))
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "link.npz"), lat=D.grid["clat"], lon=D.grid["clon"], size=size, gain=gain, offset=offset, same=same)
    for r, name in enumerate(ROWS):
        print(f"{name}: factor at the degrees 1 5 10 15 20 25 " + " ".join(f"{gain[r, n]:.3f}" for n in (1, 5, 10, 15, 20, 25)) + " | correlation there "
              + " ".join(f"{same[r, n]:.3f}" for n in (1, 5, 10, 15, 20, 25)) + f" | left of the variance {1 - (xy[r] ** 2 / np.maximum(xx[r], 1e-30)).sum() / yy[r].sum():.4f}")


def forecast(a):
    import datetime as dt
    import torch
    from ncore.stochastic.downscale import Reading
    where, name = a.world.split(":")
    dates = [dt.date.fromisoformat(str(d)[:10]) for d in json.load(open(os.path.join(where, "result.json")))["meta"]["dates"]]
    R, D, cells = opened(a, [dates[0].year])
    maps, depth, place = (np.load(os.path.join(where, f"{name}.{v}.npy"), mmap_mode="r") for v in ("maps", "hours", "places"))
    M, read, t0 = maps.shape[1], Reading(os.path.join(a.out, "link.npz"), R.sphere), time.time()
    ways = {"coarse": None, "normal": ("new", 0, ""), "living": ("linear", 0, ""), "flow": ("new", 1, ""), "flow, living": ("blind", 1, ""),
            "flow on its board": ("new", 1, "own"), "flow on its board, living": ("noise", 1, "own"), "flow on nature's board, living": ("noise", 1, "true")}
    ways = {n: w for n, w in ways.items() if a.ways is None or n in a.ways}
    T = {lead: {n: Tally(R, cells) for n in ways} for lead in a.leads}
    many = lambda v: v.expand(M, *v.shape[1:])  # noqa: E731
    for i, date in enumerate(dates[: a.times]):
        first = 4 * (date.timetuple().tm_yday - 1) + 3  # 18 UTC of the date
        y, S, hour, z = D([first])
        noise = dict(noise=R.noise_of(y, S, hour, z, a.steps), blind=R.noise_of(y, S, hour, None, a.steps), linear=R.inside(y))
        noise, sky = {n: many(w) for n, w in noise.items() if any(v and v[0] == n for v in ways.values())}, [many(v) for v in R.sky(R.low(y), S, hour)]
        for step in range(1, max(a.leads) // 6 + 1):
            if first + step >= len(D.at):
                break
            y, S, hour, z = D([first + step])
            k, S, hour = divmod(step - 1, 4), many(S), np.repeat(hour, M)
            x = read(torch.from_numpy(maps[i, :, k[0], k[1], :len(ROWS)].astype(np.float32)), S, hour)
            was, sky, seed = sky, R.sky(x, S, hour), a.seed + 1000 * i + step
            noise = {n: R.live(w, was, sky, "linear" if n == "linear" else "noise", torch.Generator().manual_seed(seed)) for n, w in noise.items()}
            if 6 * step not in T:
                continue
            own = torch.from_numpy(np.concatenate([depth[i, :, k[0], k[1]].astype(np.float32), place[i, :, k[0], k[1]].astype(np.float32) / 254], 1))
            new = R.start(M, torch.Generator().manual_seed(seed))
            kept = {}
            for n, how in ways.items():
                if how is None:
                    f = x
                else:
                    w, on = new if how[0] == "new" else noise[how[0]], {"": None, "own": own, "true": many(z)}[how[2]]
                    f = R.draw(x, S, hour, on, a.steps, start=w, guide=a.guide if on is not None else 1.0) if how[1] else x + w * R.sd * R.free
                T[6 * step][n].add(f, y[0], z[0])
                kept[n] = f.half().numpy()
            if a.keep == [i, 6 * step]:
                np.savez(os.path.join(a.out, f"{a.name}.{name}.{date}+{6 * step}.npz"), true=y[0].numpy(), board=z[0].numpy(), own=own.numpy(), clim=R.climate(S[:1], hour[:1])[0].numpy(), **kept)
        print(f"{date} ({time.time() - t0:.0f} s)", flush=True)
    res = {lead: {n: t.worth() for n, t in q.items()} for lead, q in T.items() if all(t.n for t in q.values())}
    for lead, q in res.items():
        print(f"\n{name}, {lead} h, {next(iter(T[lead].values())).n} dates of {dates[0].year}, {M} members; rows " + " ".join(ROWS))
        told(q, "normal" if "normal" in q else next(iter(q)))
    json.dump(dict(about=vars(a), rows=ROWS, bands=BANDS, leads=res), open(os.path.join(a.out, f"{a.name}.{name}.{dates[0].year}.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["place", "fit", "judge", "life", "link", "forecast"])
    ap.add_argument("--name", default="y1")
    ap.add_argument("--fine", default="data/era5_1p5_topo", help="what refined_board.py fetch writes")
    ap.add_argument("--board", default="runs/topo/board", help="what refined_board.py board writes")
    ap.add_argument("--coarse", default="data/era5_5p625_6h")
    ap.add_argument("--out", default="runs/topo/downscale")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016], help="fit, life")
    ap.add_argument("--year", type=int, default=2017, help="judge, link")
    ap.add_argument("--maps", help="link: the true states of the year as the board's networks are told them")
    ap.add_argument("--operator", default="runs/topo/day_operator/w1d.pt", help="link: the board's operator, which knows the size of the rows")
    ap.add_argument("--world", help="forecast: DIR:NAME of an ensemble")
    ap.add_argument("--leads", type=int, nargs="+", default=[6, 12, 18, 24, 48, 72, 120, 240], help="forecast: hours")
    ap.add_argument("--ways", nargs="+", help="forecast: only these")
    ap.add_argument("--keep", type=int, nargs=2, help="forecast: keep the fields of this date (its number) at this lead")
    ap.add_argument("--every", type=int, default=1, help="only every this many of the times")
    ap.add_argument("--top", type=int, default=25, help="fit, link: the highest degree that the core carries")
    ap.add_argument("--sample", type=int, default=96, help="fit: times from which the strengths are taken")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=0.01)
    ap.add_argument("--steps", default=None, help="fit: how the network steps, adamw or muon (muon.py); elsewhere: steps along the flow")
    ap.add_argument("--faster", type=float, default=0.3)
    ap.add_argument("--blind", type=float, default=0.25, help="fit: how often the flow is not told the board")
    ap.add_argument("--slow", type=float, default=0.999, help="fit: the memory of the mean of the weights that is kept")
    ap.add_argument("--says", type=int, default=4, help="fit: reports in an epoch")
    ap.add_argument("--times", type=int, default=48, help="judge; life: pairs of times; forecast: at most so many dates")
    ap.add_argument("--draws", type=int, default=8, help="judge")
    ap.add_argument("--guide", type=float, default=1.0, help="judge: also with the board's pull times this; forecast: with it")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.steps = (args.steps or "muon") if args.what == "fit" else int(args.steps or 6)
    {"place": place, "fit": fit, "judge": judge, "life": life, "link": link, "forecast": forecast}[args.what](args)
