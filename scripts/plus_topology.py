"""The + version of the three-layer world (w16/w17) at 1.5° on one GPU of 96 GB, stage by stage (design.md §65.75, docs/plus_topology.md).

    python scripts/plus_topology.py STAGE --root DATA --run RUN [options]

    check       is this machine ready? the core on the CPU and on the GPU, the whole chain on six days with tiny networks, and how
                fast and how large the real ones are here → the hours that every stage will take
    data        ERA5 at 1.5° from the public archive into the store                                                            (no GPU)
    climate     the seasonal cycle
    core        the core's day from every analysis: what it lacks
    annihilate  the law in closed form: bias and annihilation at every scale
    pairs       nature's boards: the topology of every state
    panel       layer 1, one base network (--base a, b, …): the probability of what is left
    gauge       the bases together on days that they have not learnt from: σ held to the truth, the covariance the creation begins from
    word        layer 2: how likely every cell holds a pair of each kind and depth through the coming day
    operator    layer 3: flow matching, told x, layer 1 and the board
    tune        how much is created and what the days add up to in the mean, on forecasts of the year --choose
    verdict     ensembles of the years --judge against the analyses

Every stage goes on where it was cut off and does nothing when its file is there."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ncore.dynamics.sigma_dual import BlowUp  # noqa: E402
from ncore.plus import board as bd  # noqa: E402
from ncore.plus import store as ps  # noqa: E402
from ncore.plus.closure import DAY, Seeds, lessons  # noqa: E402
from ncore.plus.learn import learn  # noqa: E402
from ncore.plus.net import weights  # noqa: E402
from ncore.plus.panels import First, Frame, Operator, Panel  # noqa: E402
from ncore.plus.world import SCORED, World, calibrate, core_of, judge, load, table  # noqa: E402

STAGES = ("check", "data", "climate", "core", "annihilate", "pairs", "panel", "gauge", "word", "operator", "tune", "verdict")


def years(text: str) -> list[int]:
    """"1979-2016,2019" → the years."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def options(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--root", default="data/plus_1p5", help="the store: about 9 GB a year")
    ap.add_argument("--run", default="runs/plus_topology/m", help="the networks and the scores")
    ap.add_argument("--train", type=years, default=years("1979-2016"), help="the years to learn from, without --unseen")
    ap.add_argument("--unseen", type=years, default=years("2010,2013,2016"), help="years that layer 1 does not learn from: layers 2 and 3 end their lessons there")
    ap.add_argument("--choose", type=years, default=[2017], help="for tune")
    ap.add_argument("--judge", type=years, default=[2018, 2019], help="for the verdict; 2020 has been used, 2021 and 2022 are kept closed")
    ap.add_argument("--level", type=int, default=5, help="the core's mesh: 5 = 240 km, 6 = 120 km (eight times the time)")
    ap.add_argument("--substeps", type=int, default=None, help="the core's steps a day (default 64 on level 5, 128 on level 6)")
    ap.add_argument("--orography", default="data/orography/era5_0p25_orography.npz", help="scripts/orodrag_data.py; without it no mountain drag")
    ap.add_argument("--size", default="m", choices=("tiny", "s", "m", "l"), help="of the panel's bases and of the operator")
    ap.add_argument("--word-size", default="s", choices=("tiny", "s", "m", "l"))
    ap.add_argument("--base", default="a", help="panel: the name of the base, which is also its seed")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--samples", type=float, default=1e6, help="how many lessons the bases and the operator take")
    ap.add_argument("--word-samples", type=float, default=3e5)
    ap.add_argument("--last", type=float, default=0.25, help="the share of the word's and the operator's lessons, the last ones, that are of --unseen years")
    ap.add_argument("--no-board", type=float, default=0.15, help="the share of the operator's lessons in which it is not told the board")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save-memory", action="store_true", help="compute the networks' middle twice instead of keeping it (for --size l)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the networks (faster after some minutes; leave it out if it fails)")
    ap.add_argument("--core-batch", type=int, default=32)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--starts", type=int, default=48, help="dates a year of the verdict; tune takes half")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--ways", default="full", help="verdict: any of core,closure,mean,noboard,full (what of the structure is on)")
    ap.add_argument("--forecast-batch", type=int, default=32, help="members at a time")
    ap.add_argument("--flow-steps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="threads that read, processes that ride")
    ap.add_argument("--only-days", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="data: these days of every year only (a trial)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    a.train = [y for y in a.train if y not in a.unseen] or a.train
    return a


def say(*text):
    print(time.strftime("%m-%d %H:%M:%S"), *text, flush=True)


def there(file: str) -> bool:
    if os.path.exists(file):
        say(f"{file} is there")
        return True
    return False


# ---------------------------------------------------------------------- what is measured once
def room(a):
    """Stops here when the disk cannot hold the store: its files take their room only as they are written, and would fill it hours later."""
    years = {*a.train, *a.unseen, *a.choose, *a.judge}
    whole = 1461.0 * len(years) * sum(np.dtype(t).itemsize * float(np.prod(shape)) for t, shape in ps.KINDS.values())
    os.makedirs(a.root, exist_ok=True)
    has = sum(os.stat(os.path.join(d, f)).st_blocks * 512 for d, _, files in os.walk(a.root) for f in files)
    free = shutil.disk_usage(a.root).free
    say(f"{len(years)} years take {whole / 1e9:.0f} GB in {a.root}: {has / 1e9:.0f} GB are there, {free / 1e9:.0f} GB are free")
    if whole - has > free:
        raise SystemExit("NOT OK: that disk is too small. ROOT=... on a larger one, or fewer years: TRAIN=1999-2016.")


def data(a):
    if not a.only_days:
        room(a)
    ps.download(a.root, sorted({*a.train, *a.unseen, *a.choose, *a.judge}), workers=a.workers, days=a.only_days, log=say)


def climate(a):
    if not there(f := os.path.join(a.root, "climate.pt")):
        st = ps.Store(a.root)
        ps.Climate.fit(st, ps.Units(a.root), sorted({*a.train, *a.unseen}), f + ".part", every_days=1 if a.only_days else 3, device=a.device, workers=a.workers)
        os.replace(f + ".part", f)
        say(f"{f} written")


def core(a):
    st, dev = ps.Store(a.root), torch.device(a.device)
    c = core_of(a.root, a.level, a.substeps, oro_path=a.orography).to(dev)
    normal, t = ps.Climate(os.path.join(a.root, "climate.pt")).to(dev), ps.group("t")
    area = c.sphere.area[:, None] / ps.W
    parts = [("state", 0), ("state", DAY)]

    def starts(y):
        """The analyses of the year with one a day later."""
        ks = st.have("state", [y])
        return ks[np.isin(ks + DAY, st.have("state", [y, y + 1]))]

    def gone(k, x):
        """The core's day; nan where it does not hold."""
        try:
            return c(x, normal(k, t))
        except BlowUp:
            h = len(x) // 2
            return torch.cat([gone(k[:h], x[:h]), gone(k[h:], x[h:])]) if h else torch.full_like(x, torch.nan)

    f = os.path.join(a.root, "need_unit.npy")
    if not os.path.exists(f):
        u = ps.Units(a.root).to(dev)
        every = np.concatenate([starts(y) for y in a.train])
        some, total = every[np.linspace(0, len(every) - 1, min(64, len(every))).round().astype(int)], 0.0
        for k, (x, y) in ps.Feed(st, parts, ps.in_turn(some, a.core_batch), dev, a.workers):
            x, y = u.state(x), u.state(y)
            total = total + ((y - gone(k, x)).square() * area).sum((-1, -2)).nan_to_num().double().sum(0)
        np.save(f, (total / len(some)).sqrt().float().cpu().numpy())
        say(f"the core's day lacks {np.load(f)[ps.at('z500')]:.0f} m²/s² of z500 in the mean of {len(some)} days")
    u = ps.Units(a.root).to(dev)
    for y in sorted({*a.train, *a.unseen, *a.choose, *a.judge}):
        st.create("need", y)
        todo = np.setdiff1d(starts(y), st.have("need", [y]))
        t0, wrote, miss, n = time.time(), [], 0.0, 0
        for k, (x, truth) in ps.Feed(st, parts, ps.in_turn(todo, a.core_batch), dev, a.workers):
            need = u.state(truth) - gone(k, u.state(x))
            held = need.isfinite().flatten(1).all(1)
            if not bool(held.all()):
                say(f"the core does not hold from {[ps.moment(q) for q in k[~held.cpu()].tolist()]}: left out")
                k, need = k[held.cpu()], need[held]
            miss, n = miss + float((need[:, ps.at("z500")].square() * area).sum()), n + len(k)
            st.write("need", k.numpy(), u.pack(need).cpu().numpy())
            wrote += k.tolist()
            if len(wrote) >= 20 * a.core_batch:
                st.mark("need", wrote)
                wrote = []
                say(f"{y}: {n}/{len(todo)} days, z500 rmse {np.sqrt(miss / n):.1f}, {n / (time.time() - t0):.1f} days/s")
        if wrote:
            st.mark("need", wrote)
        say(f"{y}: the core has gone from {len(st.have('need', [y]))} analyses" + (f", z500 rmse {np.sqrt(miss / n):.1f} ({(time.time() - t0) / 60:.1f} min)" if n else ""))


def annihilate(a):
    if there(f := os.path.join(a.root, "closure.pt")):
        return
    F = Frame(a.root).to(a.device)
    F.closure.fit(ps.Store(a.root), F.units, sorted({*a.train, *a.unseen}), f + ".part", every_days=1 if a.only_days else 2, workers=a.workers, log=say)
    os.replace(f + ".part", f)
    for v in ("z500", "t500", "u250", "q700"):
        d = F.closure.decay(v)
        say(f"annihilated of the arrival's own departure in {v}: " + ", ".join(f"degree {i}–{j}: {float(d[i:j + 1].mean()):+.2f}" for i, j in ((1, 5), (6, 12), (13, 24), (25, 60), (61, 119))))


def pairs(a):
    st, dev = ps.Store(a.root), torch.device(a.device)
    F, z = Frame(a.root).to(dev), np.load(bd.ASSET)
    f = os.path.join(a.root, "pairs.npz")
    every = sorted({*a.train, *a.unseen, *a.choose, *a.judge})
    states = lambda ks: ((k, F.units.state(x)) for k, (x,) in ps.Feed(st, [("state", 0)], ps.in_turn(ks, a.core_batch), dev, a.workers))  # noqa: E731
    spread = lambda ks, n: ks[np.unique(np.linspace(0, len(ks) - 1, min(n, len(ks))).round().astype(int))]  # noqa: E731
    unit = os.path.join(a.root, "board_unit.npy")
    P = bd.Pairs(F.sphere, F.climate, np.load(unit) if os.path.exists(unit) else None).to(dev)
    if not os.path.exists(unit):
        np.save(unit, P.measure(states(spread(st.have("state", a.train), 1024))))
    for y in every:
        st.create("board", y)
        todo, t0, wrote = np.setdiff1d(st.have("state", [y]), st.have("board", [y])), time.time(), []
        for k, x in states(todo):
            st.write("board", k.numpy(), P(k, x).cpu().numpy())
            wrote += k.tolist()
        if wrote:
            st.mark("board", wrote)
        say(f"{y}: {len(st.have('board', [y]))} boards" + (f" ({len(todo) / (time.time() - t0):.0f} a second)" if len(todo) else ""))
    if not os.path.exists(f):
        b = st.read("board", spread(st.have("board", a.train), 6000))
        depths = bd.depths_of(b, z["ranks"], z["kinds"])
        np.savez(f + ".part.npz", unit=np.load(unit), depths=depths, ranks=z["ranks"], width=bd.Classes(depths, z["ranks"]).width.numpy())
        os.replace(f + ".part.npz", f)
    q = np.load(f)
    classes, g = bd.Classes(q["depths"], q["ranks"]), torch.Generator().manual_seed(0)
    for y in every:
        st.create("cell", y)
        ks = np.setdiff1d(st.have("board", [y]), st.have("cell", [y]))
        for some in ps.in_turn(ks, 64):
            st.write("cell", some, classes.of(torch.from_numpy(st.read("board", some)[:, :bd.K].astype(np.float32)), g).numpy().astype(np.uint8))
        if len(ks):
            st.mark("cell", ks)
    say(f"{f}: nature's depths and classes")


# ---------------------------------------------------------------------- what learns
def made(a, net):
    """On the device; the networks inside compiled if asked for."""
    net = net.to(a.device)
    if a.compile:
        for m in net.modules():
            if isinstance(m, (Panel, bd.Word, Operator)):
                m.net.compile()
    return net


def first_of_run(a, F) -> First:
    bases = sorted(f for f in os.listdir(a.run) if f.startswith("panel_") and f.endswith(".pt"))
    if not bases:
        raise SystemExit(f"no panel_*.pt in {a.run}: first the stage panel")
    one = First([load(Panel(a.size), os.path.join(a.run, f)) for f in bases])
    t = os.path.join(a.run, "temper.pt")
    if os.path.exists(t):
        one.temper.copy_(torch.load(t, map_location="cpu", weights_only=True))
    return made(a, one).eval().requires_grad_(False)


def seen(a, F, st, ks, batch, parts=Frame.PARTS):
    """Lessons of the times ks in turn."""
    for k, raw in ps.Feed(st, parts, ps.in_turn(ks, batch), a.device, a.workers):
        yield F.lesson(k, raw[:4]), raw[4:]


def panel(a):
    F, st = Frame(a.root).to(a.device), ps.Store(a.root)
    ks, test = lessons(st, a.train), lessons(st, a.choose)
    seed, steps = sum(ord(c) for c in a.base), int(a.samples // a.batch)
    torch.manual_seed(seed)
    net = made(a, Panel(a.size, save=a.save_memory))
    say(f"base {a.base}: {weights(net) / 1e6:.0f} M weights, {len(ks)} lessons of {len(a.train)} years, {steps} steps of {a.batch}")
    some = test[np.unique(np.linspace(0, len(test) - 1, min(len(test), 128)).round().astype(int))]
    names = {n: ps.at(n) for n in SCORED}

    def lesson_batches(start):
        for k, raw in ps.Feed(st, F.PARTS, ps.at_random(ks, a.batch, steps, seed, start), a.device, a.workers):
            yield F.lesson(k, raw)

    def probe(net):
        """The year --choose, never learnt from."""
        left, had, n = 0.0, 0.0, 0
        for d, _ in seen(a, F, st, some, a.batch):
            m, _ = net(F.told(d.k, d.x, d.a, d.before), F.numbers(d.k))
            left, had = left + ((d.y - m).square() * F.area).mean((-1, -2)).sum(0), had + (d.y.square() * F.area).mean((-1, -2)).sum(0)
            z = ps.at("z500")
            n += float((((d.y - m)[:, z] * F.unit[z]).square() * F.area).mean((-1, -2)).sum())
        text = "left of the unseen year: " + ", ".join(f"{v} {float(left[c] / had[c]):.3f}" for v, c in names.items()) + f"; z500 rmse on day 1 {np.sqrt(n / len(some)):.1f}"
        return text, float((left * F.weight[:, 0, 0]).sum() / (had * F.weight[:, 0, 0]).sum())

    learn(net, lambda net, d: net.loss(F, d), lesson_batches, steps, os.path.join(a.run, f"panel_{a.base}.pt"), about={"size": a.size, "base": a.base, "years": a.train},
          lr=a.lr, seed=seed, probe=probe, probe_every=max(steps // 20, 10), log_every=min(100, max(steps // 10, 1)), log=say)


def gauge(a):
    F, st = Frame(a.root).to(a.device), ps.Store(a.root)
    ks = lessons(st, a.unseen)
    t, s = os.path.join(a.run, "temper.pt"), os.path.join(a.run, "seeds.pt")
    if not os.path.exists(t):
        one = first_of_run(a, F)
        left = one.gauge(F, (d for d, _ in seen(a, F, st, ks[:: max(1, len(ks) // 2000)], a.batch)))
        torch.save(one.temper.cpu(), t)
        say(f"{len(one.bases)} bases on unseen days leave " + ", ".join(f"{v} {float(left[ps.at(v)]):.3f}" for v in SCORED)
            + f"; the square of what they miss is {float(one.temper.exp().mean()):.2f} times what σ² had said (now put right)")
    if not os.path.exists(s):
        one, law = first_of_run(a, F), Seeds(F.coefficients).to(a.device)
        law.begin()
        with torch.no_grad():
            for d, _ in seen(a, F, st, ks[:: max(1, len(ks) // 3000)], a.batch):
                m, v = one(F.told(d.k, d.x, d.a, d.before), F.numbers(d.k))
                law.add((d.y - m) * (-0.5 * v).exp())
        law.end(s)
    say(f"{t}, {s}")


def in_two_parts(a, st, steps, seed, start):
    """The times of the batches: first of the years of layer 1, then of those it has not seen."""
    change = steps - int(a.last * steps)
    yield from ps.at_random(lessons(st, a.train), a.batch, change, seed, start)
    yield from ps.at_random(lessons(st, a.unseen), a.batch, steps - change, seed + 1, max(start - change, 0))


def word(a):
    F, st, z = Frame(a.root).to(a.device), ps.Store(a.root), np.load(os.path.join(a.root, "pairs.npz"))
    one, steps = first_of_run(a, F), int(a.word_samples // a.batch)
    torch.manual_seed(7)
    net = made(a, bd.Word(F.TOLD + 2 * ps.C, F.NUMBERS, a.word_size, torch.as_tensor(z["width"]), save=a.save_memory))
    parts = F.PARTS + [("cell", h) for h in range(1, bd.HOURS + 1)]
    w = torch.cos(torch.deg2rad(torch.as_tensor(bd.CLAT, dtype=torch.float32)))[:, None].to(a.device)
    w = w / w.mean()
    test = lessons(st, a.choose)
    some = test[np.unique(np.linspace(0, len(test) - 1, min(len(test), 64)).round().astype(int))]
    say(f"word: {weights(net) / 1e6:.0f} M weights, {steps} steps of {a.batch}")

    def told(d):
        with torch.no_grad():
            m, v = one(F.told(d.k, d.x, d.a, d.before), F.numbers(d.k))
            return F.second(d.k, d.x, d.a, d.before, m, v), F.numbers(d.k)

    def batches(start):
        for k, raw in ps.Feed(st, parts, in_two_parts(a, st, steps, 7, start), a.device, a.workers):
            yield F.lesson(k, raw[:4]), torch.stack(raw[4:], 1)

    def loss(net, batch):
        n = bd.nats(net(*told(batch[0])), batch[1], w)
        return n, {"nats": n.detach()}

    def probe(net):
        got = [[], []]
        for d, cell in seen(a, F, st, some, a.batch, parts):
            cell = torch.stack(cell, 1)
            p = net(*told(d))
            got[0].append(float(bd.nats(p, cell, w)) * len(cell))
            got[1].append(float(bd.nats(net.had.expand(len(cell), bd.HOURS, -1, -1, -1, 64), cell, w)) * len(cell))
        return f"nats a cell in the unseen year {sum(got[0]) / len(some):.4f}, without any knowledge {sum(got[1]) / len(some):.4f}", sum(got[0]) / len(some)

    learn(net, loss, batches, steps, os.path.join(a.run, "word.pt"), about={"size": a.word_size}, lr=a.lr, seed=7, probe=probe, probe_every=max(steps // 10, 10),
          log_every=min(100, max(steps // 10, 1)), log=say)


def operator(a):
    F, st = Frame(a.root).to(a.device), ps.Store(a.root)
    one, law, steps = first_of_run(a, F), Seeds(F.coefficients, os.path.join(a.run, "seeds.pt")).to(a.device), int(a.samples // a.batch)
    torch.manual_seed(11)
    net = made(a, Operator(a.size, save=a.save_memory))
    parts = F.PARTS + [("board", 2), ("board", 4)]
    test = lessons(st, a.choose)
    some = test[np.unique(np.linspace(0, len(test) - 1, min(len(test), 64)).round().astype(int))]
    say(f"operator: {weights(net) / 1e6:.0f} M weights, {steps} steps of {a.batch}")

    def told(d, boards, has):
        """(r, what is told)"""
        with torch.no_grad():
            m, v = one(F.told(d.k, d.x, d.a, d.before), F.numbers(d.k))
            r = ((d.y - m) * (-0.5 * v).exp()).clamp(-15, 15)
            return r, net.given(F.second(d.k, d.x, d.a, d.before, m, v), F.numbers(d.k), torch.stack(boards, 1), has)

    def batches(start):
        for k, raw in ps.Feed(st, parts, in_two_parts(a, st, steps, 11, start), a.device, a.workers):
            yield F.lesson(k, raw[:4]), raw[4:]

    def loss(net, batch):
        d, boards = batch
        r, given = told(d, boards, torch.rand(len(d.x), device=d.x.device) >= a.no_board)
        return net.loss(F, r, law.draw(len(r)), *given)

    def probe(net):
        g, got = torch.Generator(a.device).manual_seed(0), {True: 0.0, False: 0.0}
        for d, boards in seen(a, F, st, some, a.batch, parts):
            seeds, t = law.draw(len(d.x), g), torch.rand(len(d.x), generator=g, device=d.x.device)
            for has in got:
                r, given = told(d, boards, torch.full((len(d.x),), has, device=d.x.device))
                got[has] += float(net.loss(F, r, seeds, *given, t=t)[0]) * len(d.x)
        return f"flow matching in the unseen year {got[True] / len(some):.4f} with nature's board, {got[False] / len(some):.4f} without", got[True] / len(some)

    learn(net, loss, batches, steps, os.path.join(a.run, "operator.pt"), about={"size": a.size}, lr=a.lr, seed=11, probe=probe, probe_every=max(steps // 20, 10),
          log_every=min(100, max(steps // 10, 1)), log=say)


# ---------------------------------------------------------------------- forecasts
def starts_of(a, st, year: int, n: int) -> np.ndarray:
    """18 UTC of the evenings before n dates spread over the year (those of the verdicts of w16): the first day's mean is that of a date."""
    first = ps.first_of(year) - 1 + 4 * np.linspace(0, 365 - a.days - 1, n).astype(int)
    can = np.intersect1d(st.have("state", [year - 1, year]), st.have("need", [year - 1, year]) + DAY)  # with what was lacking the day before
    states = set(st.have("state", [year - 1, year, year + 1]).tolist())
    whole = np.array([k for k in can if all(int(k) + j in states for j in range(4 * a.days + 1))], int)
    if a.only_days:
        return whole[:: max(1, len(whole) // n)][:n]
    lost = np.setdiff1d(first, whole)
    if len(lost):
        raise SystemExit(f"{len(lost)} of {n} starts of {year} are not in the store, e.g. {ps.moment(lost[0])}")
    return first


def the_world(a, way) -> World:
    return World(a.root, a.run, way, workers=a.workers if way == "full" and a.workers > 1 else 0, flow_steps=a.flow_steps, level=a.level, steps=a.substeps,
                 oro_path=a.orography).to(a.device).eval()


def score(out) -> float:
    """The mean of the CRPS over the season's own error, over the variables and leads."""
    return float(np.mean(np.nanmean(out["crps"], 0) / np.sqrt(np.nanmean(out["climate2"], 0))))


def tune(a):
    if there(f := os.path.join(a.run, "tune.pt")):
        return
    st, w = ps.Store(a.root), the_world(a, "full")
    ks = np.concatenate([starts_of(a, st, y, max(a.starts // 2, 1)) for y in a.choose])
    run = lambda seed: judge(w, st, ks, a.members, a.days, a.forecast_batch, seed, log=lambda s: None)  # noqa: E731
    out = run(0)
    say(f"as learnt: mean CRPS over the season's error {score(out):.4f}\n{table(out)}")
    if len(ks) > 3:
        w.drift = calibrate(out).to(a.device)
        say(f"without what the days add up to in the mean: {score(run(1)):.4f}")
    got = {}
    for level in (0.95, 1.0, 1.05, 1.1):
        w.level = level
        got[level] = score(run(1))
        say(f"created × {level}: {got[level]:.4f}")
    level = min(got, key=got.get)
    torch.save({"level": level, "drift": torch.zeros(a.days, ps.C, ps.H, 1) if w.drift is None else w.drift.cpu(), "tried": got}, f)
    say(f"{f}: level {level}")


def verdict(a):
    st = ps.Store(a.root)
    for way in a.ways.split(","):
        w = the_world(a, way)
        for y in a.judge:
            f = os.path.join(a.run, f"verdict_{way}_{y}.npz")
            if there(f):
                continue
            out = judge(w, st, starts_of(a, st, y, a.starts), a.members if way in ("full", "noboard") else 1, a.days, a.forecast_batch, log=say)
            np.savez_compressed(f, starts=starts_of(a, st, y, a.starts), scored=np.array(SCORED), **{k: v for k, v in out.items() if k != "bias"}, bias=out["bias"].mean(0))
            say(f"{y}, {way}\n{table(out)}")


# ---------------------------------------------------------------------- is this machine ready?
def check(a):
    """In a store of its own beside --root (six days of January 2015, 0.4 GB), with networks that every check makes anew."""
    cuda = a.device.startswith("cuda")
    b = argparse.Namespace(**vars(a))
    b.root, b.run = a.root.rstrip("/") + "_check", a.run.rstrip("/") + "_check"
    b.train = b.unseen = b.choose = b.judge = [2015]
    b.only_days, b.size, b.word_size, b.batch, b.samples, b.word_samples = (0, 6), "tiny", "tiny", 2, 40, 20
    b.starts, b.members, b.days, b.forecast_batch, b.core_batch, b.workers = 2, 2, 2, 4, 4, min(a.workers, 4)
    shutil.rmtree(b.run, ignore_errors=True)
    os.makedirs(b.run)
    say(f"torch {torch.__version__}, {torch.cuda.get_device_name(0) if cuda else 'no GPU'}, {os.cpu_count()} cores")
    if cuda:
        room(a)
    data(b)
    climate(b)
    if cuda:
        alike(b)
    for name in ("core", "annihilate", "pairs", "panel", "gauge", "word", "operator", "tune", "verdict"):
        t0 = time.time()
        if name == "verdict":
            b.ways = "core,closure,mean,noboard,full"
        globals()[name](b)
        say(f"— {name}: the chain holds ({time.time() - t0:.0f} s)")
    if cuda:
        hours(a, b)


def alike(b):
    """Six hours of the core on the CPU and on the device: the same?"""
    st, u, dev = ps.Store(b.root), ps.Units(b.root), torch.device(b.device)
    ks = st.have("state", [2015])[:1]
    x, normal = u.state(torch.from_numpy(st.read("state", ks))), ps.Climate(os.path.join(b.root, "climate.pt"))(torch.as_tensor(ks), ps.group("t"))
    c = core_of(b.root, b.level, b.substeps, oro_path=b.orography)
    here = c(x, normal, hours=6)
    off = float(((here - c.to(dev)(x.to(dev), normal.to(dev), hours=6).cpu()).square().mean((0, 2, 3)).sqrt() / u.unit[:, 0, 0]).max())
    say(f"six hours of the core on the CPU and on the GPU differ by {off:.1e} of a channel's spread at most")
    if not off < 1e-3:
        raise SystemExit("NOT OK: the core does something else on this GPU. Please send this log.")


def disk(st, year: int, threads: int) -> float:
    """The MB a second that states come from the store's disk, past the system's memory; nan where the disk cannot be asked so."""
    import mmap
    from concurrent.futures import ThreadPoolExecutor

    ks, one = st.have("state", [year]) - ps.first_of(year), 2 * ps.C * ps.H * ps.W // 4096 * 4096
    try:
        fd = os.open(st.path("state", f"{year}.npy"), os.O_RDONLY | os.O_DIRECT)
    except (OSError, AttributeError):
        return float("nan")

    def read(k):
        with mmap.mmap(-1, one) as room:  # whole pages, as such a read demands
            return os.preadv(fd, [room], int(k) * one)

    try:
        with ThreadPoolExecutor(threads) as pool:
            t0 = time.time()
            got = sum(pool.map(read, np.resize(ks, 256)))
            return got / (time.time() - t0) / 1e6
    except OSError:
        return float("nan")
    finally:
        os.close(fd)


def hours(a, b):
    """The seconds of a step of every stage at its real size, and what they come to."""
    F, st, dev = Frame(b.root).to(a.device), ps.Store(b.root), torch.device(a.device)
    ks, total = lessons(st, [2015]), {}
    n = lambda q: np.resize(ks, q)  # noqa: E731

    def pace(name, step, times, size):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for i in range(12):
                if i == 4:
                    torch.cuda.synchronize()
                    t0 = time.time()
                step()
        except torch.cuda.OutOfMemoryError:
            raise SystemExit(f"NOT OK: {name}, {size} does not fit on this card. A smaller --batch, or --save-memory.")
        torch.cuda.synchronize()
        s = (time.time() - t0) / 8
        total[name] = s * times / 3600
        say(f"{name}: {s:.2f} s for {size}, {torch.cuda.max_memory_allocated() / 2**30:.0f} GB → {total[name]:.1f} h")

    c = core_of(b.root, a.level, a.substeps, oro_path=a.orography).to(dev)
    u, t = F.units, ps.group("t")
    k = torch.as_tensor(n(a.core_batch))
    x = u.state(torch.from_numpy(st.read("state", k.numpy())).to(dev))
    all_years = len({*a.train, *a.unseen, *a.choose, *a.judge})

    def run_core(k=k, x=x):
        t0 = time.time()
        c(x, F.climate(k, t))
        torch.cuda.synchronize()
        return time.time() - t0

    run_core()
    s = min(run_core() for _ in range(2))
    total["core"] = s * all_years * 1461 / a.core_batch / 3600
    say(f"core: {s:.1f} s for a day of {a.core_batch} states → {total['core']:.1f} h for {all_years} years")
    k = n(a.batch)
    raw = [torch.from_numpy(st.read(kind, k + off)).to(dev) for kind, off in F.PARTS + [("cell", h) for h in range(1, 5)] + [("board", 2), ("board", 4)]]
    d = F.lesson(torch.as_tensor(k), raw[:4])
    net = made(a, Panel(a.size, save=a.save_memory))
    say(f"a base of layer 1 has {weights(net) / 1e6:.0f} M weights")

    def step_of(net, loss):
        opt = torch.optim.AdamW(net.parameters(), lr=1e-5, fused=True)

        def step():
            e = loss(net)
            opt.zero_grad(set_to_none=True)
            e.backward()
            opt.step()
        return step

    pace("panel (each base)", step_of(net, lambda net: net.loss(F, d)[0]), a.samples / a.batch, f"a step of {a.batch}")
    asks = sum(v[0].numel() * v.element_size() for v in raw[:4]) / 1e6 * a.samples / total["panel (each base)"] / 3600
    say(f"at that pace the panel reads {asks:.0f} MB a second; the disk of {b.root} gives {disk(st, 2015, a.workers):.0f}")
    one = First([Panel(a.size).to(dev) for _ in range(2)]).to(dev).eval().requires_grad_(False)

    def told():
        with torch.no_grad():
            m, v = one(F.told(d.k, d.x, d.a, d.before), F.numbers(d.k))
            return m, v, F.second(d.k, d.x, d.a, d.before, m, v), F.numbers(d.k)

    del net
    z = np.load(os.path.join(b.root, "pairs.npz"))
    net = made(a, bd.Word(F.TOLD + 2 * ps.C, F.NUMBERS, a.word_size, torch.as_tensor(z["width"]), save=a.save_memory))
    w = torch.ones(32, 1, device=dev)
    pace("word", step_of(net, lambda net: bd.nats(net(*told()[2:]), torch.stack(raw[4:8], 1), w)), a.word_samples / a.batch, f"a step of {a.batch}")
    net = made(a, Operator(a.size, save=a.save_memory))
    law = Seeds(F.coefficients, os.path.join(b.run, "seeds.pt")).to(dev)

    def creation(net):
        m, v, second, numbers = told()
        return net.loss(F, d.y - m, law.draw(a.batch), *net.given(second, numbers, torch.stack(raw[8:], 1), torch.ones(a.batch, device=dev)))[0]

    pace("operator", step_of(net, creation), a.samples / a.batch, f"a step of {a.batch}")
    whole = sum(total.values()) + total["panel (each base)"]
    say(f"OK: with two bases about {whole:.0f} h of GPU for core, panel, word and operator; data, climate, annihilate, pairs, gauge, tune and verdict come on top")


if __name__ == "__main__":
    args = options()
    torch.backends.cudnn.benchmark = True  # the maps never change their size
    os.makedirs(args.run, exist_ok=True)
    globals()[args.stage](args)
    json.dump(vars(args), open(os.path.join(args.run, f"{args.stage}.json"), "w"), indent=1)
