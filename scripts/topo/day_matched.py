"""The creation that belongs to the state of its day (ncore/stochastic/matched.py, design.md §65.53): its lessons, its law, its fit, what it draws.

The units of the panel (``day_units.py``) hold many years of the core's own one-day forecasts and what they lacked, the need, in 2P rows (the day's
end and the mean of the day). What a panel leaves of the need is an honest lesson only on days that it has not seen, so an older panel is asked, about the
years before those that it has learnt from, and those of its networks that have not seen the later years about these.

``answers``: what a panel says of the rows of the day's end, which the flow is for, on the days of the units; written beside their files, 8 bits a number.
``law``: the linear maps, degree by degree, that give draws of the creation's law (``--creation``), times the size that the panel gives to every place, the
covariances of what it leaves: the base of the flow, for the lessons and for the panel that the forecasts use. ``fit``: the velocity; the last ``--hold``
days of every unit choose the epoch; with ``--reader`` the board scores its draws and it learns from that too. ``even``: how much of what the flow does to the draws is right, by rows and degrees, and one more such map, which gives
them the covariances that a velocity learnt by least squares has made a little too small. ``tell``: draws for days of a year that nobody has seen beside draws of the law, and what is right about them: size by scale, the
share of the rest that the mean of the draws knows, CRPS.

The units hold the need on the grid of the maps, and the way there and back smooths the small scales. So a draw goes the same way before its
covariances are set beside those of what is left.

    U="h1979 h1981 h1983 h1985 h1987 u1 u2"
    python scripts/topo/day_matched.py answers --units $U --panel e5c
    python scripts/topo/day_matched.py answers --units 2017 --panel e6c
    python scripts/topo/day_matched.py law --units $U --known e5c --panel e6c --creation b6 --name m1
    python scripts/topo/day_matched.py fit --units $U --name m1 --width 64 --epochs 12
    python scripts/topo/day_matched.py even --name m1
    python scripts/topo/day_matched.py tell --name m1
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_end as de  # noqa: E402
import day_frame as df  # noqa: E402
import day_level as dl  # noqa: E402
import day_units as du  # noqa: E402

ROOT = du.ROOT
BANDS = ((1, 5), (6, 12), (13, 20), (21, 25))
MOST, LOW, STEP = 25.0, -4.5, 0.03  # what the 8 bits stand for: of a mean up to 25 times the row's size the signed root, of ln σ steps of 0.03 from -4.5 on


def still(f):
    """``f`` without gradients."""
    def g(a):
        import torch
        with torch.no_grad():
            return f(a)
    return g


def file(a, end, name=None):
    return os.path.join(ROOT, "runs/topo/day_operator", f"{name or a.name}.{end}")


def flow_of(a, ck):
    """The flow that is kept in a file NAME.matched.pt, ready to be asked."""
    from ncore.stochastic.matched import Matched
    flow = Matched(*ck["signs"], ck["width"], ck["blocks"])
    flow.net.load_state_dict(ck["state"])
    flow.eval()
    flow.net.half = not a.full
    return flow


def coded(known, size):
    """The mean (in units of the rows) and ln σ in 8 bits."""
    k = known.sign() * (known.abs() / MOST).clamp_max(1).sqrt() * 127
    return k.round().to(known.new_empty(0).char().dtype), ((size - LOW) / STEP).round().clamp(0, 255).byte()


def read(known, size):
    k = known.float() / 127
    return k * k.abs() * MOST, size.float() * STEP + LOW


class Degrees:
    """The modes by degree, their way to the mesh and to the grid of the maps and back, for rows in their units."""

    def __init__(self, ref):
        import torch
        from ncore.stochastic.matched import slices
        from ncore.stochastic.panel import grid_to_cells
        self.t, self.deg, self.P = torch, np.asarray(ref["deg"]).astype(int), ref["P"]
        self.at, z = slices(self.deg), df.load(ref["collection"], ())
        self.unit = torch.as_tensor(ref["size"] / ref["area"] ** 0.5).float()[None, :, None]
        self.to_cells = torch.tensor(grid_to_cells(ref["lat"], ref["lon"], np.asarray(ref["xyz"], float))).float().T  # [H · W, V]
        self.inv, self.fwd, self.to_modes, self.to_grid = (torch.as_tensor(np.asarray(v)).float() for v in (z["inv"], z["fwd"], ref["to_modes"], ref["to_grid"]))

    def sized(self, u, size):
        """The modes u [B, P, M] with the size exp(``size`` [B, P, H · W]) at every place, as the core gives it to them on the mesh."""
        return ((u @ self.inv) * (size @ self.to_cells).exp()) @ self.fwd

    def second(self, x, y=None):
        """Σ x yᵀ [N + 1, R, R] over the days and the modes of every degree of x, y [B, R, M]."""
        flat = lambda v, s: v[..., s].transpose(0, 1).flatten(1).double()  # noqa: E731
        return np.stack([(flat(x, s) @ flat(x if y is None else y, s).T).numpy() for s in self.at])


class Law:
    """Draws of the creation's law on the modes, in units of the rows and before the size of a place. ``fill``: a pool of ``n`` drawn anew every epoch, two of
    which are mixed for a lesson."""

    def __init__(self, name, D, gen, n: int = 0):
        import torch
        from ncore.stochastic.day_operator import Creation
        self.t, self.law, self.D, self.gen, self.n = torch, Creation.of(torch.load(file(None, "pt", name), map_location="cpu", weights_only=False)), D, gen, n

    def draw(self, B, rows=None):
        return (self.law(self.t.randn(B, 2 * self.D.P, len(self.D.deg), generator=self.gen)) / self.D.unit)[:, :rows]

    def fill(self):
        self.pool = self.t.cat([self.draw(min(64, self.n - k), self.D.P) for k in range(0, self.n, 64)])

    def __call__(self, B):
        """Two of the pool turned into one another by an angle: as Gaussian as they, and new."""
        i, j = self.t.randint(self.n, (2, B), generator=self.gen)
        a = 2 * np.pi * self.t.rand(B, 1, 1, generator=self.gen)
        return a.cos() * self.pool[i] + a.sin() * self.pool[(i + 1 + j % (self.n - 1)) % self.n]


@still
def answers(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref = du.common(a)
    D, area = Degrees(ref), ref["counts"]["scores"].area
    for u in a.units:
        t0, out = time.time(), [os.path.join(ROOT, a.units_dir, u, f"{a.panel}.{k}.npy") for k in ("known", "size")]
        if all(map(os.path.exists, out)):
            continue
        X, target, days = du.of_units(a, ref, [u])
        says, shape, left = dl.panel(a, ref, X, days), (len(X), D.P, len(ref["lat"]) * len(ref["lon"])), np.zeros(2)
        known, size = (np.lib.format.open_memmap(f + ".new", "w+", dtype=t, shape=shape) for f, t in zip(out, (np.int8, np.uint8)))
        for i in np.array_split(np.arange(len(X)), -(-len(X) // 32)):
            m, s = says(i)
            m, y = (m / D.unit) @ D.to_grid, torch.from_numpy(target[i].astype(np.float32))
            left += [float((v.square() @ area).sum()) for v in (y - m, y)]
            known[i], size[i] = (v.numpy() for v in coded(m[:, :D.P], 0.5 * s[:, :D.P]))
        for v, f in zip((known, size), out):
            v.flush()
            os.replace(f + ".new", f)
        print(f"{u}: {len(X)} days, left of the need {left[0] / left[1]:.4f} ({time.time() - t0:.0f} s)", flush=True)


@still
def law(a):
    """T: from a draw, sized, to one with the covariances of what is left; q: what is left of a row, its rms on the grid; "back": the factors by row and
    degree that undo what the way over the grid does to such a field; "of_end": what the law's mean of a day has of its end."""
    import torch
    from ncore.stochastic.matched import carried
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, out, gen = du.common(a), {"creation": a.creation, "known": a.known, "panel": a.panel}, torch.Generator().manual_seed(a.seed)
    D, P, area = Degrees(ref), ref["P"], ref["counts"]["scores"].area
    draws = Law(a.creation, D, gen)
    for side, units, panel in (("lessons", a.units, a.known), ("use", [str(a.year)], a.panel)):
        target, known, said = (du.Files([os.path.join(ROOT, a.units_dir, u, f"{f}.npy") for u in units]) for f in ("target", f"{panel}.known", f"{panel}.size"))
        some = np.arange(0, len(target), -(-len(target) // a.some))
        E, was, back, q, N = 0.0, 0.0, 0.0, 0.0, len(some)
        for i in np.array_split(some, -(-N // 64)):
            k, s = read(torch.from_numpy(known[i]), torch.from_numpy(said[i]))
            r, c = torch.from_numpy(target[i][:, :P].astype(np.float32)) - k, D.sized(draws.draw(len(i), P), s)
            seen = (c @ D.to_grid) @ D.to_modes
            E, was, q = E + D.second(r @ D.to_modes), was + D.second(seen), q + (r.square() @ area).sum(0).numpy()
            back = back + np.stack([[np.bincount(D.deg, (x * seen).double().sum(0)[p].numpy()) for p in range(P)] for x in (c, seen)])
        n = N * np.bincount(D.deg)[:, None, None]
        out[side] = {"E": E / n, "was": was / n, "q": np.sqrt(q / N), "back": back}
    # how the rows go together is read from the many years, how large they are for the panel in use from the year that it has not seen
    size = lambda C: np.sqrt(np.maximum(np.einsum("nrr->nr", C), 1e-30))  # noqa: E731
    f = size(out["use"]["E"]) / size(out["lessons"]["E"])
    out["use"]["E"] = out["lessons"]["E"] * f[:, :, None] * f[:, None]
    for v in (out["lessons"], out["use"]):
        v["T"] = carried(v["was"], v["E"])
    back = sum(v.pop("back") for v in (out["lessons"], out["use"]))
    out["back"] = back[0] / np.maximum(back[1], 1e-30) * (np.arange(back.shape[-1]) > 0)
    S = sum(D.second(draws.draw(64)) for _ in range(32))
    out["of_end"] = np.stack([np.linalg.lstsq(c[:P, :P] + 1e-6 * np.diag(np.diag(c[:P, :P])), c[:P, P:], rcond=None)[0].T * (n > 0) for n, c in enumerate(S)])
    torch.save(out, file(a, "law.pt"))
    lay, n = lambda v: "  ".join(f"{k} {v[r0:r1].mean():.2f}" for k, (r0, r1) in ref["rows"].items()), np.bincount(D.deg)[1:, None]  # noqa: E731
    for k in ("lessons", "use"):
        E, was, T = (out[k][v][1:] for v in ("E", "was", "T"))
        same = np.einsum("nrs,nsr->nr", T, was) / (size(was) * size(E))
        print(f"{k}: rms of the rest {lay(out[k]['q'])}; over that of the sized draws {lay(np.sqrt((n * size(E)**2).sum(0) / (n * size(was)**2).sum(0)))}; correlation of a draw with what the map makes of it {lay((n * same).sum(0) / n.sum())}")
    print("the way over the grid undone by the factors, degrees 1 5 10 15 20 25 30: " + "  ".join(f"{out['back'][:, k].mean():.2f}" for k in (1, 5, 10, 15, 20, 25, 30) if k < back.shape[-1]) +
          f"\nof the law's mean of a day its end tells {lay(1 - np.stack([np.diag(c[P:, P:] - b @ c[:P, P:]) for b, c in zip(out['of_end'][1:], S[1:])]).sum(0) / np.stack([np.diag(c[P:, P:]) for c in S[1:]]).sum(0))}\n→ {os.path.relpath(file(a, 'law.pt'), ROOT)}")


class Lessons(Degrees):
    """Days of the units as the flow is shown them, and what the panel ``panel`` has left of the rows of their ends; ``side``: which of the law's two maps
    the base takes. Days of the world's own forecasts (``own``) have no such rest, the need is what the forecast gave them; and the core makes more of the
    draws of later days, the more [T, P, N + 1]."""

    def __init__(self, a, ref, units, panel, z, side="lessons"):
        super().__init__(ref)
        self.H, self.W = len(ref["lat"]), len(ref["lon"])
        self.X, self.target, self.days = du.of_units(a, ref, units)
        self.said = [du.Files([os.path.join(ROOT, a.units_dir, u, f"{panel}.{k}.npy") for u in units]) for k in ("known", "size")]
        self.N = de.Net(self.days, self.X, 8, 1, 0.0)  # what shows a day to a network of the panel
        self.signs, self.area, self.keep = (self.N.sign, de.signs(ref["rows"], self.P)), ref["counts"]["scores"].area, ref["keep"]
        self.T, self.q = self.t.as_tensor(z[side]["T"]).float(), self.t.as_tensor(z[side]["q"]).float()[None, :, None]
        days = [np.load(os.path.join(ROOT, a.units_dir, u, "days.npz")) for u in units]
        self.kept = {k: np.concatenate([d[k] for d in days]) for k in ("lead", "start") if all(k in d for d in days)}
        self.more = np.concatenate([d["level"][np.minimum(d["lead"], len(d["level"]) - 1)] for d in days]).astype(np.float32) if self.kept else None

    def __len__(self):
        return len(self.target)

    def shown(self, i):
        """The panel's maps of the days ``i`` without the fixed ones and these [B, …, H, W]."""
        x = self.N.shown(i)
        return x[:, :-6], x[:, -6:]

    def panel(self, i):
        """(known, ln σ) [B, P, H · W] in units of the rows."""
        return read(*(self.t.from_numpy(v[i]) for v in self.said))

    def need(self, i):
        return self.t.from_numpy(self.target[i][:, :self.P].astype(np.float32))

    def maps(self, x):
        return x.view(len(x), -1, self.H, self.W)

    def arrival(self, i):
        """What the days ``i`` arrive at once the annihilation has acted [B, P, H · W], in units of the rows."""
        n, k = self.X.shape[1], self.t.as_tensor(np.asarray(self.keep["arrival"]) / self.unit[0, :self.P, 0].numpy()).float()
        return self.t.from_numpy(self.X[i][:, n - 2 * self.P:n - self.P].astype(np.float32)).flatten(2) * k[:, None]

    def base(self, u, size):
        """The base of the flow [B, P, H · W], in units of what is left of the rows, from draws ``u`` of the law."""
        from ncore.stochastic.matched import by_degree
        return by_degree(self.T, self.sized(u, size), self.at) @ self.to_grid / self.q


def miss(L, flow, law, i, gen, turned, M: int = 1):
    """(what the velocity of the flow has too much, the velocity) [M · B, P, H · W] of the days ``i`` at times spread over the way, each day from ``M`` draws at the same time."""
    from ncore.stochastic.matched import between
    t, i = ((L.t.rand(1, generator=gen) + L.t.arange(len(i)) / len(i)) % 1.0).repeat(M), np.tile(i, M)
    known, size = L.panel(i)
    w, v = between(L.base(law(len(i)), size), (L.need(i) - known) / L.q, t)
    shown, fixed = L.shown(i)
    return flow(shown, L.maps(known), L.maps(size), L.maps(w), t, fixed, turned).flatten(2) - v, v


def missed(L, flow, law, i, gen, turned):
    """(square of what the velocity misses, square of the velocity) over the days ``i``, the rows and the sphere."""
    return [(d.square() @ L.area).mean() for d in miss(L, flow, law, i, gen, turned)]


def used(L, ck):
    """What is done to the draws of the flow ``ck`` before the core takes them on the days ``i``: a function (base, draw, i) → draw [B, P, H · W] in units of the rows."""
    import torch
    from ncore.stochastic.matched import by_degree
    back = torch.as_tensor(np.asarray(ck["law"]["back"])[:, L.deg]).float()
    more = lambda k, one: torch.as_tensor(ck[k] - one).float()  # noqa: E731

    def f(b, w, i=None):
        if "gain" in ck:
            w = w + (((w - b) @ L.to_modes) * back * more("gain", 1)[:, L.deg]) @ L.to_grid
        if "even" in ck:
            w = w + by_degree(more("even", np.eye(L.P)), (w @ L.to_modes) * back, L.at) @ L.to_grid
        if L.more is not None:
            w = w + ((w @ L.to_modes) * back * torch.as_tensor(L.more[i][..., L.deg] - 1)) @ L.to_grid
        return w

    return f


class DayEnds:
    """The states at the ends of the lessons' days as the board's networks are shown them, with what the flow makes of a day taken from it as the core takes it.
    ``ck``: a flow, whose "gain" and "even" are used; ``size`` [P, 1] and ``limit`` [P, H]: of the board's network, its units and the largest that it is shown."""

    def __init__(self, a, L, ck, size, limit):
        self.steps, self.used, self.limit = a.flow_steps, used(L, ck), L.t.as_tensor(np.asarray(limit)).float()
        self.unit = L.unit[0, :L.P] / L.t.as_tensor(np.asarray(size)).float().view(-1, 1)

    def state(self, L, i, made):
        """[B, P, H, W], from what is ``made`` where the days ``i`` arrive."""
        from ncore.stochastic.panel import within
        return within(L.maps((L.arrival(i) + made) * self.unit), self.limit)

    def drawn(self, L, flow, law, i, turned=None, M: int = 2):
        """``M`` states of each of the days ``i``, from draws that know nothing of one another."""
        (known, size), (shown, fixed), each = L.panel(i), L.shown(i), lambda v: L.t.cat([v] * M)
        b = L.base(law(M * len(i)), each(size))
        w = flow.carry(each(shown), each(L.maps(known)), each(L.maps(size)), L.maps(b), each(fixed), self.steps, turned).flatten(2)
        return [self.state(L, i, known + v) for v in self.used(b * L.q, w * L.q, np.tile(i, M)).chunk(M)]


class ByTheBoard(DayEnds):
    """What the board has to say to the flow (``day_reader.Topology``): the score of two draws of a day beside the state that nature had at its end, what they have more
    than it, and their storms. ``ck``: the flow that the fit begins with; ``topology``: one that knows the variances of nature already."""

    def __init__(self, a, L, ck, topology=None):
        from day_reader import Reader, Topology
        reader = Reader.of(file(a, "reader.pt", a.reader)) if topology is None else topology.reader
        reader.net.half = not a.full
        super().__init__(a, L, ck, reader.size, reader.limit)
        self.topology = topology
        if topology is None:
            self.topology, some = Topology(reader, L.days.lat), np.linspace(0, len(L) - 1, 256).astype(int)
            self.topology.fit((self.state(L, i, L.need(i)), L.shown(i)[1]) for i in np.array_split(some, 16))

    def __call__(self, L, flow, law, i, turned):
        return self.topology(*self.drawn(L, flow, law, i, turned), self.state(L, i, L.need(i)), L.shown(i)[1], turned)


def taught(a, ref, z):
    """The lessons of ``--units`` and of the unseen year, the days that are fitted, those held out at the end of every unit, and those of the year that are looked at."""
    L, new = Lessons(a, ref, a.units, z["known"], z), Lessons(a, ref, [str(a.year)], z["panel"], z, "use")
    held = np.concatenate([np.arange(e - a.hold, e) for e in np.asarray(L.X.at)[1:]])
    return L, new, np.setdiff1d(np.arange(len(L)), held), held, np.arange(0, len(new), 4)


def judged(L, flow, law, ix, board=None):
    """Of the days ix, with the same draws every time: the share of the velocity that is missed; with a ``board`` its score, what the excess of all days has in common
    with itself, the complete storms over nature's and that excess."""
    import torch
    s, more, gen, law.gen = np.zeros(5), 0.0, law.gen, torch.Generator().manual_seed(7)
    law.fill()
    with torch.no_grad():
        for i in np.array_split(ix, -(-len(ix) // 32)):
            score, excess, storms = board(L, flow, law, i, False) if board else (0.0, 0.0, (0.0, 0.0))
            more = more + excess * len(i) / len(ix)
            s += np.array([float(v) for v in (*missed(L, flow, law, i, law.gen, None), score, *storms)]) * len(i)
    law.gen = gen
    return s[0] / s[1], s[2] / len(ix), float(board.topology.common(more, more)) if board else 0.0, s[3] / max(s[4], 1e-12), more


def fit(a):
    import torch
    from muon import steps
    from ncore.stochastic.matched import Matched
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    torch.manual_seed(a.seed)
    ref, z = du.common(a), torch.load(file(a, "law.pt"), map_location="cpu", weights_only=False)
    L, new, tr, held, te = taught(a, ref, z)
    gen, rng, part, asked = torch.Generator().manual_seed(a.seed), np.random.default_rng(a.seed), file(a, "matched.part"), {**vars(a), "days": len(tr)}
    law, flow = Law(z["creation"], L, gen, a.pool), Matched(*L.signs, a.width, a.blocks, a.drop)
    net, lr, board, had = flow.net, a.lr or 2e-3 * 64 / a.width, None, {}
    if a.begin:
        was = torch.load(file(a, "matched.pt", a.begin), map_location="cpu", weights_only=False)
        net.load_state_dict(was["state"])
        if a.reader:
            board, had = ByTheBoard(a, L, was), {k: was[k] for k in ("gain", "even") if k in was}
    opt = steps(net, a.steps, lr, a.decay, a.faster)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=a.epochs * -(-len(tr) // a.batch), pct_start=0.15)
    slow, first, best, state = {k: v.clone() for k, v in net.state_dict().items()}, 0, 1e9, None
    print(f"{len(tr)} days fitted, {len(held)} held out, {len(te)} of {a.year} read; {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights", flush=True)
    if os.path.exists(part):
        was = torch.load(part, map_location="cpu", weights_only=False)
        if was["asked"] == asked:
            net.load_state_dict(was["net"]), opt.load_state_dict(was["opt"]), sched.load_state_dict(was["sched"])
            slow, first, best, state, rng.bit_generator.state = (was[k] for k in ("slow", "epochs", "best", "state", "rng"))
            gen.set_state(was["gen"])
            torch.set_rng_state(was["drop"])
            print(f"  goes on after epoch {first}", flush=True)
    net.to(memory_format=torch.channels_last)
    net.half = not a.full

    def look():
        """``judged`` on days that are not learnt from, with the slow weights, which stand in for those of the steps so long."""
        fast = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(slow)
        net.eval()
        val = judged(L, flow, law, held, board), judged(new, flow, law, te, board)
        net.load_state_dict(fast)
        net.train()
        return val

    def by_board(val, *fitted):
        k = lambda n: ", ".join(f"{v[n]:.4f}" for v in val)  # noqa: E731
        return f"; the board's score: {', '.join([*(f'{v:.4f}' for v in fitted), k(1)])}; in excess on every day: {k(2)}; complete storms over nature's: {k(3)}" if board else ""
    t0, n = time.time(), first * -(-len(tr) // a.batch)
    if board and not first:
        val = look()
        print(f"  as it begins: missed on held-out days {val[0][0]:.4f}, {a.year} {val[1][0]:.4f}" + by_board(val) + f" ({time.time() - t0:.0f} s)", flush=True)
    for ep in range(first, a.epochs):
        law.fill()
        net.train()
        seen = np.zeros(3)
        perm = rng.permutation(tr)
        for j in range(0, len(perm), a.batch):
            i = perm[j:j + a.batch]
            opt.zero_grad()
            turned, score = bool(rng.integers(2)), 0.0
            miss, all_ = missed(L, flow, law, i, gen, turned)
            miss.backward()
            n += 1
            if board is not None:
                score = board(L, flow, law, i[:a.scored], turned)[0]
                (all_.detach() * a.weight * score).backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                opt.step()
                seen += np.array([miss.item(), all_.item(), float(score.detach()) if board else 0.0]) * len(i)
            sched.step()
            with torch.no_grad():
                for k, q in net.state_dict().items():
                    slow[k].lerp_(q, 1 - min(a.slow, n / (9 + n)))
            if a.verbose and j // a.batch % 50 == 0:
                print(f"    step {j // a.batch} of {-(-len(perm) // a.batch)}: missed {seen[0] / max(seen[1], 1e-9):.4f} ({time.time() - t0:.0f} s)", flush=True)
        val = look()
        now = val[0][0] + (a.weight * val[0][1] if board else 0.0)
        if now < best:
            best, state = now, {k: v.clone() for k, v in slow.items()}
        torch.save({"asked": asked, "net": net.state_dict(), "slow": slow, "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state, "gen": gen.get_state(), "drop": torch.get_rng_state(),
                    "best": best, "state": state, "epochs": ep + 1}, part + ".new")
        os.replace(part + ".new", part)
        print(f"  epoch {ep + 1}: of the velocity's square missed: fitted {seen[0] / seen[1]:.4f}, held-out days {val[0][0]:.4f}, {a.year} {val[1][0]:.4f} (1: the Gaussian law is all there is)"
              + by_board(val, seen[2] / len(perm)) + f" ({time.time() - t0:.0f} s)", flush=True)
        torch.save({"state": state, "width": a.width, "blocks": a.blocks, "signs": L.signs, "law": z, "years": sorted({L.days.dates[i].year for i in tr}), "unit": L.unit[0, :, 0],
                    "land": ref["st"]["land_sea_mask"], "height": ref["st"]["geopotential_at_surface"] / 9.81e3, **{k: ref[k] for k in ("keep", "rows", "lat", "lon", "xyz", "cells_to_grid")}, **had},
                   file(a, "matched.pt"))
    os.remove(part)


def meet(a):
    """The flow ``--begin``, changed so that its draws have as many pairs of every kind, of any two and of all five of a storm's and of its opposite's, in the tropics, where
    the storms go and at the poles, as nature. How many they have too much, D [48], the true word has told (``count`` of ``--begin``); the ``--reader`` tells how that goes
    with the weights, J, on ``--lessons`` days. Of all changes Δ with J Δ = − D this is one of those that change the velocities least: from the shortest one,
    − Jᵀ (J Jᵀ)⁻¹ D, ``--along`` steps of conjugate gradients within J Δ = const go down Δᵀ H Δ, by how much more of the velocity will be missed. The multipliers are the
    prices of a pair, which nobody has to learn.

    ``--best``: a flow that has learnt from every day there is knows the most likely end of a day; what it lacks lies in how its draws differ. What the change of the
    velocity has in common in ``--noises`` draws of a day, which moves their mean, weighs so many times more in H than what it has not.

    ``--own``: as many constraints more for the days of the world's own forecasts. They have too much or too little of a pair (``count --own``) for two reasons, what the day
    has made of it and what the day before has left to it. To end with nature's number a day that inherits the share ``--inherited`` has to give the other part of what lacks,
    counted from the flow that has made these forecasts: what ``--begin`` makes less than that one comes on top.

    J and the steps are written down (NAME.J.going.pt, NAME.along.going.pt): the same command goes on with them after an interruption. ``--kept``: what a step needs of
    the lessons, 44 MB for a draw, stays in memory for so many parts of them and is made anew for the others, which takes longer and gives the same."""
    import torch
    from ncore.stochastic.matched import Matched
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, was = du.common(a), torch.load(file(a, "matched.pt", a.begin), map_location="cpu", weights_only=False)
    z, gen, t0 = was["law"], torch.Generator().manual_seed(a.seed), time.time()
    L, new, tr, held, te = taught(a, ref, z)
    law, flow, some = Law(z["creation"], L, gen, a.pool), Matched(*L.signs, was["width"], was["blocks"]), np.random.default_rng(a.seed).permutation(tr)
    law.fill()
    flow.net.load_state_dict(was["state"])
    flow.net.half = not a.full
    flow.net.to(memory_format=torch.channels_last)
    flow.eval()
    board, q, cut = ByTheBoard(a, L, was), list(flow.net.parameters()), lambda ix: np.array_split(ix, -(-len(ix) // a.scored))
    sides = [(L, board, cut(some[:a.lessons]), torch.load(file(a, "count.pt", a.begin), weights_only=False)["more"])]
    if a.own:
        O = Lessons(a, ref, a.own, "core", z, "use")
        lacks = torch.load(file(a, "own.pt", a.begin), weights_only=False)
        more = lacks["more"] * (1 - a.inherited) + lacks["apart"]
        sides.append((O, ByTheBoard(a, O, was, board.topology), cut(np.random.default_rng(a.seed + 1).permutation(len(O))[:a.lessons]), more))
    flat = lambda y, by, v=None, **kw: torch.cat([g.flatten() for g in torch.autograd.grad(y, by, v, **kw)])  # noqa: E731
    groups = lambda excess: (board.topology.groups @ excess).flatten()  # noqa: E731

    def look(name):
        val = judged(L, flow, law, some[::a.counted], board), judged(L, flow, law, held, board), judged(new, flow, law, te, board)
        k = lambda n: ", ".join(f"{v[n]:.4f}" for v in val)  # noqa: E731
        print(f"{name}: on counted days, held-out days, {a.year}: in excess on every day {k(2)}; complete storms over nature's {k(3)}; the board's score {k(1)}; missed of the "
              f"velocity {k(0)} ({time.time() - t0:.0f} s)", flush=True)
    going, tag = [file(a, f"{k}.going.pt") for k in ("J", "along")], str(sorted((k, str(v)) for k, v in vars(a).items() if k != "kept"))
    been = [z for z in (torch.load(f, weights_only=False) if os.path.exists(f) else {} for f in going) if z.get("tag") == tag]  # of a run that was interrupted

    def note(f, **what):
        torch.save({"tag": tag, **what}, f + ".tmp")
        os.replace(f + ".tmp", f)
    D, J = torch.cat([groups(more / board.topology.daily) for *_, more in sides]), []
    if been:
        J, law.pool = been[0].pop("J"), been[0]["pool"]
        gen.set_state(been[0]["gen"])
        print(f"goes on with {len(J)} of {len(sides)} parts of J and {been[1]['n'] if len(been) > 1 else 0} of {a.along} steps", flush=True)
    else:
        look("as it is")
    for days, told, parts, _ in sides[len(J):]:
        J.append(sum(torch.stack([flat(v, q, retain_graph=True) for v in groups(told(days, flow, law, i, bool(n % 2))[1])]) / len(parts) for n, i in enumerate(parts)))
        note(going[0], J=J, pool=law.pool, gen=gen.get_state())
    J = torch.cat(J)
    K = (J @ J.T).double()
    solve = lambda v, r: J.T @ torch.linalg.solve(K + r * K.diagonal().mean() * torch.eye(len(K)), v.double()).float()  # noqa: E731
    flow.net.half, ways, size = False, [], 0.0

    def way(days, i, turned):
        """What goes from a change of the weights to that of the velocity of the days ``i``, and back, and that velocity."""
        d, v = miss(days, flow, law, i, gen, turned, a.noises)
        u = torch.zeros_like(d, requires_grad=True)
        return d, u, torch.autograd.grad(d, q, u, create_graph=True), v

    def again(at, *lesson):
        """The same with the draws that the generator made when it stood ``at``."""
        now = gen.get_state()
        gen.set_state(at)
        w = way(*lesson)
        gen.set_state(now)
        return w
    for days, _, parts, _ in sides:
        for n, i in enumerate(parts):
            at, lesson = gen.get_state(), (days, i[::a.sparse], bool(n % 2))
            w = way(*lesson)
            size = size + (w[-1].square() @ L.area).mean()
            ways.append(functools.partial(again, at, *lesson) if a.kept is not None and len(ways) >= a.kept else lambda w=w: w)

    def change(p):
        """By the parts of the lessons what the velocity misses, and what the change ``p`` of the weights does to it [noises, days, P, H · W]."""
        p = [v.view(w.shape) for v, w in zip(p.split([w.numel() for w in q]), q)]
        for w in ways:
            d, u, g, _ = w()
            yield d, torch.autograd.grad(g, u, p, retain_graph=True)[0].unflatten(0, (a.noises, -1))

    def H(p):
        back = ((d, (dv + a.best * dv.mean(0)).flatten(0, 1)) for d, dv in change(p))
        return sum(flat(d, q, dv * L.area / (len(d) * L.P * size), retain_graph=True) for d, dv in back)

    def alike(p):
        """The share of that change that the draws of a day have in common."""
        both = np.sum([[float((x.square() @ L.area).mean()) for x in (dv.mean(0), dv)] for _, dv in change(p)], 0)
        return both[0] / both[1]
    step, inside = -solve(D, a.ridge), lambda v: v - solve(J @ v, 1e-6)
    if len(been) > 1:
        step, h, r, p, told = (been[1][k] for k in ("step", "h", "r", "p", "told"))
    else:
        h = H(step)
        r, told = -inside(h), [(float(step.norm()), float(step @ h))]
        p = r
    for n in range(len(told), a.along + 1):
        hp = H(p)
        by, rr = (r @ r) / (p @ hp), r @ r
        step, h, r = step + by * p, h + by * hp, r - by * inside(hp)
        p = r + (r @ r) / rr * p
        told.append((float(step.norm()), float(step @ h)))
        note(going[1], step=step, h=h, r=r, p=p, told=told, n=n)
    print("length of the change and the share of the velocity that it moves by: " + ", ".join(f"{x:.4f} {1e4 * y:.2f}e-4" for x, y in told) + f" ({time.time() - t0:.0f} s)", flush=True)
    if a.noises > 1:
        print(f"of the change of the velocity the {a.noises} draws of a day have in common {alike(-solve(D, a.ridge)):.3f} at first, {alike(step):.3f} at last", flush=True)
    with torch.no_grad():
        for w, m in zip(q, step.split([w.numel() for w in q])):
            w += m.view(w.shape)
    flow.net.half = not a.full
    torch.save({**was, "state": {k: v.detach().clone().contiguous() for k, v in flow.net.state_dict().items()}}, file(a, "matched.pt"))
    if not os.path.exists(file(a, "law.pt")):
        torch.save(z, file(a, "law.pt"))
    for f in filter(os.path.exists, going[::-1]):
        os.remove(f)
    look("changed")


@still
def own(a):
    """Days of the world's own forecasts as lessons without an answer: the forecasts that ``--world`` makes of ``--members`` members and ``--days`` days from every
    ``--every``-th day of ``--years``; of their days from the ``--first`` on (0: the day that sets out from an analysis) what the flow has been shown, what the panel has
    said to it as the answers of a panel "core", as the need all that the day has been given, and how much more the core has made of its draws. Kept as a unit ``--into``.
    Started again after an interruption it goes on after the last ``--batch`` of starts that is there."""
    import torch
    import day_offset as do
    from ito_exchange import states_of
    out, starts, t0 = os.path.join(ROOT, a.units_dir, a.into), do.starts(a), time.time()
    os.makedirs(out, exist_ok=True)
    part, per_start = os.path.join(out, "part.npz"), a.members * (a.days - a.first)
    T, told, keep = len(starts) * per_start, {"dates": [], "lead": [], "start": []}, {}
    if os.path.exists(part):
        z = np.load(part)
        told, level = {k: z[k].tolist() for k in told}, z["level"]
        keep = {k: np.load(os.path.join(out, f"{k}.npy"), mmap_mode="r+") for k in ("X", "target", "core.known", "core.size")}
        print(f"goes on after {len(told['lead'])} of {T} days", flush=True)
    for m, some, k in do.forecasts(a, starts[len(told["lead"]) // per_start:], os.path.join(out, "world.arg")):
        if k < a.first:
            continue
        flow, op, n = m.operator.matched, m.operator, len(told["lead"])
        shown, known, size = flow.saw
        P, W = flow.P, flow.to_grid.shape[1]
        if not keep:
            new = lambda name, kind, *shape: np.lib.format.open_memmap(os.path.join(out, f"{name}.npy"), "w+", kind, (T, *shape))  # noqa: E731
            keep = {"X": new("X", np.float16, *shown.shape[1:]), "target": new("target", np.float16, P, W), "core.known": new("core.known", np.int8, P, W), "core.size": new("core.size", np.uint8, P, W)}
            each = [int((np.asarray(op.deg) < d).sum()) for d in range(int(np.asarray(op.deg).max()) + 1)]  # one mode of every degree
            level = np.ones((1, P, len(each)), np.float32) if op.level is None else (op.level[:, :P] / op.level[0, :P])[..., each].numpy()
        given = (torch.from_numpy(states_of(m)[:, 1]).to(flow.fwd) - m.arrival.to(flow.fwd) @ flow.fwd) @ flow.from_modes / flow.unit[:, :P]
        for name, v in zip(keep, (shown, given, *coded(known, size))):
            keep[name][n:n + len(v)] = v.numpy()
        told["dates"] += [(d + dt.timedelta(days=k)).isoformat() for d in some for _ in range(a.members)]
        told["lead"] += [k] * len(shown)
        told["start"] += [d.isoformat() for d in some for _ in range(a.members)]
        if k == a.days - 1:
            for v in keep.values():
                v.flush()
            np.savez(part + ".tmp.npz", level=level, **told)
            os.replace(part + ".tmp.npz", part)
            print(f"{len(told['lead'])} of {T} days ({time.time() - t0:.0f} s)", flush=True)
    os.replace(part, os.path.join(out, "days.npz"))


@still
def states(a):
    """Keeps the state that one draw of the flow ``--name`` makes of every day of the ``--units``, and of some of the unseen year, for a reader of the board that is to
    know such states too (``day_reader.py --also``)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0, ref, ck = time.time(), du.common(a), torch.load(file(a, "matched.pt"), map_location="cpu", weights_only=False)
    board, z, gen = torch.load(file(a, "pt", a.board), map_location="cpu", weights_only=False), ck["law"], torch.Generator().manual_seed(a.seed)
    flow, out = flow_of(a, ck), []
    for units, panel, side, every in ((a.units, z["known"], "lessons", 1), ([str(a.year)], z["panel"], "use", a.every_unseen)):
        L = Lessons(a, ref, units, panel, z, side)
        ends, law, days = DayEnds(a, L, ck, board["size"], board["limit"]), Law(z["creation"], L, gen, a.pool), np.arange(0, len(L), every)
        for n, i in enumerate(np.array_split(days, -(-len(days) // 32))):
            if n % 8 == 0:
                law.fill()
            out.append((ends.drawn(L, flow, law, i, M=1)[0].half().numpy(), L.shown(i)[1].half().numpy(), [L.days.dates[k].isoformat() for k in i]))
        print(f"{len(days)} days of {' '.join(units)} ({time.time() - t0:.0f} s)", flush=True)
    np.savez(a.keep, **{k: np.concatenate(v) for k, v in zip(("x", "fixed", "dates"), zip(*out))})


def maker(a):
    """The flow with which the world has made the days of its forecasts in the units ``--own``."""
    of = set()
    for u in a.own:
        with open(os.path.join(ROOT, a.units_dir, u, "world.arg")) as f:
            of.add(os.path.basename(json.loads(f.read().partition("=")[2])["operator"]["matched"]).partition(".")[0])
    if len(of) > 1:
        raise ValueError(f"{' '.join(a.own)} were made with {' and '.join(sorted(of))}: another flow is counted beside one of them")
    return of.pop()


@still
def count(a):
    """Of the states that ``states`` has kept in ``--keep``: how many complete storms (the five pairs of one, deeper than the second level, in a cell of 25-65°), any two
    of the five, and single pairs the network of the ``--board`` expects in them, over those in nature's states at the ends of the same days, with the error that
    blocks of ten days give. Nature's own number of storms on every fourth day of a year goes up and down by a twentieth: it takes the days of many years. What every
    zone has more of each than nature on the days of the ``--units`` is kept for ``meet``, and so is what nature has of each in the mean of the years at every season.
    With ``--own``: that of days of a world's own forecasts over nature's in their season, kept for ``meet`` too. What the world has made of these days is the work of its
    own flow; where ``--name`` is another one, it is also told what this one's draws of the same days have more than that one's."""
    import torch
    import day_word as dw
    from day_reader import ALL, LEVELS, Asked, Topology, odds
    from ncore.stochastic.refined import RefinedBoard
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, R, z = du.common(a), RefinedBoard(file(a, "pt", a.board)), torch.load(file(a, "law.pt"), map_location="cpu", weights_only=False)
    asked, T = Asked(R), Topology(None, ref["lat"])
    if a.own:
        L, n, normal = Lessons(a, ref, a.own, "core", z, "use"), 12 * len(LEVELS), torch.load(file(a, "count.pt"), weights_only=False)["normal"]
        parts, ends = np.array_split(np.arange(len(L)), -(-len(L) // 32)), DayEnds(a, L, {"law": z}, R.size, R.limit)
        found = lambda state: torch.cat([T.told(odds(R, asked(state(i), dw.season(L.days.doy[i])))).mean(-1) @ T.zones for i in parts])  # noqa: E731

        def drawn_by(name):
            ck = torch.load(file(a, "matched.pt", name), map_location="cpu", weights_only=False)
            flow, law, ends = flow_of(a, ck), Law(z["creation"], L, torch.Generator().manual_seed(a.seed), a.pool), DayEnds(a, L, ck, R.size, R.limit)
            law.fill()
            return found(lambda i: ends.drawn(L, flow, law, i, M=1)[0])
        f = found(lambda i: ends.state(L, i, L.need(i))) - torch.einsum("ts,sfz->tfz", torch.as_tensor(dw.season(L.days.doy)).float(), normal)
        by, apart = maker(a), torch.zeros_like(f)
        if by != a.name:
            apart = drawn_by(a.name) - drawn_by(by)
        torch.save({"more": f.mean(0), "apart": apart.mean(0), "maker": by, "days": len(f)}, file(a, "own.pt"))
        usual = torch.einsum("ts,sfz->fz", torch.as_tensor(dw.season(L.days.doy)).float(), normal)[:, 1] / len(f)
        kinds = {"complete storms": slice(ALL, ALL + 1), "two of a storm's": slice(n, n + 10), "single pairs": slice(0, n)}
        for lead in np.unique(L.kept["lead"]):
            print(f"level {lead}: " + ", ".join(f"{k} {1 + float(f[L.kept['lead'] == lead][:, v, 1].mean() / usual[v].mean()):.3f}" for k, v in kinds.items()) + " of the season's", flush=True)
        if by != a.name:
            print(f"{a.name} beside {by}, which has made these days: " + ", ".join(f"{k} {float(apart[:, v, 1].mean() / usual[v].mean()):+.3f}" for k, v in kinds.items()), flush=True)
        return
    kept = np.load(a.keep)
    x, at = kept["x"], {str(d): k for k, d in enumerate(kept["dates"])}
    band = torch.as_tensor(np.cos(np.deg2rad(ref["lat"])) * ((np.abs(ref["lat"]) >= 25) & (np.abs(ref["lat"]) < 65))).float()
    for units, panel, side in ((a.units, z["known"], "lessons"), ([str(a.year)], z["panel"], "use")):
        L, f, n = Lessons(a, ref, units, panel, z, side), [], 12 * len(LEVELS)
        ends, dates = DayEnds(a, L, {"law": z}, R.size, R.limit), [d.isoformat() for d in L.days.dates]
        days = np.array([i for i, d in enumerate(dates) if d in at])
        if not len(days):
            continue
        for i in np.array_split(days, -(-len(days) // 32)):
            S = dw.season(L.days.doy[i])
            two = torch.from_numpy(x[[at[dates[k]] for k in i]].astype(np.float32)), ends.state(L, i, L.need(i))
            f.append(torch.stack([T.told(odds(R, asked(v, S))).mean(-1) for v in two]))
        f = torch.cat(f, 1)
        if side == "lessons":
            S = torch.as_tensor(dw.season(L.days.doy[days])).double()
            normal = torch.linalg.lstsq(S, (f[1] @ T.zones).double().flatten(1)).solution.view(3, -1, 3).float()
            torch.save({"more": (f[0] - f[1]).mean(0) @ T.zones, "days": len(days), "normal": normal}, file(a, "count.pt"))
        f = f @ band
        one, true = torch.stack([f[..., ALL], f[..., n:n + 10].mean(-1), f[..., :n].mean(-1)], -1)[:, :len(days) // 10 * 10].unflatten(1, (-1, 10)).mean(2).numpy()
        r = one.mean(0) / true.mean(0)
        e = (one - r * true).std(0, ddof=1) / len(one) ** 0.5 / true.mean(0)
        print(f"{len(days)} days of {' '.join(units)}, drawn over nature's: " + ", ".join(f"{k} {v:.3f} ± {w:.3f}" for k, v, w in zip(("complete storms", "two of a storm's", "single pairs"), r, e)), flush=True)


def drawn(a, ref, ck):
    """(the lessons of the unseen year, draws(i, M)): of the days i M draws each of the law's base and of the flow, [B, M, P, H · W] in units of the rows; the draws of
    a day have the sum 0 at the start, like the members of a forecast."""
    import torch
    L, flow = Lessons(a, ref, [str(a.year)], ck["law"]["panel"], ck["law"], "use"), flow_of(a, ck)
    law, taken = Law(ck["law"]["creation"], L, torch.Generator().manual_seed(a.seed)), used(L, ck)

    def draws(i, M):
        known, size = L.panel(i)
        maps, fixed = L.shown(i)
        u = law.draw(len(i) * M, L.P).view(len(i), M, L.P, -1)
        u = (u - u.mean(1, keepdim=True)) * (M / (M - 1)) ** 0.5
        each = lambda v: v.repeat_interleave(M, 0)  # noqa: E731
        b = L.base(u.flatten(0, 1), each(size))
        w = flow.draw(each(maps), each(L.maps(known)), each(L.maps(size)), L.maps(b), each(fixed), a.flow_steps).flatten(2) * L.q
        b = b * L.q
        return [v.view(len(i), M, L.P, -1) for v in (b, taken(b, w, np.repeat(i, M)))]

    return L, draws


def right(rest, mean, deg, rows):
    """[P, N + 1] what of ``mean`` [B, P, M], the mean of the draws, is right about ``rest``: the regression of one on the other, for all rows of a kind and the degrees
    around each."""
    a, b = (np.stack([np.bincount(deg, v) for v in (x * mean).double().sum(0).numpy()]) for x in (rest, mean))
    n, g = np.arange(a.shape[1]), np.zeros(a.shape)
    near = ((n[:, None] >= n / 1.25 - 1) & (n[:, None] <= n * 1.25 + 1) & (n[:, None] > 0)).astype(float)
    for r0, r1 in rows.values():
        g[r0:r1] = np.clip((a[r0:r1].sum(0) @ near) / np.maximum(b[r0:r1].sum(0) @ near, 1e-30), 0, 2)
    return g * (n > 0)


@still
def even(a):
    """"gain" and "even" in the flow's file: how much of the motion of the draws is right, by the mean of the draws of a day, and the map by degree from the
    covariances that they have then to those of what is left. All is seen through the grid."""
    import torch
    from ncore.stochastic.matched import carried
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0, ref, f = time.time(), du.common(a), file(a, "matched.pt")
    ck = {k: v for k, v in torch.load(f, map_location="cpu", weights_only=False).items() if k not in ("gain", "even")}
    L, draws = drawn(a, ref, ck)
    days, seen = np.arange(2, len(L), a.every_unseen), []
    for i in np.array_split(days, -(-len(days) // 16)):
        b, w = draws(i, a.members)
        seen.append([v @ L.to_modes for v in (L.need(i) - L.panel(i)[0], w, w - b)])
    rest, w, moved = (torch.cat(v) for v in zip(*seen))
    back = torch.as_tensor(np.asarray(ck["law"]["back"])[:, L.deg]).float()
    ck["gain"] = right(rest, moved.mean(1), L.deg, ref["rows"])
    w = w + (moved * back * torch.as_tensor(ck["gain"] - 1).float()[:, L.deg]) @ (L.to_grid @ L.to_modes)
    was, to = L.second(w.flatten(0, 1)) / (len(days) * a.members * np.bincount(L.deg)[:, None, None]), ck["law"]["use"]["E"]
    ck["even"] = carried(was, to)
    torch.save(ck, f + ".new")
    os.replace(f + ".new", f)
    n, size, lay = np.bincount(L.deg)[1:, None], lambda C: np.einsum("nrr->nr", C)[1:], ref["rows"].items()
    at = [k for k in (1, 2, 4, 7, 10, 15, 20, 25) if k < len(was)]
    print(f"of the motion right, degrees {' '.join(map(str, at))}: " + "  ".join(f"{k} " + " ".join(f"{ck['gain'][r0, d]:.2f}" for d in at) for k, (r0, _) in lay))
    print("size of the draws over that of what is left before the map: " + "  ".join(f"{k} {np.sqrt((n * size(was))[:, r0:r1].sum() / (n * size(to))[:, r0:r1].sum()):.3f}" for k, (r0, r1) in lay) +
          f" ({len(days)} days, {time.time() - t0:.0f} s)", flush=True)


@still
def tell(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0, ref, ck = time.time(), du.common(a), torch.load(file(a, "matched.pt"), map_location="cpu", weights_only=False)
    L, draws = drawn(a, ref, ck)
    days, area, deg, M = np.arange(2, len(L), a.every_unseen), L.area, torch.as_tensor(L.deg), a.members
    out = {k: [] for k in ("known", "rest", "law", "flow")}
    for i in np.array_split(days, -(-len(days) // 16)):
        known = L.panel(i)[0]
        for k, v in zip(out, (known, L.need(i) - known, *draws(i, M))):
            out[k].append(v.half())
    out = {k: torch.cat(v).float() for k, v in out.items()}
    print(f"{len(days)} days of {a.year}, {M} draws of each ({time.time() - t0:.0f} s)")
    lev = list(ref["levels"])
    shown = {f"{k}{p}": r0 + lev.index(p) for k, (r0, _) in ref["rows"].items() if k != "lnps" for p in ((700,) if k == "q" else (250, 500, 850)) if p in lev} | {"lnps": ref["rows"]["lnps"][0]}

    def bands(x):
        c = (x.flatten(0, -3) @ L.to_modes).square()
        return np.array([[float(c[:, r][..., (deg >= lo) & (deg <= hi)].sum(-1).mean()) for lo, hi in BANDS] for r in shown.values()])

    size = bands(out["rest"])
    for k in ("law", "flow"):
        d = out[k]
        mean, near = d.mean(1), (d - out["rest"][:, None]).abs().mean(1)
        far = (d[:, :, None] - d[:, None]).abs().sum((1, 2)) / (2 * M * M)
        crps, err = ((near - far) @ area).mean(0), bands(out["rest"] - mean) / size
        print(f"{k:5s}: size over the rest's by row and degrees {' '.join(f'{lo}-{hi}' for lo, hi in BANDS)}: " + "  ".join(f"{n} " + " ".join(f"{v:.2f}" for v in q) for n, q in zip(shown, bands(d) / size)))
        print("       the rest with the mean of the draws taken off, over it: " + "  ".join(f"{n} " + " ".join(f"{v:.3f}" for v in q) for n, q in zip(shown, err)))
        print("       CRPS (own number of members): " + "  ".join(f"{n} {float(crps[r]):.4f}" for n, r in shown.items()), flush=True)
    if a.keep:
        np.savez(a.keep, ix=days, **{k: v.half().numpy() for k, v in out.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["answers", "law", "fit", "meet", "even", "tell", "states", "count", "own"])
    ap.add_argument("--name", help="runs/topo/day_operator/<name>.law.pt and .matched.pt")
    ap.add_argument("--units", nargs="+", default=[])
    ap.add_argument("--units-dir", default="runs/topo/units")
    ap.add_argument("--out-dir", default="runs/topo/day_end")
    ap.add_argument("--panel", default="e6c", help="answers: the panel that is asked; law: the one that the forecasts use")
    ap.add_argument("--known", default="e5c", help="law: the panel whose answers are the lessons")
    ap.add_argument("--creation", default="b6")
    ap.add_argument("--some", type=int, default=1600, help="law: the most days of the units that are read, spread over all of them")
    ap.add_argument("--year", type=int, default=2017, help="the year that no panel has seen")
    ap.add_argument("--every-unseen", type=int, default=4, help="even, tell: every so many days of the unseen year")
    ap.add_argument("--hold", type=int, default=45, help="fit: the last days of every unit are held out")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--begin", help="fit, meet: goes on from the weights of this matched creation")
    ap.add_argument("--reader", help="fit: the board's score of the draws (day_reader.py) is learnt from too; goes on from --begin, whose gain and even it keeps")
    ap.add_argument("--weight", type=float, default=0.05, help="fit: of that score beside the share of the velocity that is missed")
    ap.add_argument("--counted", type=int, default=8, help="meet: the reader is asked on every so many days of the lessons before and after")
    ap.add_argument("--lessons", type=int, default=64, help="meet: days on which it is read how the excesses and the velocities go with the weights")
    ap.add_argument("--ridge", type=float, default=0.02, help="meet: of the mean square of a gradient; what holds the prices back where the gradients say little")
    ap.add_argument("--along", type=int, default=30, help="meet: steps from the smallest change of the weights to the smallest of the velocities")
    ap.add_argument("--noises", type=int, default=1, help="meet: draws of a day from which it is told what of a change of the velocity moves their mean")
    ap.add_argument("--best", type=float, default=0.0, help="meet: how many times more that part weighs")
    ap.add_argument("--sparse", type=int, default=1, help="meet: every so many of the lessons' days tell how a velocity changes")
    ap.add_argument("--kept", type=int, default=None, help="meet: so many parts (of --scored days) of these lessons stay in memory, the others are made anew at every step (all)")
    ap.add_argument("--scored", type=int, default=4, help="fit: so many days of every batch are drawn and scored")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, help="the largest step (default 2e-3 · 64 / width)")
    ap.add_argument("--decay", type=float, default=0.01)
    ap.add_argument("--steps", choices=["adamw", "muon"], default="muon")
    ap.add_argument("--faster", type=float, default=1.0)
    ap.add_argument("--slow", type=float, default=0.998, help="fit: the weights that are kept follow those of the steps so slowly")
    ap.add_argument("--full", action="store_true", help="single instead of half precision")
    ap.add_argument("--pool", type=int, default=256, help="fit: draws of the law made anew every epoch, two of which are mixed for a lesson")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--members", type=int, default=4, help="even, tell: draws of a day")
    ap.add_argument("--flow-steps", type=int, default=4)
    ap.add_argument("--keep", help="tell: keeps known, rest and draws of the day's end in this file; states: keeps them there; count: reads them")
    ap.add_argument("--board", default="w1d", help="states, count: the board whose network is asked about them")
    ap.add_argument("--own", nargs="+", help="count, meet: the units of days of the world's own forecasts")
    ap.add_argument("--inherited", type=float, default=0.66, help="meet: the share of a day's excess that is left at the end of the next")
    ap.add_argument("--world", help="own: the world's file of arguments")
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--years", type=int, nargs="+", default=None, help="own: the forecasts begin in these years,")
    ap.add_argument("--every", type=int, default=61, help="own: on every so manieth day,")
    ap.add_argument("--days", type=int, default=10, help="own: go on so long,")
    ap.add_argument("--first", type=int, default=2, help="own: and are kept from this day on")
    ap.add_argument("--into", help="own: the new unit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"answers": answers, "law": law, "fit": fit, "even": even, "tell": tell, "states": states, "count": count, "own": own, "meet": meet}[a.mode](a)


if __name__ == "__main__":
    main()
