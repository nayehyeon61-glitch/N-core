"""What the board has to say to the creation: a score of its draws by the topology of the states that they make (design.md §65.56).

The flow of the creation (``ncore/stochastic/matched.py``) learns its velocity by least squares, which tells it how far a draw is from right in the mean over the
globe. The five pairs that a storm holds in one cell fill a hundredth of that, and a day from the truth its draws have .85 of nature's number of them. The board sees them.

``Reader`` says how likely every cell of a state holds a pair of each kind that is deeper than each of ``LEVELS``. It learns it from what the board's own network
(``bridge.Word``) says of nature's states, but reads nothing than their rows, no pairs found in them, so it has a derivative. ``Topology`` scores two draws x₁, x₂ of
a day beside the state x that nature had:

    S = Σ_f ⟨(f(x₁) − f(x)) (f(x₂) − f(x))⟩ / var f,    f: each pair, two of a storm's, all five, in one cell, around it, in its belt.

For independent draws its mean is that of (E f(x₁) − f(x))², neither more nor less, so it is least when the draws make every pair and every storm as often, and
there, as nature does given all that is known (a kernel score; Pacchiardi et al. 2024, arXiv 2112.08217). The flow learns from it through its own steps
(``day_matched.py fit --reader``): that is how the board tells the operator of the creation what to make. Most of S is what nobody can know a day ahead. What the
draws lack on every day is small beside it, so it is asked for by itself: every f has a price in the tropics, where the storms go and at the poles, which goes up by
its excess whenever that is counted, over many days of the fit, until there is none.

A reader that has only seen nature takes some of what the draws lack for nature's. So it has to learn from states that the draws have made too, and again when the
flow has learnt from it (``--also``, made by ``day_matched.py states``): the board's network is asked about them, with the pairs that it finds in them. What it still
says too much of them is measured zone by zone at the end (``wrong``) and taken from the excess.

    python scripts/topo/day_reader.py --board w1d --name r1
    python scripts/topo/day_matched.py fit --units $U --name m3 --begin m2 --width 128 --reader r1 --epochs 2 --lr 2e-4
    python scripts/topo/day_matched.py states --units u1 u2 --name m3 --keep m3.states.npz
    python scripts/topo/day_reader.py --board w1d --name r2 --begin r1 --also m3.states.npz --epochs 6 --lr 1e-3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402
from ncore.stochastic.panel import Mirror, UNet  # noqa: E402

ROOT = df.ROOT
LEVELS = (0, 4, 7)  # the classes of depth from which a pair counts: every one that is followed, those deeper than .8 and than 1.6 of the departure's rms
STORM = (2, 0, 4, 6, 9)  # on the northern half: the cyclonic vorticity at 500, 250 and 850 hPa, the warm lid at 250 hPa, the cold core at 500 hPa
SWAPPED = (1, 0, 3, 2, 5, 4, 6, 7, 8, 9, 10, 11)  # the vorticity's highs are cyclones in the north and its lows in the south
ALL = 12 * len(LEVELS) + 11  # where ``Topology.told`` has the five of a storm, all deeper than the second level


class Reader(torch.nn.Module):
    """``forward(x, fixed)`` → [B, K, L, H, W], how likely every cell holds a pair of each of the ``kinds`` deeper than each of the L levels, from the rows x [B, P, H, W]
    of a state (departures from the yearly cycle in the units of the board's network, ``into``) and the maps ``fixed`` [B, 6, H, W] of land, height, latitude, season.
    ``had`` [K, L, H, 1]: ln p / (1 − p) of a day of which nothing is known. ``wrong`` [F, 3]: how much more it says of the f of ``Topology`` in a zone of a drawn state
    than the board's network does, beyond what it says too much of nature's."""

    def __init__(self, sign, kinds, had, width: int = 64, blocks: int = 1, drop: float = 0.0, state=None, size=None, limit=None, wrong=None):
        super().__init__()
        self.wrong = 0.0 if wrong is None else torch.as_tensor(np.asarray(wrong, np.float32))
        self.kinds, self.had = torch.as_tensor(np.asarray(kinds)), torch.as_tensor(np.asarray(had, np.float32))
        self.size, self.limit = size, limit
        self.net, self.mirror = UNet(len(sign) + 6, self.had.shape[0] * self.had.shape[1], width, blocks, drop), Mirror(sign, np.ones(1))
        if state is not None:
            self.net.load_state_dict(state)
            self.eval().requires_grad_(False)

    def turned(self, v):
        return v[:, self.kinds].flip(-2)

    def ln(self, x, fixed, turned: bool = False):
        """ln p / (1 − p) as it is read in the world as it is, or in the mirrored one."""
        x = torch.cat([x, fixed], 1)
        y = self.net(self.mirror.into(x) if turned else x)
        y = y.view(len(x), *self.had.shape[:2], *y.shape[2:])
        return (self.turned(y) if turned else y) + self.had

    def forward(self, x, fixed, turned=None):
        if turned is None:
            return 0.5 * (self.ln(x, fixed).sigmoid() + self.ln(x, fixed, True).sigmoid())
        return self.ln(x, fixed, turned).sigmoid()

    @classmethod
    def of(cls, file):
        return cls(**torch.load(file, map_location="cpu", weights_only=False))


class Topology:
    """The score S of two draws by what the ``reader`` says of them. ``lat`` [H] in degrees; ``fit`` sets the variances of the f from states of nature. Every f has the
    same expectation in a perfect forecast as in nature, and a conditional one that no other forecast comes nearer to: S is proper for any weights."""

    def __init__(self, reader, lat):
        self.reader, c, far = reader, np.cos(np.deg2rad(np.asarray(lat, float))), np.abs(lat)
        zones = np.stack([c * v for v in (far < 25, (far >= 25) & (far < 65), far >= 65)], 1)
        self.zones, self.share = (torch.as_tensor(v).float() for v in (zones / zones.sum(0), zones.sum(0) / c.sum()))  # the tropics, where the storms go, the poles
        self.south, self.area = torch.as_tensor(np.asarray(lat) < 0)[:, None], torch.as_tensor(c / c.sum()).float()
        single, two, five = 12 * len(LEVELS), 10, 2
        self.wrong = getattr(reader, "wrong", 0.0)
        self.weight = torch.tensor([1 / single] * single + ([0.5 / two] * two + [0.5 / five] * five) * 2) / 3  # as much for the pairs by themselves as for two and for all five of a storm
        mean = lambda n: torch.full((1, n), 1 / n)  # noqa: E731
        self.groups = torch.block_diag(*[mean(len(LEVELS))] * 12, mean(two), mean(five), mean(two), mean(five))  # [16, F]: the pairs of a kind; of a storm any two, all five; of its opposite
        self.var = self.daily = None

    def told(self, p):
        """[B, F, H, W] of p [B, K, L, H, W]: every pair by itself; of the five of a storm, and of the five of its opposite, any two, and all, in one cell."""
        p, out = torch.where(self.south, p[:, SWAPPED], p), [p.flatten(1, 2)]
        for five in (STORM, tuple(k ^ 1 for k in STORM)):
            q = p[:, five]
            out.append(torch.stack([q[:, i, 1] * q[:, j, 1] for i in range(5) for j in range(i)] + [q[:, :, n].prod(1) for n in (0, 1)], 1))
        return torch.cat(out, 1)

    def seen(self, x, fixed, turned=None):
        """[B, 3, F, H, W]: the f of the states x in every cell, in the mean of the 3 × 5 cells around it, in that of its belt of three rows."""
        f = self.told(self.reader(x, fixed, turned))
        rows = lambda v: F.avg_pool2d(v, (3, 1), 1, (1, 0), count_include_pad=False)  # noqa: E731
        around = rows(F.avg_pool2d(torch.cat([f[..., -2:], f, f[..., :2]], -1), (1, 5), 1))
        return torch.stack([f, around, rows(f.mean(-1, keepdim=True)).expand_as(f)], 1)

    @torch.no_grad()
    def fit(self, states):
        """The variance of every f over the days and the cells of a latitude, and that of a zone's mean from day to day, from ``states``, an iterable of (x, fixed)."""
        n, one, two, days = 0, 0.0, 0.0, []
        for x, fixed in states:
            g = self.seen(x, fixed).double()
            n, one, two = n + len(g), one + g.mean(-1).sum(0), two + g.square().mean(-1).sum(0)
            days.append(self.zone(g[:, 0].float()))
        v = ((two / n - (one / n).square()) @ self.area.double()).float()
        self.var, d = v.clamp_min(1e-6 * float(v.max())), torch.cat(days).std(0)
        self.daily = d.clamp_min(1e-3 * float(d.max()))

    def score(self, u, v):
        """S of the differences ``u``, ``v`` between the f of two draws and those of nature [B, 3, F, H, W], a third of it for each of the sizes, in units in which
        draws that know nothing and make nature's mean number have 1."""
        return (((u * v).mean((0, -1)) @ self.area / self.var) @ self.weight).mean()

    def zone(self, f):
        """The mean [..., F, 3] of f [..., F, H, W] over each of the zones."""
        return f.mean(-1) @ self.zones

    def excess(self, u, v):
        """[F, 3]: how many more of every f the zones of the draws have than nature's in the mean of the days, over the spread of a zone from day to day."""
        return (self.zone(0.5 * (u + v)[:, 0]).mean(0) - self.wrong) / self.daily

    def common(self, one, other):
        """What two such excesses have in common over the f and the sphere. That of the mean of many days with itself is 0 once the draws make as many of every pair, and
        of every combination of a storm's, in every zone as nature: a constraint on the law of the draws (Smith et al. 2025, arXiv 2510.10020), whose dual, the price of
        a pair more, is the sum of the excesses that have been counted on the way there."""
        return (one * other @ self.share) @ self.weight

    def __call__(self, x1, x2, x, fixed, turned=None):
        """S; the excess of these days; and how many complete storms (all five, at the second level) a cell of the draws and one of nature has [2]. A field has the same
        pairs when all of it goes up or down, which the reader does not know: the draws are shown to it with nature's mean over the sphere."""
        x1, x2 = (v + ((x - v).mean(-1) @ self.area)[..., None, None] for v in (x1, x2))
        a, b, o = self.seen(torch.cat([x1, x2, x]), fixed.repeat(3, 1, 1, 1), turned).chunk(3)
        storms = torch.stack([(0.5 * (a + b))[:, 0, ALL].mean((0, -1)) @ self.area, o[:, 0, ALL].mean((0, -1)) @ self.area]).detach()
        if torch.is_tensor(self.wrong):
            storms[0] -= self.wrong[ALL] @ self.share
        return self.score(a - o, b - o), self.excess(a - o, b - o), storms


def odds(R, c):
    """[B, K, L, H, W]: how likely every cell holds a pair of each kind deeper than each of ``LEVELS``, by the network of the board ``R`` that is told ``c``."""
    p = R.word(c)[:, :, R.word.classes.PARTS:]
    return torch.stack([p[:, :, k:].sum(2) for k in LEVELS], 2)


class Asked:
    """What the board ``R`` tells its network of states x [B, P, H, W] that are known on the grid only, in units of their size: the pairs and the wind are found in
    them as in the core."""

    def __init__(self, R):
        G = R.to_grid.double()
        C = G @ G.T
        self.R, self.back = R, torch.linalg.solve(C + 1e-4 * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype), G).T.float()  # [H · W, M]

    def __call__(self, x, S, hour: int = 3):
        R, f = self.R, x.flatten(2) * self.R.size
        own = R.own((f[:, R.own_rows] * R.scale).view(len(x), -1, *R.shape))
        x = torch.cat([x, (own - R.own_mean) / R.own_sd], 1)
        return R.alone(x, R.motion.wind(f @ self.back, S, hour), S, hour)


def main():
    import datetime as dt
    import day_net as dn
    import day_word as dw
    from ncore.stochastic.refined import RefinedBoard
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="w1d", help="the board whose word it learns from")
    ap.add_argument("--boards", default="runs/topo/board")
    ap.add_argument("--name", required=True, help="runs/topo/day_operator/<name>.reader.pt")
    ap.add_argument("--also", nargs="*", default=[], help="states that a flow's draws have made (day_matched.py states), to learn from beside nature's; those of --year are read")
    ap.add_argument("--begin", help="goes on from the weights of this reader")
    ap.add_argument("--dir", default="runs/topo/day_operator")
    ap.add_argument("--year", type=int, default=2017, help="read, not learnt from")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    torch.manual_seed(a.seed)
    t0, h, file = time.time(), 3, lambda n: os.path.join(ROOT, a.dir, n)
    ck, R = torch.load(file(f"{a.board}.pt"), map_location="cpu", weights_only=False), RefinedBoard(file(f"{a.board}.pt"))
    P, D = len(ck["size"]), dw.Days(a, R, ck, R.word.classes)
    days = np.concatenate([D.train, D.test])
    drawn = [np.load(f) for f in a.also]
    N = np.cumsum([0, len(days)] + [len(f["dates"]) for f in drawn])
    x, fixed, said = (np.empty((N[-1], *s, *R.shape), t) for s, t in (((P,), np.float16), ((6,), np.float32), ((R.K, len(LEVELS)), np.uint8)))
    year, asked = np.empty(N[-1], int), Asked(R)

    def of(n, c):
        x[n], fixed[n], said[n] = c[:, :P], c[:, -6:], (odds(R, c) * 255).round().numpy()

    with torch.no_grad():  # what the word says of the ends of nature's days, and of those that draws have made
        for n in np.array_split(np.arange(len(days)), -(-len(days) // 32)):
            of(n, D.told(days[n], h))
        year[:len(days)] = D.year[days]
        for f, n0, n1 in zip(drawn, N[1:], N[2:]):
            y, date = f["x"], [dt.date.fromisoformat(str(d)) for d in f["dates"]]
            year[n0:n1], S = [d.year for d in date], dw.season([d.timetuple().tm_yday - 1 for d in date])
            for n in np.array_split(np.arange(n1 - n0), -(-(n1 - n0) // 32)):
                of(n0 + n, asked(torch.from_numpy(y[n].astype(np.float32)), S[n], h))
            print(f"  asked about {n1 - n0} states of {f.zip.filename} ({time.time() - t0:.0f} s)", flush=True)
    tr = np.where(year != a.year)[0]
    te = {f: np.arange(n0, n1)[year[n0:n1] == a.year] for f, n0, n1 in zip(["nature's days"] + a.also, N, N[1:])}
    print(f"{len(tr)} days of {ck['train']} to learn from, {', '.join(str(len(v)) for v in te.values())} of {a.year} to read ({time.time() - t0:.0f} s)", flush=True)
    kinds, sign = dn.mirror_of("pairs")[0], dn.mirror_of("arrival", P)[1]
    some = lambda i: (torch.from_numpy(x[i].astype(np.float32)), torch.from_numpy(fixed[i]), torch.from_numpy(said[i].astype(np.float32)) / 255)  # noqa: E731
    m = np.stack([said[n].astype(np.float64).mean((0, -1)) for n in np.array_split(tr, 32)]).mean(0) / 255
    m = (0.5 * (m + m[kinds][..., ::-1])).clip(1e-3, 1 - 1e-3)
    kept = {"sign": sign, "kinds": kinds, "had": np.log(m / (1 - m))[..., None], "width": a.width, "blocks": a.blocks, "size": np.asarray(ck["size"]), "limit": ck["limit"]}
    was = torch.load(file(f"{a.begin}.reader.pt"), map_location="cpu", weights_only=False) if a.begin else {}
    kept["had"] = was.get("had", kept["had"])
    net, area = Reader(**kept, drop=a.drop), Topology(None, ck["lat"]).area
    if was:
        net.net.load_state_dict(was["state"])
    net.net.half = True
    net.net.to(memory_format=torch.channels_last)
    opt, rng = torch.optim.AdamW(net.net.parameters(), a.lr, weight_decay=a.decay), np.random.default_rng(a.seed)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * -(-len(tr) // a.batch), pct_start=0.15)
    for ep in range(a.epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), -(-len(tr) // a.batch)):
            y, s, p = some(b)
            loss = (F.binary_cross_entropy_with_logits(net.ln(y, s, bool(rng.integers(2))), p, reduction="none").mean((0, 1, 2, -1)) @ area)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep % 3 == 2 or ep == a.epochs - 1:
            net.eval()
            T, n = Topology(net, ck["lat"]), len(LEVELS) * len(kinds)
            print(f"  epoch {ep + 1}: of what the word says it misses, in the variance (single pairs, two of a storm's, all five; its number of complete storms over the word's): ", end="")
            for f, ix in te.items():
                left = []
                with torch.no_grad():
                    for b in np.array_split(ix, -(-len(ix) // 32)):
                        y, s, p = some(b)
                        u, g = T.told(net(y, s)), T.told(p)
                        left.append(torch.stack([(u - g).square().mean((0, -1)), g.square().mean((0, -1)), g.mean((0, -1)), u.mean((0, -1))]) * len(b) / len(ix))
                miss, two, one, mine = torch.stack(left).sum(0) @ T.area
                v = miss / (two - one.square())
                print(f"{os.path.basename(f)} {float(v[:n].mean()):.3f} {float(v[n:n + 10].mean()):.3f} {float(v[ALL]):.3f}; {float(mine[ALL] / one[ALL]):.3f} | ", end="")
            print(f"({time.time() - t0:.0f} s)", flush=True)
    if drawn:
        net.eval()
        T, more = Topology(net, ck["lat"]), {}
        with torch.no_grad():
            for f, ix in {"nature": tr[tr < N[1]], "drawn": tr[tr >= N[1]], **{f"{a.year} {n}": ix for n, ix in enumerate(te.values())}}.items():
                more[f] = sum(T.zone(T.told(net(y, s)) - T.told(p)).sum(0) for y, s, p in map(some, np.array_split(ix, -(-len(ix) // 32)))) / len(ix)
        kept["wrong"] = (more["drawn"] - more["nature"]).numpy()
        seen, left = (float(v[ALL] @ T.share) for v in (more["drawn"] - more["nature"], more[f"{a.year} 1"] - more[f"{a.year} 0"]))
        print(f"  complete storms a cell of a drawn state beyond what the word says, and beyond nature's: {seen:.6f}; in {a.year} {left:.6f} ({time.time() - t0:.0f} s)", flush=True)
    torch.save({**kept, "state": net.net.state_dict()}, file(f"{a.name}.reader.pt"))


if __name__ == "__main__":
    main()
