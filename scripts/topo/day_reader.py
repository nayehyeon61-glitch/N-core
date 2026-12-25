"""What the board has to say to the creation: a score of its draws by the topology of the states that they make (design.md §65.56).

The flow of the creation (``ncore/stochastic/matched.py``) learns its velocity by least squares, which tells it how far a draw is from right in the mean over the
globe. The five pairs that a storm holds in one cell fill a hundredth of that, and a day from the truth its draws have .85 of nature's number of them. The board sees them.

``Reader`` says how likely every cell of a state holds a pair of each kind that is deeper than each of ``LEVELS``. It learns it from what the board's own network
(``bridge.Word``) says of nature's states, but reads nothing than their rows, no pairs found in them, so it has a derivative. ``Topology`` scores two draws x₁, x₂ of
a day beside the state x that nature had:

    S = Σ_f ⟨(f(x₁) − f(x)) (f(x₂) − f(x))⟩ / var f,    f: each pair, two of a storm's, all five, in one cell, around it, in its belt.

For independent draws its mean is that of (E f(x₁) − f(x))², neither more nor less, so it is least when the draws make every pair and every storm as often, and
there, as nature does given all that is known (a kernel score; Pacchiardi et al. 2024, arXiv 2112.08217). The flow learns from it through its own steps
(``day_matched.py fit --reader``): that is how the board tells the operator of the creation what to make.

    python scripts/topo/day_reader.py --board w1d --name r1
    python scripts/topo/day_matched.py fit --units $U --name m3 --begin m2 --width 128 --reader r1 --epochs 2 --lr 2e-4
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
    ``had`` [K, L, H, 1]: ln p / (1 − p) of a day of which nothing is known."""

    def __init__(self, sign, kinds, had, width: int = 64, blocks: int = 1, drop: float = 0.0, state=None, size=None, limit=None):
        super().__init__()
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

    def __init__(self, reader, lat, days: int = 4):
        self.reader, self.days, c = reader, days, np.cos(np.deg2rad(np.asarray(lat, float)))
        self.south, self.area = torch.as_tensor(np.asarray(lat) < 0)[:, None], torch.as_tensor(c / c.sum()).float()
        single, two, five = 12 * len(LEVELS), 10, 2
        self.weight = torch.tensor([1 / single] * single + ([0.5 / two] * two + [0.5 / five] * five) * 2) / 3  # as much for the pairs by themselves as for two and for all five of a storm
        self.var = None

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
        """The variance of every f over the days and the cells of a latitude, from ``states``, an iterable of (x, fixed)."""
        n, one, two = 0, 0.0, 0.0
        for x, fixed in states:
            g = self.seen(x, fixed).double()
            n, one, two = n + len(g), one + g.mean(-1).sum(0), two + g.square().mean(-1).sum(0)
        v = ((two / n - (one / n).square()) @ self.area.double()).float()
        self.var = v.clamp_min(1e-6 * float(v.max()))

    def score(self, u, v):
        """S of the differences ``u``, ``v`` between the f of two draws and those of nature [B, 3, F, H, W]. A fourth size beside the three: the belts in the mean of
        ``days`` days, where the chance of a day counts for less and what the draws lack on every day for more."""
        few = min(self.days, len(u))
        together = lambda w: w[:len(w) // few * few, 2, :, :, 0].unflatten(0, (-1, few)).mean(1)  # noqa: E731
        parts = torch.cat([(u * v).mean((0, -1)), (few * together(u) * together(v)).mean(0, keepdim=True)])
        return ((parts @ self.area / self.var[[0, 1, 2, 2]]) @ self.weight).mean()

    def __call__(self, x1, x2, x, fixed, turned=None):
        """S, a fourth of it for each of the sizes, in units in which draws that know nothing and make nature's mean number have 1; and how many complete
        storms (all five, at the second level) a cell of the draws and one of nature has [2]."""
        a, b, o = self.seen(torch.cat([x1, x2, x]), fixed.repeat(3, 1, 1, 1), turned).chunk(3)
        storms = torch.stack([(0.5 * (a + b))[:, 0, ALL].mean((0, -1)) @ self.area, o[:, 0, ALL].mean((0, -1)) @ self.area]).detach()
        return self.score(a - o, b - o), storms


def main():
    import day_net as dn
    import day_word as dw
    from ncore.stochastic.refined import RefinedBoard
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="w1d", help="the board whose word it learns from")
    ap.add_argument("--boards", default="runs/topo/board")
    ap.add_argument("--name", required=True, help="runs/topo/day_operator/<name>.reader.pt")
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
    x, fixed, said = (np.empty((len(days), *s, *R.shape), t) for s, t in (((P,), np.float16), ((6,), np.float32), ((R.K, len(LEVELS)), np.uint8)))
    with torch.no_grad():  # what the word says of the ends of nature's days
        for n in np.array_split(np.arange(len(days)), -(-len(days) // 32)):
            c = D.told(days[n], h)
            p = R.word(c)[:, :, R.word.classes.PARTS:]
            x[n], fixed[n], said[n] = c[:, :P], c[:, -6:], (torch.stack([p[:, :, k:].sum(2) for k in LEVELS], 2) * 255).round().numpy()
    tr, te = np.arange(len(D.train)), np.arange(len(D.train), len(days))
    print(f"{len(tr)} days of {ck['train']} to learn from, {len(te)} of {a.year} to read ({time.time() - t0:.0f} s)", flush=True)
    kinds, sign = dn.mirror_of("pairs")[0], dn.mirror_of("arrival", P)[1]
    some = lambda i: (torch.from_numpy(x[i].astype(np.float32)), torch.from_numpy(fixed[i]), torch.from_numpy(said[i].astype(np.float32)) / 255)  # noqa: E731
    m = np.stack([said[n].astype(np.float64).mean((0, -1)) for n in np.array_split(tr, 32)]).mean(0) / 255
    m = (0.5 * (m + m[kinds][..., ::-1])).clip(1e-3, 1 - 1e-3)
    kept = {"sign": sign, "kinds": kinds, "had": np.log(m / (1 - m))[..., None], "width": a.width, "blocks": a.blocks, "size": np.asarray(ck["size"]), "limit": ck["limit"]}
    net, area = Reader(**kept, drop=a.drop), Topology(None, ck["lat"]).area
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
            T, left = Topology(net, ck["lat"]), []
            with torch.no_grad():
                for b in np.array_split(te, -(-len(te) // 32)):
                    y, s, p = some(b)
                    f, g = T.told(net(y, s)), T.told(p)
                    left.append(torch.stack([(f - g).square().mean((0, -1)), g.square().mean((0, -1)), g.mean((0, -1)), f.mean((0, -1))]) * len(b) / len(te))
            miss, two, one, mine = torch.stack(left).sum(0) @ T.area
            v, n = miss / (two - one.square()), len(LEVELS) * len(kinds)
            print(f"  epoch {ep + 1}: of what the word says of {a.year} it misses, in the variance: single pairs {float(v[:n].mean()):.3f}, two of a storm's {float(v[n:n + 10].mean()):.3f}, "
                  f"all five {float(v[ALL]):.3f}; its number of complete storms over the word's {float(mine[ALL] / one[ALL]):.3f} ({time.time() - t0:.0f} s)", flush=True)
    torch.save({**kept, "state": net.net.state_dict()}, file(f"{a.name}.reader.pt"))


if __name__ == "__main__":
    main()
