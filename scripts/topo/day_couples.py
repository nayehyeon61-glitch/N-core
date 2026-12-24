"""Learn what the pairs of one board hold of each other (``bridge.Couples``, design.md §65.46 (4)) from the analyses' boards.

The law of a whole board is of an exponential family: φ is the likeliest for nature's boards where the boards drawn with it have the same sums
Σ (n_k(v) − q_k(v)) (n_l(u) − q_l(u)) over their couples. The boards that are drawn are those of the operator's own chain: stretches of days, every board from the one
that was drawn before it, led by what the analyses' coarse states say (``day_word.py``). In a single step from nature's boards a loss of one pair in a hundred is not
seen; over the two days that a pair lives it becomes one in five. After every two days φ moves toward nature's sums of the same days.

    python scripts/topo/day_couples.py --board w1 --name w1c
    python scripts/topo/day_couples.py --board w1 --begin w1c --levels 2 --name w1d     # the deeper ones hold each other by a law of their own
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_net as dn  # noqa: E402
from day_word import ROOT, Days  # noqa: E402
from ncore.stochastic.bridge import DEPTHS, Couples  # noqa: E402
from ncore.stochastic.refined import RefinedBoard  # noqa: E402

BLOCK = 8  # steps of six hours between two moves of φ
LEVELS = {1: Couples.DEEP, 2: ((4, 7),) * 6 + ((0, 4),) * 6}  # the vorticity's pairs from 0.8 and from 1.6 times the departure's rms, the temperature's from 0.3 and 0.8


def stretches(a, D, R, days, many):
    """``many`` stretches of ``a.days`` days, spread over ``days``: nature's boards at their start, and for every step the way that the word leads along (ln E), the wind, how
    likely a cell has a deep pair of each level [B, K L, H, W], and where nature has one."""
    one, n0 = dt.timedelta(days=1), R.word.classes.PARTS
    whole = [i for i in days if i + a.days <= len(D.dates) and D.dates[i + a.days - 1] == D.dates[i] + one * (a.days - 1) and (D.row[i: i + a.days] >= 0).all()]
    at = np.asarray(whole)[np.linspace(0, len(whole) - 1, many).astype(int)]
    q, dates = SimpleNamespace(board=a.boards), [D.dates[i] for i in at]
    first = torch.from_numpy(np.concatenate([dn.board_channels(q, dates, 0, ("high", "low")), dn.place_channels(q, dates, 0)], 1).astype(np.float32))
    was, steps = None, []
    for n in range(4 * a.days):
        i, h = at + n // 4, n % 4
        says = R.word(D.told(i, h))[:, :, n0:].permute(0, 1, 3, 4, 2)
        wind = torch.from_numpy(D.maps[h, i, -6:].astype(np.float32))
        steps.append((R.bridge.solve(says if was is None else was, says, wind).half(), wind, R.bridge.deep(says), R.bridge.couples.shown(D.held(i, h) - n0) > 0))
        was = says
    return first, steps


def along(R, first, steps, g):
    """Goes along the stretches, every board from its own one before: yields the pairs [B, K L, H, W] (True: a deep one of the level)."""
    K, z = R.K, first
    low = torch.ones(*first[:, :K].shape, R.word.classes.PARTS)
    for lnE, wind, q, _ in steps:
        z = R.bridge.step(R.motion.pairs(wind, z), lnE.float(), R.word.classes, low, g, q)
        yield R.bridge.couples.shown(torch.bucketize(z[:, :K].contiguous(), DEPTHS, right=True) - 1) > 0


def total(parts):
    return [sum(v) for v in zip(*parts)]


def left(nature, own):
    """The difference of the sums in units of what they vary by from draw to draw (1: only chance is left)."""
    return float(((nature[0] - own[0]).square() / (2 * nature[1]).clamp_min(1)).mean().sqrt())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="w1", help="the board that a word leads (day_word.py)")
    ap.add_argument("--begin", help="go on from the couples of this board")
    ap.add_argument("--levels", type=int, choices=sorted(LEVELS), default=1, help="how many levels of depth hold each other by laws of their own")
    ap.add_argument("--boards", default="runs/topo/board")
    ap.add_argument("--name", required=True)
    ap.add_argument("--year", type=int, default=2017, help="read, not learnt from")
    ap.add_argument("--dir", default="runs/topo/day_operator")
    ap.add_argument("--days", type=int, default=10, help="the length of a stretch; its first two days are not counted")
    ap.add_argument("--stretches", type=int, default=12)
    ap.add_argument("--turns", type=int, default=5, help="how often φ is moved along all stretches; the mean of the later half of the ways is kept")
    ap.add_argument("--step", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0, file, g = time.time(), lambda n: os.path.join(ROOT, a.dir, f"{n}.pt"), torch.Generator().manual_seed(a.seed)
    ck, R = torch.load(file(a.board), map_location="cpu", weights_only=False), RefinedBoard(file(a.board))
    D = Days(a, R, ck, R.word.classes)
    few = lambda s: " ".join(f"{float(sum(v[2][:, k].sum() for v in s) / sum(v[4][:, k].sum() for v in s)):+.3f}" for k in groups)  # noqa: E731

    def sums(couples, n, q):
        return [*couples.sums(n.float(), q), q.sum((0, 2, 3))[None]]

    with torch.no_grad():
        old = torch.load(file(a.begin), weights_only=False)["couples"] if a.begin else {}
        many = a.levels * R.K // len(old["phi"][0]) if old else 1  # a law of one level holds for both at first
        couples = Couples(np.asarray(ck["lat"]), R.word.kinds, levels=LEVELS[a.levels], **({"phi": np.tile(old["phi"], (1, many, many, 1, 1)), "theta": np.tile(old["theta"], (1, many, 1))} if old else {}))
        groups = [[k for k in range(R.K * n, R.K * n + R.K) if (k % R.K < 6) == first] for first in (True, False) for n in range(a.levels)]
        R.bridge.couples = couples  # q of a word is asked for the pairs that hold each other, not for all of them
        learn, unseen = stretches(a, D, R, D.train, a.stretches), stretches(a, D, R, D.test, max(1, a.stretches // 3))
        nature, there = ([sums(couples, n, s[2]) for n, s in ((s[3], s) for s in w[1])] for w in (learn, unseen))
        print(f"{a.stretches} stretches of {a.days} days led ({time.time() - t0:.0f} s)", flush=True)

        def read(w, nat):
            own = [sums(couples, n, s[2]) for n, s in zip(along(R, *w, g), w[1])][BLOCK:]
            return f"{left(total(nat[BLOCK:]), total(own)):.2f} times what chance does, deep pairs more than asked for (vorticity, temperature, level by level) {few(own)}, nature's {few(nat[BLOCK:])}"

        print(f"{a.year}, before: the sums differ from nature's by {read(unseen, there)}", flush=True)
        kept = []
        for turn in range(a.turns):
            seen = []
            for n, (has, s) in enumerate(zip(along(R, *learn, g), learn[1])):
                seen.append(sums(couples, has, s[2]))
                if n >= BLOCK and n % BLOCK == BLOCK - 1:
                    couples.toward(total(nature[n + 1 - BLOCK: n + 1]), total(seen[-BLOCK:]), a.step)
                    if turn >= a.turns // 2:
                        kept.append((couples.phi, couples.theta))
            print(f"turn {turn + 1}: {left(total(nature[BLOCK:]), total(seen[BLOCK:])):.2f}, deep pairs {few(seen[BLOCK:])} ({time.time() - t0:.0f} s)", flush=True)
        couples.phi, couples.theta = (torch.stack(v).mean(0) for v in zip(*kept))
        print(f"{a.year}, after: {read(unseen, there)} ({time.time() - t0:.0f} s)", flush=True)
    ck["couples"] = couples.state
    torch.save(ck, file(a.name))


if __name__ == "__main__":
    main()
