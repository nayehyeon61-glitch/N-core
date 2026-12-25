"""Fit the network that says what an hour's coarse state alone tells of the refined board: how likely every cell holds a pair of each kind in each class of depth
(``bridge.Classes``). That is the open chain p_t = Σ p_t(v, e) [v, e] through which ``bridge.Bridge`` leads the board (design.md §65.46).

The network is told what those of the six-hour board are told of the state (``day_board.py``: its rows on the grid, the pairs they have as a smooth field, the
wind, the time of the day), and nothing of any board. The likelihood of nature's boards is its only measure. What it is told is made from the collection's rows
when it is asked for first, by the functions that the core uses; eight years need 5 GB of memory.

    python scripts/topo/day_word.py --board z7 --name w1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402
import day_net as dn  # noqa: E402
import muon  # noqa: E402
from ncore.stochastic.bridge import Classes  # noqa: E402
from ncore.stochastic.panel import season  # noqa: E402
from ncore.stochastic.refined import RefinedBoard, Word  # noqa: E402

ROOT = df.ROOT


class Days:
    """The days of the collection ``out`` at 0, 6, 12, 18 UTC: ``told(i, h)`` is what the word is told of the days i at the hour h, ``held(i, h)`` the classes of
    nature's cells."""

    def __init__(self, a, R: RefinedBoard, ck, classes: Classes):
        self.R, ps = R, df.parts(ck["collection"])
        done = [json.load(open(os.path.join(p, "state.json")))["done"] for p in ps]
        basis = [np.load(os.path.join(p, "basis.npz"), allow_pickle=True) for p in ps]
        if any(np.abs(b["inv"] - R.inv).max() > 1e-5 * np.abs(R.inv).max() for b in basis):
            raise ValueError("a part of the collection has other modes than the board")
        self.dates = [dt.date.fromisoformat(str(d)) for b, n in zip(basis, done) for d in b["dates"][:n]]
        self.parts = [[df.stored(p, n) for n in ("truth", "q_truth")] for p in ps]
        self.at, self.of = np.cumsum([0] + done), np.repeat(np.arange(len(ps)), done)
        self.year = np.array([d.year for d in self.dates])
        self.S = season([d.timetuple().tm_yday - 1 for d in self.dates])
        has = lambda d: os.path.exists(os.path.join(ROOT, a.boards, f"{d.year}.npy"))  # noqa: E731
        ok = np.array([has(d) and has(d + dt.timedelta(days=1)) for d in self.dates])
        self.train, self.test = np.where(ok & np.isin(self.year, ck["train"]))[0], np.where(ok & (self.year == a.year))[0]
        self.cycle = self._cycles(self.train)
        use = np.where(ok)[0]
        self.row = np.full(len(ok), -1)
        self.row[use] = np.arange(len(use))
        q, some, g = SimpleNamespace(board=a.boards), [self.dates[i] for i in use], torch.Generator().manual_seed(a.seed)
        self.own, self.e, self.z = [], [], []
        for h in range(4):
            with np.load(os.path.join(ROOT, ck["collection"], f"own_pairs_{h}.npz")) as f:
                if list(f["dates"]) != [d.isoformat() for d in some] or list(f["train"]) != list(ck["train"]):
                    raise ValueError("the coarse states' own pairs are those of other days")
                self.own.append(f["pairs"])
            e, z = np.empty((len(use), R.K, *R.shape), np.uint8), np.empty((len(self.test), R.K, *R.shape), np.float16)
            for n in np.array_split(np.arange(len(use)), -(-len(use) // 64)):
                e[n] = classes.of(torch.from_numpy(dn.board_channels(q, [some[i] for i in n], -6 * (h + 1), ("high", "low"))), g).numpy()
            if len(self.test):
                z[:] = dn.board_channels(q, [self.dates[i] for i in self.test], -6 * (h + 1), ("high", "low"))
            self.e.append(e)
            self.z.append(z)

        self.made = np.zeros((4, len(ok)), bool)
        self.maps = np.empty((4, len(ok), len(ck["size"]) + self.own[0].shape[1] + 6, *R.shape), np.float16)

    def rows(self, i, h):
        """[n, P, M]: the true states of the days ``i`` at the hour ``h``."""
        out = [np.empty((len(i), f.shape[2], f.shape[3]), np.float32) for f, _ in self.parts[0]]
        for k in np.unique(self.of[i]):
            m = np.where(self.of[i] == k)[0]
            for o, (f, unit) in zip(out, self.parts[k]):
                o[m] = f[i[m] - self.at[k], h] * np.float32(unit)
        return np.concatenate(out, 1)

    def _cycles(self, on):
        """[4, 3, P, M]: what of the states repeats every year, as ``day_frame.yearly`` finds it."""
        b, inner = [0.0] * 4, np.linalg.inv(self.S[on].T.astype(np.float64) @ self.S[on])
        for h in range(4):
            for i in np.array_split(on, -(-len(on) // 64)):
                x = self.rows(i, h)
                b[h] = b[h] + (self.S[i].T @ x.reshape(len(i), -1)).reshape(3, *x.shape[1:]).astype(np.float64)
        return np.stack([np.tensordot(inner, v, 1) for v in b]).astype(np.float32)

    def told(self, i, h):
        """All that the word is told of the days ``i`` at the hour ``h``. What takes long is made once and kept, 270 KB a time."""
        new = i[~self.made[h, i]]
        if len(new):
            x = torch.from_numpy(self.rows(new, h) - np.tensordot(self.S[new], self.cycle[h], 1))
            maps = self.R.maps(x, torch.from_numpy(self.own[h][self.row[new]].astype(np.float32)))
            self.maps[h, new], self.made[h, new] = torch.cat([maps, self.R.motion.wind(x, self.S[new], h)], 1).numpy(), True
        got = torch.from_numpy(self.maps[h, i].astype(np.float32))
        return self.R.alone(got[:, :-6], got[:, -6:], self.S[i], h)

    def held(self, i, h):
        return torch.from_numpy(self.e[h][self.row[i]].astype(np.int64))


def depths(a, D_train, ck, days: int = 1500):
    """[K, H, Q]: nature's ln(1 + depth) at the levels of ``ck`` of its distribution at every latitude, from the boards ``--boards`` of ``days`` of the years that
    are learnt from, at all four hours; a latitude has the pairs of the other half too, mirrored."""
    some = [D_train[i] for i in np.unique(np.linspace(0, len(D_train) - 1, days).astype(int))]
    z = np.concatenate([dn.board_channels(SimpleNamespace(board=a.boards), some, -6 * (h + 1), ("high", "low")).astype(np.float16) for h in range(4)])
    both = lambda k, y: np.concatenate([z[:, k, y].ravel(), z[:, turned[k], -1 - y].ravel()]).astype(np.float32)  # noqa: E731
    turned = dn.mirror_of("pairs")[0]
    return np.stack([[np.quantile(both(k, y), ck["kept"]["levels"]) for y in range(z.shape[2])] for k in range(z.shape[1])]).astype(np.float32)


def nats(lnp, e, w):
    """[n, K]: −ln p of what the cells hold, the mean over the area."""
    return -(lnp.gather(2, e[:, :, None])[:, :, 0] * w).mean((2, 3))


def read(net: Word, D: Days, w, every: int):
    """What the word knows of the unseen year: nats a cell (all classes; with the shallow ones as one), by one view and by both; the share of the
    variance that the depth it expects explains."""
    PARTS, C, mid = Classes.PARTS, net.classes.C, []
    K, H = net.K, D.R.shape[0]
    for u in (0.1, 0.3, 0.5, 0.7, 0.9):  # what a cell of each class holds in the mean
        e = torch.arange(C)[:, None, None, None].expand(C, K, H, 1)
        mid.append(net.classes.depth(e, torch.full(e.shape, u)))
    mid = torch.stack(mid).mean(0).permute(1, 0, 2, 3)[None]  # [1, K, C, H, 1]
    out, left = [], []
    for h in range(4):
        for n in np.array_split(np.arange(0, len(D.test), every), max(1, len(D.test) // every // 16)):
            c, e, z = D.told(D.test[n], h), D.held(D.test[n], h), torch.from_numpy(D.z[h][n].astype(np.float32))
            clim = D.R.motion.season(D.S[D.test[n]], h)
            for k, p in enumerate((net.ln(c).exp(), net(c))):
                less = torch.cat([p[:, :, :PARTS].sum(2, keepdim=True), p[:, :, PARTS:]], 2)
                m = (p * mid).sum(2)
                out.append([k, nats(p.clamp_min(1e-9).log(), e, w).mean(0), nats(less.clamp_min(1e-9).log(), (e - PARTS + 1).clamp_min(0), w).mean(0),
                            ((z - m).square() * w).mean((0, 2, 3)), ((z - clim).square() * w).mean((0, 2, 3))])
    for k, what in ((0, "one view"), (1, "both")):
        a, b, r, s = (torch.stack([o[j] for o in out if o[0] == k]).mean(0) for j in range(1, 5))
        two = lambda v: f"{float(v.mean()):.4f} ({float(v[:6].mean()):.4f} {float(v[6:].mean()):.4f})"  # noqa: E731
        left.append(f"{what}: nats a cell {two(a)}, the shallow as one {two(b)}, share known {two(1 - r / s)}")
    return "; ".join(left)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="z7", help="the operator of six-hour boards whose units, wind and costs the new one shares")
    ap.add_argument("--boards", default="runs/topo/board")
    ap.add_argument("--anew", action="store_true", help="nature's distribution of depths is measured anew from --boards, which are not those that --board was made from")
    ap.add_argument("--name", required=True)
    ap.add_argument("--begin", help="go on from the word of this board (none: from the lower layers of the operator's panel)")
    ap.add_argument("--year", type=int, default=2017, help="read, not learnt from")
    ap.add_argument("--dir", default="runs/topo/day_operator")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, nargs="+", default=16, help="the times a step sees, or several numbers, each for its part of the epochs")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--steps", choices=("adamw", "muon"), default="adamw", help="how the network learns (``muon.steps``)")
    ap.add_argument("--faster", type=float, default=0.3, help="muon: the orthogonal steps' size over that of the others")
    ap.add_argument("--every", type=int, default=1, help="learn from every so many-th day only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.batch = a.batch[0] if isinstance(a.batch, list) and len(a.batch) == 1 else a.batch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    torch.manual_seed(a.seed)
    t0, file = time.time(), lambda n: os.path.join(ROOT, a.dir, f"{n}.pt")
    ck, R = torch.load(file(a.board), map_location="cpu", weights_only=False), RefinedBoard(file(a.board))
    world = dict(zip(("order", "sign"), dn.mirror_of("arrival + evening", len(ck["size"]))))
    n = len(world["order"])
    world = {"order": np.concatenate([world["order"], n + np.arange(8)]), "sign": np.concatenate([world["sign"], [1, -1] * 3, [1, 1]]), "kinds": dn.mirror_of("pairs")[0]}
    if a.anew:
        have = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in ck["train"] if os.path.exists(os.path.join(ROOT, a.boards, f"{y}.npy")) for i in range(364)]
        ck["depths"] = np.stack([np.asarray(ck["depths"])[0], depths(a, have, ck)])
        print(f"nature's depths from {a.boards}: largest {ck['depths'][1].max():.2f} ({time.time() - t0:.0f} s)", flush=True)
    ck["boards"] = a.boards
    k = {"width": a.width, "blocks": a.blocks, "depths": np.asarray(ck["depths"])[1], "levels": np.asarray(ck["kept"]["levels"]), "world": world}
    net = Word(**k, drop=a.drop)
    if a.begin:
        net.net.load_state_dict(torch.load(file(a.begin), map_location="cpu", weights_only=False)["word"]["state"])
    elif a.width == ck["width"] and a.blocks == ck["blocks"]:  # the operator's panel without the maps of the board before
        P = {v[len("panel."):]: q for v, q in ck["state"].items() if v.startswith("panel.")}
        seen = np.r_[0:n, n + 2 * R.K: P["first.weight"].shape[1]]
        P["first.weight"] = P["first.weight"][:, seen]
        net.net.load_state_dict({**{v: q for v, q in P.items() if not v.startswith("last.")}, **{v: q for v, q in net.net.state_dict().items() if v.startswith("last.")}})
    D = Days(a, R, ck, net.classes)
    w = torch.cos(torch.deg2rad(torch.as_tensor(np.asarray(ck["lat"], np.float32))))[:, None].expand(*R.shape)
    w = w / w.mean()
    learn = np.stack(np.meshgrid(D.train[:: a.every], np.arange(4), indexing="ij"), -1).reshape(-1, 2)
    print(f"{len(learn)} times of {ck['train']} to learn from, {4 * len(D.test)} of {a.year} to read, {net.net.first.in_channels} maps told ({time.time() - t0:.0f} s)", flush=True)
    net.net.half = True
    net.net.to(memory_format=torch.channels_last)
    opt, rng, seen = muon.steps(net.net, a.steps, a.lr, a.decay, a.faster), np.random.default_rng(a.seed), []
    sizes, ahead = muon.paces(a.batch, a.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=sum(k * -(-len(learn) // b) for b, k in zip(sizes, ahead)), pct_start=0.15)
    first, part = 0, os.path.join(ROOT, a.dir, f"{a.name}.part")
    if os.path.exists(part):  # the same fit was stopped: on from its last epoch
        was = torch.load(part, map_location="cpu", weights_only=False)
        if was["asked"] == vars(a):
            for q, x in (("net", net.net), ("opt", opt), ("sched", sched)):
                x.load_state_dict(was[q])
            first, rng.bit_generator.state = was["epochs"], was["rng"]
            torch.set_rng_state(was["torch"])
            print(f"goes on after epoch {first}", flush=True)
    for ep in range(first, a.epochs):
        net.train()
        for b in np.array_split(rng.permutation(learn), -(-len(learn) // sizes[ep])):
            b = [(b[b[:, 1] == h, 0], h) for h in range(4) if (b[:, 1] == h).any()]
            c, e = torch.cat([D.told(i, h) for i, h in b]), torch.cat([D.held(i, h) for i, h in b])
            turned = bool(rng.integers(2))
            loss = nats(net.ln(net.world.into(c) if turned else c, turned), net.turned(e) if turned else e, w).mean()
            opt.zero_grad()
            loss.backward()
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.net.parameters(), 1.0)):
                opt.step()
                seen.append(float(loss.detach()))
            for _ in range(ahead[ep]):
                sched.step()
        net.eval()
        with torch.no_grad():
            print(f"epoch {ep + 1}: learnt {np.mean(seen):.4f}; {a.year}, {read(net, D, w, 5 if ep + 1 < a.epochs else 1)} ({time.time() - t0:.0f} s)", flush=True)
        seen.clear()
        torch.save({"asked": vars(a), "net": net.net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": rng.bit_generator.state, "torch": torch.get_rng_state(),
                    "epochs": ep + 1}, part + ".new")
        os.replace(part + ".new", part)
    ck["word"] = {**k, "state": net.net.state_dict()}
    torch.save({v: q for v, q in ck.items() if v not in ("seeds", "kept", "reach")}, file(a.name))
    os.remove(part)


if __name__ == "__main__":
    main()
