"""A network for the fine part of the day's end (design.md §65.55): what the grid's fields hold beyond the core's state, and the law of every
cell on its own column (``fine_part.py``) does not know.

That law looks at one cell. But the fine part rides the wind and turns with the large scales around it, so here a network looks at the whole
map: the state the day starts from with its fine part, the core's arrival, what the day before needed, and what the day has needed (what the
state ends with). It is asked for what the law leaves of the 66 fields (z t u v q at 13 levels, sp), of the mean of the day and of its end,
every one in units of its own rms, and for the size of what it leaves in turn. It begins from the weights of a panel 1 (``--begin``), whose
maps of the same states it takes over (its last layer and what it is shown beside those maps begin at nothing), or goes on from one of its own.

``tell``: beside the law, what the network leaves of all the days that the law has told, those that it has learnt from too: fine/NAME.pt (the network
and its days) and NAME_left.npy, from which the members draw and ``day_end.Remade`` makes starts.

    python scripts/topo/day_fine.py fit --name g1 --units u3 u2 --begin e6w
    python scripts/topo/day_fine.py tell --name g1 --units u3 u2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_end as de  # noqa: E402
import day_units as du  # noqa: E402
from ncore.stochastic.closer import widened  # noqa: E402
from ncore.stochastic.fine import FIELDS  # noqa: E402

ROOT = du.ROOT
NAMES = [f"{v}{p}" for v in FIELDS[:-1] for p in (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)] + ["sp"]
SHOWN = ("z500", "t500", "t850", "u250", "v250", "u850", "q700", "sp")


class Ended:
    """The maps ``X`` with the rows of what the day needed behind them (``target`` [T, 2P, H · W], in units of the rows): the state it ends with."""

    def __init__(self, X, target, signs):
        self.X, self.target, self.at = X, target, getattr(X, "at", None)
        self.sign, self.order = np.tile(signs, 2), np.arange(2 * len(signs))
        self.shape = (len(X), X.shape[1] + 2 * len(signs), *X.shape[2:])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32)
        return np.concatenate([x, self.target[i].astype(np.float32).reshape(len(x), -1, *x.shape[2:])], 1)


class Rests:
    """What the law leaves of the days ``dates`` [T, 2 · 66, H · W] in units of ``unit`` [132]: ``files`` as in ``day_end.Remade``. ``there``: the days
    that are among those."""

    def __init__(self, dates, files, unit=None):
        import torch
        self.left, of = [np.load(os.path.splitext(f)[0] + "_left.npy", mmap_mode="r") for f in files], {}
        for k, f in enumerate(files):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            years = np.asarray(ck["train"])[np.cumsum(np.asarray(ck["doy"]) == 0) - 1]
            of.update({(int(y), int(d)): (k, j) for j, (y, d) in enumerate(zip(years, ck["doy"]))})
        self.day = [of.get((d.year, d.timetuple().tm_yday - 1)) for d in dates]
        self.there = np.array([d is not None for d in self.day])
        self.unit = unit

    def raw(self, i):
        return np.stack([np.asarray(self.left[f][j], np.float32) for f, j in (self.day[k] for k in i)]).reshape(len(i), 2 * len(NAMES), -1)

    def __getitem__(self, i):
        return self.raw(i) / self.unit[:, None]


class Fine:
    """The network as ``day_end.learn`` asks it: ``maps`` gives the mean, without its own mean over the globe, which the fit does not teach it,
    and ln σ² [B, 132, H · W]. ``area``: the weights of the cells."""

    def __init__(self, D, X, area, width, blocks, drop, state=None):
        self.N = de.Net(D, X, 8, 1, 0.0)  # for the maps of its days: what panel 1 is shown, and what lies behind
        self.sign, self.area = self.N.sign, area
        self.out = np.concatenate([np.tile([-1.0 if n[0] == "v" else 1.0 for n in NAMES], 2), np.ones(2 * len(NAMES))])
        self.net = de.network(X.shape[1] + 6, 4 * len(NAMES), width, blocks, drop)
        self.mirror = de.Mirror(self.sign, self.out)
        if state is not None:
            self.net.load_state_dict(state)

    def maps(self, i, turned=None):
        x = self.N.shown(i)
        o = de.both_views(self.net, self.mirror, x) if turned is None else self.mirror.back(self.net(self.mirror.into(x))) if turned else self.net(x)
        m, s = o.flatten(2).split([2 * len(NAMES)] * 2, 1)
        return m - (m @ self.area)[..., None], s


class Share:
    """The mean over the fields of what is left of them, on the sphere (1: nothing known)."""

    def __init__(self, area):
        self.area = area

    def __call__(self, r):
        return (r.square() @ self.area).mean()


def left(N, target, ix, area, batch=32):
    """[132]: what the mean leaves of every field on the days ``ix``, over what the law leaves."""
    import torch
    got = np.zeros((2, 2 * len(NAMES)))
    with torch.no_grad():
        for j in np.array_split(ix, -(-len(ix) // batch)):
            m, y = N.maps(j)[0], torch.from_numpy(target[j])
            got += np.stack([((v.square() @ area).sum(0)).double().numpy() for v in (y - m, y)])
    return got[0] / got[1]


def days(a, ref):
    """(maps, what the law leaves of them, the days themselves, their numbers: of the units, held out, of the year that is only read)."""
    X, need, D = du.of_units(a, ref, [*a.units, "held", str(a.year)])
    parts, target = np.split(np.arange(len(D.dates)), X.at[-3:-1]), Rests(D.dates, [os.path.join(ROOT, f) for f in a.rests])
    return Ended(X, need, de.signs(D.rows, D.P)), target, D, [ix[target.there[ix]] for ix in parts]


def told(s):
    C = len(NAMES)
    return f"mean of the day {s[:C].mean():.3f}, its end {s[C:].mean():.3f}"


def fit(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, t0 = du.common(a), time.time()
    X, target, D, (tr, held, te) = days(a, ref)
    area = ref["counts"]["scores"].area
    some = tr[:: max(1, len(tr) // 256)]
    target.unit = np.sqrt(np.mean([np.square(target.raw([k])[0]) @ area.numpy() for k in some], 0)).astype(np.float32)
    torch.manual_seed(a.seed)
    N = Fine(D, X, area, a.width, a.blocks, a.drop)
    if a.begin:
        ck = torch.load(os.path.join(ROOT, a.out_dir, f"{a.begin}.pt"), map_location="cpu", weights_only=False)
        if (ck["width"], ck["blocks"], ck["rows"]) != (a.width, a.blocks, D.rows) or not de.alike(ck["keep"], ref["keep"]):
            raise SystemExit(f"{a.begin} is another network than the one asked for, or was shown its maps in other units")
        was, more = ck["state"], X.shape[1] + 6 - ck["cin"]
        if more:  # a panel 1: it was shown less, and was asked for something else
            was = {k: v if k.startswith("last.") else w for (k, v), w in zip(N.net.state_dict().items(), widened(was, more).values())}
        N.net.load_state_dict(was)
    print(f"{len(tr)} days of {sorted({D.dates[i].year for i in tr})} fitted{f' from {a.begin}' if a.begin else ''}, {len(held)} held out, {len(te)} read; {X.shape[1] + 6} channels, "
          f"{sum(p.numel() for p in N.net.parameters()) / 1e6:.2f} M weights", flush=True)
    de.learn(a, N, Share(area), target, tr, held)
    keep = {"state": N.net.state_dict(), "cin": X.shape[1] + 6, "cout": 4 * len(NAMES), "width": a.width, "blocks": a.blocks, "unit": target.unit, "keep": ref["keep"], "sign": N.sign, "out_signs": N.out,
            "need": (D.size / D.area**0.5).astype(np.float32), "xyz": D.xyz, "cells_to_grid": D.cells_to_grid.astype(np.float32), "lat": D.lat, "lon": D.lon, "land": D.st["land_sea_mask"],
            "height": D.st["geopotential_at_surface"] / 9.81e3, "levels": ref["levels"], "rows": D.rows, "only": sorted({D.dates[i].year for i in tr}), "rests": a.rests}
    torch.save(keep, os.path.join(ROOT, a.out_dir, f"{a.name}.pt"))
    C = len(NAMES)
    for name, ix in (("held-out days", held), (str(a.year), te)):
        s = left(N, target, ix, area)
        print(f"what the network leaves of what the law leaves, {name}: {told(s)}\n  its end: "
              + "  ".join(f"{n} {s[C + NAMES.index(n)]:.3f}" for n in SHOWN) + "\n  mean of the day: " + "  ".join(f"{n} {s[NAMES.index(n)]:.3f}" for n in SHOWN) + f"  ({time.time() - t0:.0f} s)", flush=True)


def tell(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    ref, t0 = du.common(a), time.time()
    X, target, D, parts = days(a, ref)
    ck = torch.load(os.path.join(ROOT, a.out_dir, f"{a.name}.pt"), map_location="cpu", weights_only=False)
    area, unit = ref["counts"]["scores"].area, torch.from_numpy(ck["unit"])[:, None]
    N = Fine(D, X, area, ck["width"], ck["blocks"], 0.0, ck["state"])
    N.net.eval()
    law, out = os.path.splitext(os.path.basename(a.rests[0]))[0], []
    for k, (f, was) in enumerate(zip(a.rests, target.left)):  # a day of the law that no unit holds stays as the law leaves it
        name = os.path.join(ROOT, a.fine_dir, os.path.splitext(os.path.basename(f))[0].replace(law, a.name, 1))
        out.append(np.lib.format.open_memmap(f"{name}_left.npy", mode="w+", dtype=np.float16, shape=was.shape))
        for i in range(0, len(was), 64):
            out[k][i:i + 64] = was[i:i + 64]
        kept = torch.load(os.path.join(ROOT, f), map_location="cpu", weights_only=False)
        torch.save({**({**ck, "weights": area.numpy()} if k == 0 else {}), "doy": kept["doy"], "train": kept["train"]}, f"{name}.pt")
    for name, ix in zip(("days it has learnt from", "held-out days", str(a.year)), parts):
        got = np.zeros((2, 2 * len(NAMES)))
        with torch.no_grad():
            for j in np.array_split(ix, -(-len(ix) // 32)):
                y = torch.from_numpy(target.raw(j))
                e = y - N.maps(j)[0] * unit
                for i, r in zip(j, e.numpy()):
                    f, row = target.day[i]
                    out[f][row] = r.reshape(out[f].shape[1:])
                got += np.stack([((v.square() @ area).sum(0)).double().numpy() for v in (e, y)])
        print(f"{len(ix)} {name}, what the network leaves of what the law leaves: {told(got[0] / got[1])}  ({time.time() - t0:.0f} s)", flush=True)
    for x in out:
        x.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "tell"])
    ap.add_argument("--units", nargs="+", required=True, help="the units it learns from")
    ap.add_argument("--units-dir", default="runs/topo/units")
    ap.add_argument("--rests", nargs="+", default=["runs/topo/fine/f2.pt", "runs/topo/fine/f2_2017.pt"],
                    help="the law of the cells and what it leaves of other years (fine_part.py)")
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--out-dir", default="runs/topo/day_end")
    ap.add_argument("--fine-dir", default="runs/topo/fine", help="tell: where the files of the fine part are")
    ap.add_argument("--name", default="g1")
    ap.add_argument("--begin", help="the network it begins from: a panel 1, or one of these")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3, help="the largest step")
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--steps", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--faster", type=float, default=1.0)
    ap.add_argument("--full", action="store_true", help="single instead of half precision")
    ap.add_argument("--precision", type=float, default=0.5, help="weight of the size's likelihood beside the mean's share")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"fit": fit, "tell": tell}[a.mode](a)


if __name__ == "__main__":
    main()
