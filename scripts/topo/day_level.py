"""The level of the creation (design.md §65.48 (9)): what panel 1 does not know of a day has to be created, no more and no less.

After the annihilation nature's days need so much variance in every row and degree. The mean of panel 1 gives what it knows of it, and
the creation has to give the rest, or the scale that gets too little grows quiet from day to day and the one that gets too much loud:

    created(row, n) = needed(row, n) − known(row, n).

The law of the creation is learned on numbers of size one: what is left of a day, divided at every place by the size that panel 1
gives it. The division carries some of the small scales' variance over to the largest, and multiplying brings it back only as long as
the relations between the scales are kept; the law draws every degree by itself. Vorticity at degrees 1 to 5 comes out 1.2 to 4 times
too strong that way. And of a state that a forecast has made the panel knows less than of an analysis, while the size it gives does
not grow by as much. Two tables of factors [2P, N + 1] on the created rows bring them to their level: "first", from the days of a year
that the panel has not seen, as they were, and "later", from the days that forecasts have made (``ito_exchange.py --save-powers``). What
the panel knows of them falls from the second day to the fourth and stays there; ``--begin 2 3 4`` makes a table for each.

A flow that takes the draws to where they belong (``ncore/stochastic/matched.py``) is right by itself about the size of the rows of a first day's end. With
``--matched`` their first factor is 1 and the later days are set beside the forecasts' own first day.

    python scripts/topo/day_level.py first --panel e5c --law b5 --name b5l
    python scripts/topo/day_level.py later --name b5l --powers runs/topo/w5_2017/w5.powers.npy --begin 2 3 4  # a run without a level, or with an earlier one (--used)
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

ROOT = du.ROOT
BANDS = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30))


def power(x, deg):
    """[rows, N + 1]: the mean square of a mode of every degree, over what comes before the rows of x [..., rows, M]."""
    p = (x.reshape(-1, *x.shape[-2:]).astype(np.float64) ** 2).mean(0)
    n = np.bincount(deg)
    return np.stack([np.bincount(deg, v) / n for v in p])


def smooth(p, half: int):
    """Every degree from 1 on with its neighbours, each counted as often as it has modes (at the ends fewer of them)."""
    if half == 0:
        return p
    n = np.arange(p.shape[1])
    w = (np.abs(n[:, None] - n) <= half) * (2.0 * n + 1) * (n > 0) * (n[:, None] > 0)
    return np.where(n > 0, p @ (w / np.maximum(w.sum(1, keepdims=True), 1)).T, p)


def factors(need, known, created, most: float = 2.0):
    """What the created rows are to be multiplied with [rows, N + 1]: 1 where nothing is created, none beyond ``most`` or below its inverse."""
    on = created > 0
    f = np.sqrt(np.clip((need - known) / np.where(on, created, 1), most**-2, most**2))
    return np.where(on, f, 1.0)


def table(name, rows, *columns):
    """Prints the columns [(what, [rows, N + 1])] by kind of row and band of degrees."""
    for what, v in columns:
        print(f"  {name} {what:28s}" + "   ".join(f"{k} " + " ".join(f"{v[r0:r1, lo:hi + 1].mean():.2f}" for lo, hi in BANDS) for k, (r0, r1) in rows.items()), flush=True)


def panel(a, ref, X, D):
    """The panel ``a.panel`` (one network or several as one) on days that it has not seen: a function of the days i → the mean [B, 2P, M] on the modes, ln σ²
    [B, 2P, H · W] on the grid in units of the rows. Of several networks those that have seen one of the years of ``D`` are left out, and the others
    count for more."""
    import torch
    out, deg, years = os.path.join(ROOT, a.out_dir), np.asarray(ref["deg"]).astype(int), {str(d.year) for d in D.dates}
    ck = torch.load(os.path.join(out, f"{a.panel}.pt"), map_location="cpu", weights_only=False)
    if "panels" in ck:
        nets, weight, sized = [torch.load(os.path.join(out, f), map_location="cpu", weights_only=False) for f in ck["panels"]], np.asarray(ck["weight"]), ck["sized"]
    else:
        nets, weight, sized = [ck], np.ones((1, 2 * ref["P"], deg.max() + 1)), [True]
    new = [k for k, c in enumerate(nets) if not years & set(map(str, c.get("only") or c["train"]))]
    if not any(sized[k] for k in new):
        raise SystemExit(f"{a.panel} has seen {', '.join(sorted(years))}")
    if len(new) < len(nets):
        some = weight[new].sum(0)
        weight = weight[new] * np.where(some > 0, weight.sum(0) / np.where(some > 0, some, 1), 0)
        nets, sized = [nets[k] for k in new], [sized[k] for k in new]
    asked = [de.known(D, X, c) for c in nets]
    gain = [torch.as_tensor(np.asarray(c.get("gain", 1.0)) * g)[:, deg].float() for c, g in zip(nets, weight)]

    def says(i):
        m, s = 0.0, []
        for N, g, c, on in zip(asked, gain, nets, sized):
            x, y = N.ask(i)
            m = m + x * g
            if on:
                lo, hi = (torch.as_tensor(np.repeat(np.asarray(c["range"], np.float32)[..., k], len(D.lon), 1)) for k in (0, 1))
                s.append(torch.minimum(torch.maximum(y, lo), hi))
        return m, sum(s) / len(s)

    return says


def first(a):
    """From the year ``--year`` of the units: panel and law are asked about its days as nature has made them."""
    import torch
    from ncore.stochastic.day_operator import Creation
    from ncore.stochastic.panel import grid_to_cells
    from ncore.stochastic.response import projection
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0, ref = time.time(), du.common(a)
    X, _, D = du.of_units(a, ref, [str(a.year)])
    P, deg = ref["P"], np.asarray(ref["deg"]).astype(int)
    says = panel(a, ref, X, D)
    law = torch.load(os.path.join(ROOT, f"runs/topo/day_operator/{a.law}.pt"), map_location="cpu", weights_only=False)
    inv = torch.as_tensor(np.asarray(law["inv"])).float()
    fwd = torch.as_tensor(projection(law["inv"]))
    creation, fwd, to_cells = Creation.of(law, fwd), fwd.float(), torch.tensor(grid_to_cells(D.lat, D.lon, np.asarray(ref["xyz"], float))).float().T
    C = os.path.join(ROOT, ref["collection"])
    left, at = np.load(os.path.join(C, f"left_{ref['left']}.npy"), mmap_mode="r"), {str(d)[:10]: i for i, d in enumerate(du.df.load(C, ())["dates"])}
    gen, sums, area = torch.Generator().manual_seed(a.seed), {}, fwd[:, 0] / fwd[:, 0].sum()
    days = np.arange(0, len(X), a.every)
    with torch.no_grad():
        for i in np.array_split(days, -(-len(days) // 16)):
            m, s = says(i)
            size = (0.5 * s @ to_cells).exp()
            w = torch.from_numpy(np.stack([left[at[str(D.dates[k])]] for k in i]).reshape(len(i), 2 * P, -1).astype(np.float32))
            u = creation(torch.randn(len(i), 2 * P, len(deg), generator=gen))
            even = u * (size.square() @ area)[..., None].sqrt()  # with one size everywhere: what the law itself puts into a degree
            for k, v in (("need", w), ("known", m), ("rest", w - m), ("even", even), ("drawn", ((u @ inv) * size) @ fwd)):
                sums[k] = sums.get(k, 0.0) + power(v.numpy(), deg) * len(i) / len(days)
    f = factors(sums["rest"], 0.0, sums["drawn"])
    print(f"{len(days)} days of {a.year}, over what they need ({time.time() - t0:.0f} s)")
    for k, h in enumerate(de.WHAT):
        v = {q: p[k * P:(k + 1) * P] for q, p in sums.items()}
        table(h, ref["rows"], *((q, v[q] / np.maximum(v["need"], 1e-30)) for q in ("known", "rest", "even", "drawn")), ("factor", f[k * P:(k + 1) * P]))
    keep(a, first=f, need=sums["need"], known=sums["known"], drawn=sums["drawn"], later=f)


def keep(a, **new):
    import torch
    file = os.path.join(ROOT, "runs/topo/day_operator", f"{a.name}.level.pt")
    old = torch.load(file, map_location="cpu", weights_only=False) if os.path.exists(file) and a.mode == "later" else {}
    torch.save({**old, **{k: torch.as_tensor(np.asarray(v)).float() for k, v in new.items()}}, file)
    print(f"→ {os.path.relpath(file, ROOT)}")


def goes_on(old, known, created, half: int):
    """The factors of the later days [rows, N + 1]: those of the first day, degree by degree, times what changes from there: how much more is not
    ``known`` of the states that forecasts have made, and how much more or less the law gives them (``created``, without a level). Few dates tell
    these two, so ``half`` neighbouring degrees on either side are read together. ``old``: "need", "known", "drawn" of nature's days."""
    need, was, drawn = (smooth(old[k], half) for k in ("need", "known", "drawn"))
    more = factors(need, smooth(known, half), smooth(created, half)) / factors(need, was, drawn)
    return np.where(created > 0, np.clip(old["first"] * more, 0.5, 2.0), 1.0)


def later(a):
    """From the powers that forecasts of that year kept [dates, members, days, known | created | state and need, 2P, N + 1], the days after the first."""
    import torch
    read = lambda f: {k: v.double().numpy() for k, v in torch.load(os.path.join(ROOT, f), map_location="cpu", weights_only=False).items()}  # noqa: E731
    old, ref = read(f"runs/topo/day_operator/{a.name}.level.pt"), du.common(a)
    P, x = ref["P"], [np.load(f, mmap_mode="r") for f in a.powers]
    known, created = (np.mean([np.asarray(v[:, :, :, k], np.float64).mean((0, 1)) for v in x], 0) for k in (0, 1))  # [days, 2P, N + 1]
    if a.matched:
        old["first"][:P], old["known"][:P], old["drawn"][:P] = 1.0, known[0, :P], created[0, :P]
    known, created = known[1:], created[1:]
    if a.used is not None:
        used = read(a.used)["later"].reshape(-1, *created.shape[1:])
        created = created / used[np.minimum(np.arange(len(created)), len(used) - 1)] ** 2
    made = []
    for d0, d1 in zip(a.begin, [d - 1 for d in a.begin[1:]] + [len(known) + 1]):
        k, c = (v[d0 - 2:d1 - 1].mean(0) for v in (known, created))
        f = goes_on(old, k, c, a.half)
        print(f"days {d0} to {d1} of {sum(v.shape[0] for v in x)} dates × {x[0].shape[1]} members, over what nature's days need")
        for n, h in enumerate(de.WHAT):
            i = slice(n * P, (n + 1) * P)
            table(h, ref["rows"], *((q, v[i] / np.maximum(old["need"][i], 1e-30)) for q, v in (("known", k), ("drawn without a level", c))), ("factor", f[i]), ("over the first day's", f[i] / old["first"][i]))
        made.append(f)
    keep(a, first=old["first"], later=np.stack(made))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["first", "later"])
    ap.add_argument("--name", required=True, help="runs/topo/day_operator/<name>.level.pt")
    ap.add_argument("--panel", default="e5c")
    ap.add_argument("--law", default="b5", help="the file of the creation (day_end.py creation)")
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--every", type=int, default=3, help="first: every so many days of it")
    ap.add_argument("--units-dir", default="runs/topo/units")
    ap.add_argument("--out-dir", default="runs/topo/day_end")
    ap.add_argument("--powers", nargs="+", help="later: NAME.powers.npy of ito_exchange.py --save-powers")
    ap.add_argument("--matched", action="store_true", help="later: a flow has made the draws of the rows of the day's end")
    ap.add_argument("--used", help="later: the level those forecasts ran with (none: without one)")
    ap.add_argument("--begin", type=int, nargs="+", default=[2], help="later: the day (2, …) from which each of the tables holds")
    ap.add_argument("--half", type=int, default=2, help="later: so many degrees on either side are read together")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"first": first, "later": later}[a.mode](a)


if __name__ == "__main__":
    main()
