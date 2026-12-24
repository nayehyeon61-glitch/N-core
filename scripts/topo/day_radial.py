"""The radial law of the attractor (ncore/stochastic/radial.py, design.md §65.52): how nature's days come back from outside, how a world's do, and
the annihilation that makes up for the difference.

For every row of the state and band of degrees the power P of a day's end has a place among nature's days of the season (±30 days of the years
``--train`` of the collection). The mean of ln P(next day) − ln P by that place is the radial drift: nature's from its days, the world's from free
forecasts (``ito_exchange.py --save-powers``, thirty days are needed to get out of the middle), start by start. Where the world comes back less than
nature, κ makes up for it:

    κ(place) = the world's drift − nature's, nothing at the median, growing outwards,

the middle value of the starts, and nothing where fewer than three of them have been; the rows of the vorticity and the temperature have it. Two processes with the same drift and the same scatter of ln P
have the same stationary distribution: this is the balance of creation and annihilation told along the radius.

    python scripts/topo/day_radial.py --powers runs/topo/w6_2017_long/w6.powers.npy --dates 2017-01-01 2017-03-27 2017-06-20 2017-09-13 --name w6r
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402
from ncore.stochastic.radial import BANDS  # noqa: E402

ROOT = df.ROOT
FAR = 1e3  # a ln P that no state has
PLACES = (0.0, 0.5, 0.9, 1.0)  # the inner half, up to the upper tenth, the upper tenth; beyond nature's highest day is a class of its own


def day(d) -> int:
    return dt.date.fromisoformat(str(d)[:10]).timetuple().tm_yday - 1


def by_band(p):
    """[…, bands] of the powers [..., N + 1] by degree."""
    return np.stack([p[..., lo:hi + 1].sum(-1) for lo, hi in BANDS], -1)


def of_season(p, doy, half: int = 30):
    """For every day of the year nature's powers p [T, P, bands] within ``half`` days of it, in order: a list of [n, P, bands]."""
    return [np.sort(p[np.abs((doy - d + 183) % 366 - 183) <= half], 0) for d in range(366)]


def drift(p, doy, refs, least: int = 1):
    """(mean, number) [4, P, bands] of ln P(t + 1) − ln P(t) of the runs p [members, T, P, bands] that begin on the day of the year ``doy``, by the
    place of P(t) among nature's ``refs``."""
    s, n = np.zeros((4, *p.shape[2:])), np.zeros((4, *p.shape[2:]))
    for t in range(p.shape[1] - 1):
        ref = refs[(doy + t) % 366]
        for q, nxt in zip(p[:, t], p[:, t + 1]):
            ok = np.isfinite(q) & np.isfinite(nxt) & (q > 0) & (nxt > 0)
            place = (ref < q).mean(0)
            k = np.where(q > ref[-1], 3, np.searchsorted(PLACES, place, side="right") - 1).clip(0, 3)
            d = np.where(ok, np.log(np.where(ok, nxt, 1.0) / np.where(ok, q, 1.0)), 0.0)
            for j in range(4):
                s[j] += d * (k == j)
                n[j] += ok & (k == j)
    return np.where(n >= least, s / np.maximum(n, 1), np.nan), n


def agreed(m, least: int = 3):
    """The middle value over the starts m [starts, …] (nan: no days there), 0 where fewer than ``least`` of them have been there: one forecast that has
    run away is no law."""
    n = np.isfinite(m).sum(0)
    v = np.sort(np.where(np.isfinite(m), m, np.inf), 0)
    at = lambda k: np.take_along_axis(v, np.clip(k, 0, len(m) - 1)[None], 0)[0]  # noqa: E731
    return np.where(n >= least, 0.5 * (at((n - 1) // 2) + at(n // 2)), 0.0)


def rates(excess):
    """κ [P, bands, 3] at nature's median, upper tenth and highest day from what the world's drift has over nature's, start by start
    [starts, 4, P, bands]: between the knots it runs straight, a class sees the middle of its two."""
    outer, tenth, beyond = (np.maximum(agreed(excess[:, j], k), 0.0) for j, k in ((1, 3), (2, 3), (3, 2)))
    a = 0.5 * (outer + tenth)
    return np.stack([np.zeros_like(a), a, np.maximum(a, 0.5 * (tenth + np.where(beyond > 0, beyond, tenth)))], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="runs/topo/frame/it1")
    ap.add_argument("--train", type=int, nargs="+", default=list(range(2009, 2017)))
    ap.add_argument("--powers", nargs="+", required=True, help="NAME.powers.npy of the free forecasts")
    ap.add_argument("--dates", nargs="+", required=True, help="their start dates, file after file")
    ap.add_argument("--mean", type=float, default=0.625, help="what the mean of the day has of a change that grows in step with the time")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    import torch
    from ncore.stochastic.panel import season
    z = df.load(a.collection, ())
    dates, deg = [str(d)[:10] for d in z["dates"]], z["deg"]
    train, doy = np.isin([int(d[:4]) for d in dates], a.train), np.array([day(d) for d in dates])
    x, rows = df.rows_of(a.collection, "truth", 3, vapour=True)
    df.yearly(x, season(doy).astype(np.float64), train)
    N = max(hi for _, hi in BANDS)
    p = by_band(np.stack([np.stack([np.bincount(deg, v, N + 1) for v in np.square(d, dtype=np.float64)]) for d in x[train]]))
    doy, dates = doy[train], np.array(dates)[train]
    refs = of_season(p, doy)
    at = {d: i for i, d in enumerate(dates)}
    pairs = [(i, at.get(str(dt.date.fromisoformat(d) + dt.timedelta(days=1)))) for d, i in at.items()]
    pairs = [(i, j) for i, j in pairs if j is not None]
    s = np.zeros((4, *p.shape[1:]))
    n = np.zeros_like(s)
    for i, j in pairs:
        d, c = drift(np.stack([p[i], p[j]])[None], doy[i], refs)
        s += np.nan_to_num(d) * c
        n += c
    nature = s / np.maximum(n, 1)
    nature[3] = nature[2]  # none of its days is beyond its highest
    runs = np.concatenate([np.load(os.path.join(ROOT, f))[:, :, :, 2, :p.shape[1]] for f in a.powers]).astype(np.float64)
    runs = by_band(runs * np.bincount(deg, minlength=runs.shape[-1])[:runs.shape[-1]])
    if len(runs) != len(a.dates):
        raise SystemExit(f"{len(runs)} starts in the files, {len(a.dates)} dates")
    world = np.stack([drift(r, day(d), refs, least=5)[0] for r, d in zip(runs, a.dates)])
    rate = rates(world - nature)
    rate[:, [lo == hi == 0 for lo, hi in BANDS]] = 0.0  # a mean over the globe is one number: it has the wall only
    knots = np.log(np.stack([np.stack([np.quantile(r, q, axis=0) for q in (0.5, 0.9, 1.0)], -1) for r in refs]))
    others = slice(rows["lnps"][0], None)  # the pressure at the ground and the vapour go with the winds and temperatures
    rate[others], knots[:, others] = 0.0, FAR
    names = [f"{k}{i - lo}" for k, (lo, hi) in rows.items() for i in range(lo, hi)]
    print("ln P a day by place (inner half, to the upper tenth, upper tenth, beyond nature's highest): nature | the world's over it, start by start | κ at the three knots")
    for r, name in enumerate(names):
        for b, (lo, hi) in enumerate(BANDS):
            if rate[r, b, 2] >= 0.02:
                far = " | ".join(" ".join(f"{v:+.2f}" if np.isfinite(v) else "  –  " for v in (world - nature)[:, j, r, b]) for j in range(4))
                print(f"  {name:5s} n{lo}-{hi:<3d} " + " ".join(f"{v:+.3f}" for v in nature[:3, r, b]) + " | " + far + " | " + " ".join(f"{v:.3f}" for v in rate[r, b]))
    out = os.path.join(ROOT, f"runs/topo/day_operator/{a.name}.radial.pt")
    torch.save({"bands": BANDS, "knots": torch.tensor(knots).float(), "rate": torch.tensor(rate).float(), "mean": a.mean, "nature": nature, "world": world,
                "powers": a.powers, "dates": a.dates, "train": a.train}, out)
    print(f"→ {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
