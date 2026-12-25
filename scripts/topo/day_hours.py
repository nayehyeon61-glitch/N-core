"""How what a day needs at its end and in its mean lies within the day (design.md §65.61; ``Annihilation.spread``).

Panel 1 and the operator of the creation speak of the end of a day and of its mean; the board reads the states of 6, 12 and 18 hours too. From collected days
that set out from analyses comes what every hour still needs once the annihilation has acted, e₆ … e₂₄. For every row and degree: the least-squares shares of e₂₄ and of
the mean of the four in e₆, e₁₂, e₁₈, then made as strong as these are (what a regression leaves out is missing from the state otherwise, and with it the storms; a draw of
it that does not belong to the state brings none back). The sizes are smoothed over five degrees. Kept as "within" [3, 2, P, N + 1] in
runs/topo/day_operator/<name>.within.pt for ``pi_field.within`` of a world.

    python scripts/topo/day_hours.py --world runs/topo/w12.arg --collection runs/topo/frame/it1 --every 6 --name w12
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402
from day_noise import offset_of, tables_of  # noqa: E402

ROOT = df.ROOT
BANDS = ((1, 5), (6, 12), (13, 20), (21, 30))


def needs(a, years, every):
    """(dates, e [T, 4, P, M], the degrees of the modes): what the days of the ``years`` still need 6, 12, 18 and 24 hours after their start once the annihilation of the
    ``--world`` has acted, as departures from the yearly cycles."""
    import torch
    from ncore.stochastic.annihilation import Annihilation
    from ncore.stochastic.panel import season
    z, (tables, _) = df.load(a.collection, ()), tables_of(a.world)
    dates = [dt.date.fromisoformat(str(d)[:10]) for d in z["dates"]]
    at = {d: i for i, d in enumerate(dates)}
    days = [i for i, d in enumerate(dates) if d.year in years and d - dt.timedelta(days=1) in at][::every]
    before = [at[dates[i] - dt.timedelta(days=1)] for i in days]
    fwd, deg = np.asarray(z["fwd"], np.float64), np.asarray(z["deg"])
    law = Annihilation(tables["annihilation"], SimpleNamespace(P=len(tables["xbar"][0]), deg=deg, inv=torch.as_tensor(np.asarray(z["inv"], np.float64)), fwd=torch.as_tensor(fwd)))
    M, wide = len(deg), lambda v: np.concatenate([v, np.zeros((3, law.P - v.shape[1], v.shape[2]))], 1)  # noqa: E731
    own = offset_of(tables, fwd) - offset_of(tables_of(z["world"])[0], fwd)  # what the world adds to what the collection's hands out
    own = wide(own) if np.ndim(own) else np.zeros((3, law.P, M))
    level = wide(np.asarray(tables["xbar"], np.float64)) @ fwd
    S = lambda ix: season([dates[i].timetuple().tm_yday - 1 for i in ix]).astype(np.float64)  # noqa: E731
    cycle = lambda c, ix: np.tensordot(S(ix), c, 1).astype(np.float32)  # noqa: E731
    on = lambda v: np.asarray(v, np.float64) @ fwd  # noqa: E731

    def rows(name, ix, hour=None):
        order = np.argsort(ix, kind="stable")  # a collection is read in the order of its days
        x = df.rows_of(a.collection, name, hour, True, days=[ix[k] for k in order])[0]
        out = np.empty_like(x)
        out[order] = x
        return out

    x = torch.from_numpy(rows("start", days) - cycle(on(law.start) - level, days))
    last = torch.from_numpy(rows("err", before, 3) - cycle(on(law.rest[3]) + own, before))
    out = np.empty((len(days), 4, law.P, M), np.float32)
    for h in range(4):
        e, f = rows("err", days, h), rows("truth", days, h)
        f -= e + cycle(on(law.forecast[h]) - level - own, days)
        e -= cycle(on(law.rest[h]) + own, days)
        law_h = SimpleNamespace(D=law.D[h:h + 1], P=law.P, at=law.at, blocks=law.blocks, reads_last=law.reads_last)
        for i in np.array_split(np.arange(len(days)), -(-len(days) // 32)):
            out[i, h] = e[i] - Annihilation.taken(law_h, [torch.from_numpy(f[i])], x[i], last[i])[0].numpy()
    return [dates[i] for i in days], out, deg


def sums(x, y, deg):
    """[P, N + 1]: Σ x y over the days and the modes of a degree, for x, y [T, P, M]."""
    v = np.einsum("tpm,tpm->pm", x, y, dtype=np.float64, optimize=True)
    return np.stack([np.bincount(deg, r) for r in v])


def shares(e, deg):
    """"within" [3, 2, P, N + 1] from the needs e [T, 4, P, M]: the regression on the day's end and mean, made as strong as what the hours need."""
    end, mean = e[:, 3], e.mean(1)
    ee, em, mm = sums(end, end, deg), sums(end, mean, deg), sums(mean, mean, deg)
    G = np.stack([np.stack([ee, em], -1), np.stack([em, mm], -1)], -2)
    G = G + 1e-9 * (np.trace(G, axis1=-2, axis2=-1)[..., None, None] + 1e-300) * np.eye(2)
    out = np.zeros((3, 2, *ee.shape))
    for h in range(3):
        c = np.linalg.solve(G, np.stack([sums(e[:, h], end, deg), sums(e[:, h], mean, deg)], -1)[..., None])[..., 0]
        given = np.einsum("...i,...ij,...j->...", c, G, c)
        size = (sums(e[:, h], e[:, h], deg) / np.maximum(given, 1e-300)) ** 0.5
        size[:, 0] = size[:, 1]
        size = np.stack([np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, "valid") for v in size])
        out[h] = np.moveaxis(c * size[..., None], -1, 0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", required=True)
    ap.add_argument("--collection", default="runs/topo/frame/it1")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    t0 = time.time()
    dates, e, deg = needs(a, a.train, a.every)
    w = shares(e, deg)
    path = f"runs/topo/day_operator/{a.name}.within.pt"
    torch.save({"within": torch.tensor(w).float(), "train": a.train, "world": a.world, "collection": a.collection, "days": len(dates)}, os.path.join(ROOT, path))
    end, mean, bands = e[:, 3], e.mean(1), [b for b in BANDS if b[0] <= deg.max()]
    print(f"{len(dates)} days → {path} ({time.time() - t0:.0f} s)\nshare of the day's end | of its mean | size over what the hour needs, after 6, 12, 18 h, by degrees "
          + "   ".join(f"{lo}-{hi}" for lo, hi in bands))
    for name, (r0, r1) in df.load(a.collection, ())["rows"].items():
        cells, r = [], (r0 + r1) // 2
        for lo, hi in bands:
            k = (deg >= lo) & (deg <= hi)
            got = [w[h, 0, r][deg][k] * end[:, r][:, k] + w[h, 1, r][deg][k] * mean[:, r][:, k] for h in range(3)]
            cells.append(" ".join(f"{w[h, 0, r, lo:hi + 1].mean():+.2f}" for h in range(3)) + " | " + " ".join(f"{w[h, 1, r, lo:hi + 1].mean():+.2f}" for h in range(3)) + " | "
                         + " ".join(f"{(np.square(g).mean() / np.square(e[:, h, r][:, k]).mean()) ** 0.5:.2f}" for h, g in enumerate(got)))
        print(f"  {name:8s} " + "   ".join(cells))


if __name__ == "__main__":
    main()
