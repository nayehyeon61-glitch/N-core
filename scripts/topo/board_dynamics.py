"""How the combination of the refined field's persistent pairs changes in time inside a forecast (design.md §65.32).

The operator carries the board, ln(1 + depth) of the deepest high and low pair of the 1.5° field in every 5.625° cell for
vorticity and temperature at three levels, from one day to the next: only the first day's comes from an analysis
(``ito_exchange.py --save-fields`` keeps it, <world>.board.npy [dates, members, days, 12, lat, lon]). Beside the board of
the analyses at the same hours:

  held     share of the area with a deep pair (deeper than four fifths of the pairs of 2013–2016) on day k
  born     share of those deep pairs that were not there the day before
  gone     share of the deep pairs of the day before that are not there any more
  placed   correlation of the members' mean board with the true one, both without the season's mean; beside it that of the
           board of the start, as if the pairs stayed where they were. The season's mean is that of 44 boards, and its error, the same
           in both, is taken off (else a forecast that knows nothing would have .02, the mean of four members .04)
  CRPS     (fair) over that of boards of the same season in the years 2013–2016; 1 = no more than the season tells

A topology that stays on nature's attractor holds, bears and loses as many as nature does on every day of the forecast.
``--beside``: the same of other forecasts, whose boards ``board_baseline.py`` makes (one member: its CRPS is its mean error).

    python scripts/topo/board_dynamics.py runs/topo/o2f_2017:o2f --beside runs/topo/board_baseline/hres_2017.board.npy
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_net as dn  # noqa: E402

ROWS = [f"{r} {k}" for r in ("vo250", "vo500", "vo850", "t250", "t500", "t850") for k in ("high", "low")]


def fair_crps(x, y, centred=False):
    """[…] of members x [m, …] against y […]. ``centred``: members whose random parts sum to zero, as the operator draws them
    in the core, lie √(m / (m − 1)) further from one another than independent ones; their distances are brought back."""
    m = len(x)
    w = (2 * np.arange(1, m + 1) - m - 1).reshape(-1, *[1] * y.ndim)
    return np.abs(x - y).mean(0) - (np.sort(x, 0) * w).sum(0) / (m * (m - 1)) * (((m - 1) / m) ** 0.5 if centred else 1.0)


def departing(near):
    """The season's mean [N, …] of the boards ``near`` [N, S, …] and the variance of its error."""
    return near.mean(1), near.var(1, ddof=1) / near.shape[1]


def alike(x, y, clim, off, mean):
    """The correlation, over the dates and the area, of the boards ``x`` and ``y`` [N, …] as departures from the season's mean ``clim``, without
    what the error of this mean (variance ``off``) gives to both of them."""
    c = lambda p, q: mean((p - clim) * (q - clim) - off).sum(0)  # noqa: E731
    return c(x, y) / np.sqrt(c(x, x) * c(y, y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="DIR:world")
    ap.add_argument("--beside", nargs="*", default=[], help="boards of other forecasts for the same dates (``board_baseline.py``)")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--independent", action="store_true", help="the members draw their boards independently (the bridge), not with noises that add up to nothing (the flow)")
    a = ap.parse_args()
    d, w = a.run.rsplit(":", 1)
    dates = [dt.date.fromisoformat(x) for x in json.load(open(os.path.join(d, "result.json")))["meta"]["dates"]]
    f = np.load(os.path.join(d, f"{w}.board.npy"), mmap_mode="r").astype(np.float32)  # [N, M, D, K, H, W]
    N, M, D, K, H, W = f.shape
    q = SimpleNamespace(board=a.board)
    true = np.stack([dn.board_channels(q, [x + dt.timedelta(days=k) for x in dates], 0, ("high", "low")) for k in range(D + 1)], 1)  # [N, D + 1, K, …]
    # the same season in the training years (from ten days before the start to twenty after): its mean, and what a forecast
    # without knowledge would draw from
    first, last = dt.date(min(a.train), 1, 1), dt.date(max(a.train), 12, 31)
    days = lambda y, s: [min(max(dt.date(y, x.month, min(x.day, 28)) + dt.timedelta(days=s), first), last) for x in dates]  # noqa: E731
    near = np.stack([dn.board_channels(q, days(y, s), 0, ("high", "low")) for y in a.train for s in range(-10, 21, 3)], 1)  # [N, S, K, …]
    clim, off = (v[:, None] for v in departing(near))
    every = np.concatenate([dn.board_channels(q, [dt.date(y, 1, 1) + dt.timedelta(days=int(s)) for s in range(0, 360, 6)], 0, ("high", "low")) for y in a.train])
    cut = np.array([np.quantile(every[:, k][every[:, k] > 0], 0.8) for k in range(K)], np.float32)[:, None, None]
    lat = np.deg2rad(-90 + 180 * (np.arange(H) + 0.5) / H)
    area = np.cos(lat)[:, None] / np.cos(lat).mean() / W / H
    mean = lambda x: (x * area).sum((-2, -1))  # noqa: E731

    def turnover(path):
        """Shares of the area and of the deep pairs [D, K] along boards [N, M, D + 1, K, H, W] that begin with the start's."""
        deep = path >= cut
        was, is_ = deep[:, :, :-1], deep[:, :, 1:]
        h0, h1 = mean(was).mean((0, 1)), mean(is_).mean((0, 1))
        return {"held": h1.tolist(), "born": (mean(is_ & ~was).mean((0, 1)) / h1).tolist(), "gone": (mean(was & ~is_).mean((0, 1)) / h0).tolist()}

    def score(f, centred):
        """A forecast's boards [N, M, D', K, H, W] against the truth, by day and row."""
        D = f.shape[2]
        along = lambda x: alike(x, true[:, 1:D + 1], clim, off, mean).tolist()  # noqa: E731
        if f.shape[1] == 1:
            c = mean(np.abs(f[:, 0] - true[:, 1:D + 1])).mean(0)
        else:
            c = np.stack([mean(fair_crps(np.moveaxis(f[:, :, k], 1, 0), true[:, k + 1], centred=centred)).mean(0) for k in range(D)])
        s = np.stack([mean(fair_crps(np.moveaxis(near, 1, 0), true[:, k + 1])).mean(0) for k in range(D)])
        one = np.mean([along(f[:, i]) for i in range(f.shape[1])], 0).tolist()
        start = np.repeat(true[:, None, :1], f.shape[1], 1)
        return {"turnover": turnover(np.concatenate([start, f], 2)), "placed": along(f.mean(1)), "placed by one member": one, "crps": (c / s).tolist()}

    own = score(f, not a.independent)
    stayed = np.broadcast_to(true[:, None, :1], (N, 1, D, K, H, W))
    out = {"rows": ROWS, "cut": cut.ravel().tolist(), "days": D, "nature": turnover(true[:, None]), "forecast": own["turnover"], "placed": own["placed"],
           "placed by one member": own["placed by one member"], "stayed": score(stayed, False)["placed"], "crps": own["crps"], "beside": {}}
    for p in a.beside:
        out["beside"][os.path.basename(p).split(".")[0]] = score(np.load(p).astype(np.float32), False)
    json.dump(out, open(os.path.join(d, f"{w}_board.json"), "w"), indent=1)
    show = [k for k in (1, 2, 3, 5, 7, 9, 10) if k <= D]
    v = lambda x, r: " ".join(f"{np.asarray(x)[k - 1][r].mean():.2f}" if k <= len(x) else "   -" for k in show)  # noqa: E731
    print(f"{N} dates, {M} members; days {show}")
    for g, r in (("vorticity", slice(0, 6)), ("temperature", slice(6, 12))):
        for key in ("held", "born", "gone"):
            print(f"  {g:11s} {key:6s} nature {v(out['nature'][key], r)} | forecast {v(out['forecast'][key], r)}"
                  + "".join(f" | {n} {v(x['turnover'][key], r)}" for n, x in out["beside"].items()))
        print(f"  {g:11s} placed {v(out['placed'], r)}, one member {v(out['placed by one member'], r)} (the start's {v(out['stayed'], r)})"
              + "".join(f" | {n} {v(x['placed'], r)}" for n, x in out["beside"].items()))
        print(f"  {g:11s} CRPS over the season's {v(out['crps'], r)}" + "".join(f" | {n} {v(x['crps'], r)}" for n, x in out["beside"].items()))


if __name__ == "__main__":
    main()
