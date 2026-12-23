"""How the combination of the refined field's persistent pairs changes in time inside a forecast (design.md §65.32).

The operator carries the board, ln(1 + depth) of the deepest high and low pair of the 1.5° field in every 5.625° cell for
vorticity and temperature at three levels, from one day to the next: only the first day's comes from an analysis
(``ito_exchange.py --save-fields`` keeps it, <world>.board.npy [dates, members, days, 12, lat, lon]). Beside the board of
the analyses at the same hours:

  held     share of the area with a deep pair (deeper than four fifths of the pairs of 2013–2016) on day k
  born     share of those deep pairs that were not there the day before
  gone     share of the deep pairs of the day before that are not there any more
  placed   correlation of the members' mean board with the true one, both without the season's mean; beside it that of the
           board of the start, as if the pairs stayed where they were
  CRPS     (fair) over that of boards of the same season in the years 2013–2016; 1 = no more than the season tells

A topology that stays on nature's attractor holds, bears and loses as many as nature does on every day of the forecast.

    python scripts/topo/board_dynamics.py runs/topo/o1_2017:o1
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="DIR:world")
    ap.add_argument("--board", default="runs/topo/board")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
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
    clim = near.mean(1)
    every = np.concatenate([dn.board_channels(q, [dt.date(y, 1, 1) + dt.timedelta(days=int(s)) for s in range(0, 360, 6)], 0, ("high", "low")) for y in a.train])
    cut = np.array([np.quantile(every[:, k][every[:, k] > 0], 0.8) for k in range(K)], np.float32)[:, None, None]
    lat = np.deg2rad(-90 + 180 * (np.arange(H) + 0.5) / H)
    area = np.cos(lat)[:, None] / np.cos(lat).mean() / W / H
    mean = lambda x: (x * area).sum((-2, -1))  # noqa: E731
    path = np.concatenate([np.repeat(true[:, None, :1], M, 1), f], 2)
    out = {"rows": ROWS, "cut": cut.ravel().tolist(), "days": D}
    for name, x in (("nature", true[:, None]), ("forecast", path)):
        deep = x >= cut
        was, is_ = deep[:, :, :-1], deep[:, :, 1:]
        h0, h1 = mean(was).mean((0, 1)), mean(is_).mean((0, 1))  # [D, K]
        out[name] = {"held": h1.tolist(), "born": (mean(is_ & ~was).mean((0, 1)) / h1).tolist(), "gone": (mean(was & ~is_).mean((0, 1)) / h0).tolist()}
    y, m = true[:, 1:] - clim[:, None], f.mean(1) - clim[:, None]
    along = lambda y, m: (mean(y * m).sum(0) / np.sqrt(mean(y * y).sum(0) * mean(m * m).sum(0))).tolist()  # noqa: E731
    out["placed"], out["stayed"] = along(y, m), along(y, np.broadcast_to(true[:, :1] - clim[:, None], y.shape))
    c = np.stack([mean(fair_crps(np.moveaxis(f[:, :, k], 1, 0), true[:, k + 1], centred=True)).mean(0) for k in range(D)])
    s = np.stack([mean(fair_crps(np.moveaxis(near, 1, 0), true[:, k + 1])).mean(0) for k in range(D)])
    out["crps"] = (c / s).tolist()
    json.dump(out, open(os.path.join(d, f"{w}_board.json"), "w"), indent=1)
    show = [k for k in (1, 2, 3, 5, 7, 10) if k <= D]
    v = lambda x, r: " ".join(f"{np.asarray(x)[k - 1][r].mean():.2f}" for k in show)  # noqa: E731
    print(f"{N} dates, {M} members; days {show}")
    for g, r in (("vorticity", slice(0, 6)), ("temperature", slice(6, 12))):
        for key in ("held", "born", "gone"):
            print(f"  {g:11s} {key:6s} nature {v(out['nature'][key], r)} | forecast {v(out['forecast'][key], r)}")
        print(f"  {g:11s} placed {v(out['placed'], r)} (the start's {v(out['stayed'], r)}) | CRPS over the season's {v(out['crps'], r)}")


if __name__ == "__main__":
    main()
