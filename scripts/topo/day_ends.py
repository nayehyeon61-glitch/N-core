"""A forecast at whole days after its start, beside what others publish on the 5.625° grid (design.md §65.39).

A world that hands out the mean of the day is scored on means of the day, which are smoother than the state of an hour and on average nine
hours closer to the start than their number says. Published forecasts are scored on the state of one hour. ``ito_exchange.py --save-ends``
keeps the state at the end of every day: 18 UTC, exactly 24 k hours after the start. This scores it against ERA5 of that hour: the rmse of
the ensemble mean with the area of the cells as weights, over all dates, the members' own, their spread and the (fair) CRPS.

The core has no sun that moves and sets out from states without what 18 UTC has of its own in every year, the tides and the warmth of the hour
(``hourly.py starts --calm``). What it says of 18 UTC is its state and that standing part; to put it on the forecast or to take it off the
analysis is the same, and the starts of the days are such analyses.

Beside it for the height of 500 hPa and the temperature of 850 hPa: Nguyen et al. 2023 (ClimaX, arXiv:2301.10343), table 10, for the
years 2017–2018: networks fitted on about 37 years of ERA5 on this grid, and ECMWF's IFS scored on it.

    python scripts/topo/day_ends.py runs/topo/w3f_2017:w3f [DIR:world …]
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIELD = {"z500": ("z", 500), "t850": ("t", 850), "u250": ("u", 250), "q700": ("q", 700), "sp": ("sp", None)}
OTHERS = {"z500": {"ClimaX": {1: 96, 3: 244, 5: 440, 7: 599}, "ResNet": {1: 87, 3: 305, 5: 614, 7: 807}, "IFS": {1: 51, 3: 152, 5: 331, 7: 549}},
          "t850": {"ClimaX": {1: 1.11, 3: 1.59, 5: 2.23, 7: 2.77}, "ResNet": {1: 1.26, 3: 1.90, 5: 2.86, 7: 3.51}, "IFS": {1: 0.87, 3: 1.34, 5: 2.01, 7: 2.82}}}


def analysis(starts, name, days, levels):
    """[n, lat, lon] of ERA5 at 18 UTC of the ``days``, without that hour's standing part."""
    f, p = FIELD[name]
    out = []
    for d in days:
        a = np.load(os.path.join(starts, str(d.year), f"{f}.npy"), mmap_mode="r")[d.timetuple().tm_yday - 1]
        out.append(np.asarray(a if p is None else a[levels.index(p)], np.float64))
    return np.stack(out)


def scores(x, y, w):
    """Over the dates of the members x [N, M, H, W] and the truth y [N, H, W]: (rmse of the mean, of a member, spread, CRPS)."""
    M = x.shape[1]
    s = np.sort(x, 1) * (2 * np.arange(1, M + 1) - M - 1).reshape(1, M, 1, 1)
    pair = s.sum(1) / (M * (M - 1)) if M > 1 else 0.0
    a = lambda v: float((v * w).mean())  # noqa: E731
    return a((x.mean(1) - y) ** 2) ** 0.5, a(((x - y[:, None]) ** 2).mean(1)) ** 0.5, a(x.var(1, ddof=1)) ** 0.5 if M > 1 else 0.0, a(np.abs(x - y[:, None]).mean(1) - pair)


def main():
    starts = os.environ.get("NCORE_STARTS", os.path.join(ROOT, "data/era5_5p625_18utc_calm"))
    st = np.load(os.path.join(starts, "static.npz"))
    levels, w = [int(p) for p in st["levels"]], np.cos(np.deg2rad(st["lat"].astype(float)))[:, None]
    w = w / w.mean()
    for run in sys.argv[1:]:
        d, world = run.rsplit(":", 1)
        dates = [dt.date.fromisoformat(x) for x in json.load(open(os.path.join(d, "result.json")))["meta"]["dates"]]
        x = np.load(os.path.join(d, f"{world}.ends.npy"), mmap_mode="r")  # [N, M, D, K, H, W]
        D, out = x.shape[2], {}
        print(f"{world}, {dates[0].year}: {len(dates)} starts at 18 UTC, {x.shape[1]} members; hours after the start " + " ".join(f"{24 * k:6d}" for k in range(1, D + 1)))
        for c, name in enumerate(list(FIELD)[: x.shape[3]]):
            r = np.array([scores(np.asarray(x[:, :, k, c], np.float64), analysis(starts, name, [t + dt.timedelta(days=k + 1) for t in dates], levels), w) for k in range(D)]).T
            out[name] = dict(zip(("rmse_mean", "rmse_member", "spread", "crps"), r.tolist()))
            u, f = (1e3, "6.3f") if name == "q700" else (1, "6.2f" if name in ("t850", "u250") else "6.0f")
            for what, v in out[name].items():
                print(f"  {name:5s} {what:12s} " + " ".join(format(u * q, f) for q in v))
            for who, q in OTHERS.get(name, {}).items():
                print(f"  {name:5s} {who:12s} " + " ".join(format(q[k], f) if k in q else "     -" for k in range(1, D + 1)))
        json.dump(out, open(os.path.join(d, f"{world}_ends.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
