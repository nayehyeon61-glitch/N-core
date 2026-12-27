#!/usr/bin/env python
"""The one-time exam of a world on a year (design.md §65.74): z500 and t850 rmse of the members' mean beside the public
forecasts of WeatherBench 2 on the same dates against the same analyses, and beside the climate of other years.

  python -I scripts/topo/exam_score.py --core DIR:world [DIR:world …] --year 2020 --base runs/verify/wb2_12
         --base-next runs/verify/wb2_24 --out exam.json

``--core``: runs of scripts/ito_exchange.py with --save-fields z500 t850 …, whose dates together are those of
scripts/wb2_baselines.py ``initial_dates``. ``--base``: forecasts of the 12 UTC run of the start's date (``fetch``); ``--base-next``:
of the 00 UTC run after it (``fetch --init-hour 24``). The core sets out at 18 UTC, half way between the two, so the mean of
their square errors stands for a forecast at the core's own lead. A forecast that lacks an hour of a day is compared with the
mean of the analyses at the hours it has. Intervals: circular blocks of four neighbouring dates, drawn 10 000 times.
"""
import argparse
import datetime as dt
import json
import os

import numpy as np

VARS = (("z500", "z", 500), ("t850", "t", 850))
D = 10


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", nargs="*", default=[], help="DIR:world")
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-next", default="")
    ap.add_argument("--six", default="data/era5_5p625_6h")
    ap.add_argument("--daily", default="data/era5_5p625_daily")
    ap.add_argument("--climate", type=int, nargs="+", default=[2005, 2006, 2007, 2008, 2013, 2014, 2015, 2016, 2017, 2018, 2019])
    ap.add_argument("--leave-out", nargs="*", default=["2020-12-20"], help="dates that the public forecasts do not have")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.year in a.climate:
        ap.error("the climate must not hold the judged year")

    st = np.load(os.path.join(a.daily, "static.npz"))
    lev = [int(p) for p in st["levels"]]
    w = np.cos(np.deg2rad(st["lat"]))
    w = (w / w.mean())[:, None]
    ks = [lev.index(p) for _, _, p in VARS]
    six = [np.load(os.path.join(a.six, str(a.year), f"{s}.npy"), mmap_mode="r")[:, k] for (_, s, _), k in zip(VARS, ks)]
    mse = {}  # name → [dates, days, vars]

    files = sorted(f[:-4] for f in os.listdir(a.base) if f.endswith(".npz"))
    dates = [str(x) for x in np.load(os.path.join(a.base, files[0] + ".npz"))["dates"]]
    day0 = [(dt.date.fromisoformat(x) - dt.date(a.year, 1, 1)).days for x in dates]

    def truth(i, k, sel):
        n = 4 * (day0[i] + k + 1)
        return np.stack([x[[n + j for j in range(4) if sel[j]]].astype(np.float64).mean(0) for x in six])

    whole = np.stack([[truth(i, k, [1, 1, 1, 1]) for k in range(D)] for i in range(len(dates))])

    def error(fc, times=None):
        e = np.full((len(dates), D, len(VARS)), np.nan)
        for i in range(len(dates)):
            for k in range(D):
                y = whole[i, k] if times is None or times[k].all() else truth(i, k, times[k])
                e[i, k] = (w * (fc[i, k] - y) ** 2).mean((-1, -2))
        return e

    for root, tag in ((a.base, ""), (a.base_next, " +12h")):
        for f in sorted(os.listdir(root)) if root else []:
            if f.endswith(".npz"):
                z = np.load(os.path.join(root, f))
                assert [str(x) for x in z["dates"]] == dates
                mse[f[:-4] + tag] = error(z["fc"], z["times"])
    for name in [n for n in mse if n + " +12h" in mse]:
        mse[name + " same lead"] = (mse[name] + mse[name + " +12h"]) / 2

    clim = np.zeros((len(dates), D, len(VARS)) + whole.shape[-2:])
    for y in a.climate:
        for v, ((_, s, _), k) in enumerate(zip(VARS, ks)):
            x = np.load(os.path.join(a.daily, str(y), f"{s}.npy"), mmap_mode="r")[:, k]
            for i, d in enumerate(dates):
                for j in range(D):
                    q = (dt.date.fromisoformat(d) + dt.timedelta(days=j + 1)).timetuple().tm_yday - 1
                    clim[i, j, v] += x[max(q - 10, 0) : q + 11].mean(0) / len(a.climate)
    mse["climate"] = error(clim)

    if a.core:
        got, spread = {}, {}
        for spec in a.core:
            root, world = spec.rsplit(":", 1)
            f = np.load(os.path.join(root, f"{world}.fields.npy"), mmap_mode="r")  # [dates, members, days, variables, lat, lon]
            for i, d in enumerate(json.load(open(os.path.join(root, "result.json")))["meta"]["dates"]):
                x = f[i, :, :D, : len(VARS)].astype(np.float64)
                got[d], spread[d] = x.mean(0), (w * x.var(0, ddof=1)).mean((-1, -2))
        assert sorted(got) == dates, "the core's dates are not those of the public forecasts"
        mse["core"] = error(np.stack([got[d] for d in dates]))
        width = np.stack([spread[d] for d in dates])

    ok = np.array([d not in a.leave_out for d in dates])
    n = int(ok.sum())
    rng = np.random.default_rng(0)
    first = rng.integers(0, n, (10000, -(-n // 4)))
    draw = ((first[..., None] + np.arange(4)) % n).reshape(len(first), -1)[:, :n]
    res = {"year": a.year, "dates": [d for d, o in zip(dates, ok) if o], "left out": [d for d, o in zip(dates, ok) if not o],
           "climate of": a.climate, "models": {}}
    for name, e in mse.items():
        r = {"mse_by_date": np.round(e, 5).tolist()}
        for v, (var, _, _) in enumerate(VARS):
            m = e[ok][..., v]
            s = {"rmse": np.sqrt(m.mean(0)).tolist()}
            if "core" in mse and name != "core":  # the core against it, in per cent of its rmse
                c = mse["core"][ok][..., v]
                q = np.sqrt(c[draw].mean(1) / m[draw].mean(1)) - 1
                s["core_against_it"] = {"percent": (100 * (np.sqrt(c.mean(0) / m.mean(0)) - 1)).tolist(),
                                        "interval": (100 * np.nanpercentile(q, [2.5, 97.5], axis=0)).T.tolist()}
            r[var] = s
        res["models"][name] = r
    if "core" in mse:
        res["models"]["core"]["all dates"] = {v[0]: np.sqrt(mse["core"].mean(0))[:, j].tolist() for j, v in enumerate(VARS)}
        res["models"]["core"]["variance over square error"] = {
            v[0]: (width[ok].mean(0) / mse["core"][ok].mean(0))[:, j].tolist() for j, v in enumerate(VARS)}
        res["lost dates"] = [d for d, x in zip(dates, np.isfinite(mse["core"]).all((1, 2))) if not x]
    json.dump(res, open(a.out, "w"), indent=1)

    leads = [0, 1, 2, 4, 6, 9]
    for v, (var, _, _) in enumerate(VARS):
        print(f"{var}: rmse on days 1 2 3 5 7 10 | the core against it, % (95 %)   [{n} dates]")
        for name in sorted(mse, key=lambda x: np.nan_to_num(np.sqrt(mse[x][ok][:, 4, v].mean()), nan=1e9)):
            s = res["models"][name][var]
            row = " ".join(f"{s['rmse'][k]:7.1f}" if v == 0 else f"{s['rmse'][k]:7.2f}" for k in leads)
            if "core_against_it" in s:
                q = s["core_against_it"]
                row += " | " + "  ".join(f"{q['percent'][k]:+.0f} ({q['interval'][k][0]:+.0f} {q['interval'][k][1]:+.0f})" for k in leads)
            print(f"  {name:30s}{row}")


if __name__ == "__main__":
    main()
