"""10-day forecast with the Riemannian core, the hybrids and the Kalman graph blend (design.md §19).

    # Kalman graph of the best worlds (design.md §22.11: hybrid v3, hybrid v4 + Π field (4 members), core v6
    # (4 members), climatology; ensemble worlds give their members' mean):
    python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --out forecast_20180701.nc
    # the previous graph (v3 + v4 + E2 core + climatology, deterministic, about 3× cheaper):
    python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 \
        --blend docs/results/kalman_graph_v2/kalman_blend.pt

    # one world only, e.g. the pure core or a hybrid checkpoint (no blend):
    python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --worlds core=core --no-blend
    python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 \
        --worlds v4=docs/results/papers/hybrid_v4_daily_checkpoint.pt --no-blend

Output: NetCDF (xarray) with dims (world, time, lead, level, lat, lon) for u, v, t, z, q and (world, time, lead, lat,
lon) for sp; the world "kalman" is the blend. When the data directory holds the valid dates, the z500 / t850 RMSE of
every world is printed (--score).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.forecast import VARS, Forecaster, KalmanBlend, rmse  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_BLEND = os.path.join(ROOT, "docs", "results", "kalman_graph_v3", "kalman_blend.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/era5_5p625_daily", help="daily-mean ERA5 (ncore.data.daily_mean)")
    ap.add_argument("--date", nargs="+", required=True, help="initial dates YYYY-MM-DD (daily means)")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--blend", default=DEFAULT_BLEND, help="Kalman graph weights (scripts/kalman_fit.py)")
    ap.add_argument("--no-blend", action="store_true", help="run the given worlds only")
    ap.add_argument("--worlds", nargs="*", default=None, metavar="NAME=SPEC",
                    help="SPEC: core | core:{JSON} | clim | hybrid checkpoint .pt (default: the blend file's worlds)")
    ap.add_argument("--out", default=None, help="NetCDF output (default forecast_<first date>.nc)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NCORE_THREADS", 4)))
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    kg = None if a.no_blend else KalmanBlend.load(a.blend)
    if a.worlds:
        specs = dict(w.split("=", 1) for w in a.worlds)
    elif kg is not None:  # the blend file's worlds, checkpoint paths relative to the repository
        def resolve(s):  # a checkpoint path (optionally "|{JSON}") relative to the repository; other specs as they are
            path, bar, extra = s.partition("|")
            return os.path.join(ROOT, path) + bar + extra if path.endswith(".pt") and not os.path.isabs(path) else s
        specs = {n: resolve(s) for n, s in kg.specs.items()}
    else:
        ap.error("--no-blend needs --worlds")
    t0 = time.time()
    fc = Forecaster(a.data, specs)
    print(f"worlds {list(specs)} built in {time.time() - t0:.0f}s", flush=True)
    x0, ts = fc.initial_state(a.date)
    # an ensemble world (core5x4, a hybrid with "members" in its Π field, ...) runs its members per date and gives
    # their mean; the Π field starts from yesterday's residual where the day before is on disk
    warm = fc.pi_warm_start(x0, ts, ensemble=True)
    if warm:
        print(f"Π field of {warm} started from yesterday's residual", flush=True)
    worlds = fc.run(x0, ts, a.days, log=lambda s: print(s, f"{time.time() - t0:.0f}s", flush=True), ensemble=True)
    if fc.members_out:
        print("ensemble means of", {n: m.shape[1] for n, m in fc.members_out.items()}, "members", flush=True)
    if any(fc.failed.values()):
        print("blown-up samples continued as climatology:", fc.failed)
    if kg is not None:
        worlds["kalman"] = kg(worlds)

    if not a.no_score:
        truth = fc.truth(ts, a.days)
        if truth is not None:
            L = fc.L
            for v, p in (("z", 500), ("t", 850)):
                c = VARS.index(v) * L + fc.levels.index(p)
                print(f"{v}{p} RMSE by lead (days 1..{a.days}):")
                for n, x in worlds.items():
                    print(f"  {n:>8s}", " ".join(f"{e:7.1f}" if v == "z" else f"{e:5.2f}" for e in rmse(x, truth, fc.lat)[:, c]))

    import xarray as xr  # noqa: E402

    names = list(worlds)
    arr = np.stack([worlds[n] for n in names])  # [K, N, D, C, H, W]
    L = fc.L
    coords = {"world": names, "time": [np.datetime64(int(float(t)), "s").astype("datetime64[ns]") for t in ts],
              "lead": np.arange(1, a.days + 1), "level": fc.levels, "lat": fc.lat, "lon": fc.lon}
    dv = {v: (("world", "time", "lead", "level", "lat", "lon"), arr[:, :, :, i * L:(i + 1) * L]) for i, v in enumerate(VARS)}
    dv["sp"] = (("world", "time", "lead", "lat", "lon"), arr[:, :, :, 5 * L])
    ds = xr.Dataset(dv, coords=coords)
    ds["lead"].attrs["units"] = "days"
    for v, u in (("u", "m/s"), ("v", "m/s"), ("t", "K"), ("z", "m2/s2"), ("q", "kg/kg"), ("sp", "Pa")):
        ds[v].attrs["units"] = u
    ds.attrs["description"] = "N-core forecast: Riemannian core, hybrids and the Kalman graph blend ('kalman')"
    out = a.out or f"forecast_{a.date[0].replace('-', '')}.nc"
    ds.to_netcdf(out)
    print("wrote", out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
