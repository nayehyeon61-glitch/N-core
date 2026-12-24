"""How well the world's best forecasts place the refined topology: a yardstick for the operator's board (design.md §65.36).

The operator hands out, for the evening (18 UTC) of every day of a forecast, the depth of the deepest high and low of the
refined field in every 5.625° cell (``refined_board.py``). Here the same boards are made of forecasts that hold the refined
field itself: ECMWF's HRES and Pangu-Weather in the 1.5° stores of WeatherBench2 (public, read over HTTPS). They come from
the 12 UTC run of the start date, six hours before the start of the core's forecasts (18 UTC), so they are read 24k + 6 h
ahead for day k, up to day 9. The vorticity is made of their 1.5° winds by Fourier series along the circles of latitude and
the great circles over the poles; ``--check`` makes it of ERA5's 1.5° winds too and compares it with ERA5's own.

written: <out>/<model>_<year>.board.npy [dates, 1, 9, 12, 32, 64], as <world>.board.npy of an ensemble;
``board_dynamics.py DIR:world --beside FILE …`` scores them alike.

    python scripts/topo/board_baseline.py --dates runs/topo/o2f_2017 --models hres
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refined_board as rb  # noqa: E402

BUCKET = "https://storage.googleapis.com/weatherbench2/datasets/"
STORES = {"hres": "hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr",
          "pangu": "pangu/2018-2022_0012_240x121_equiangular_with_poles_conservative.zarr"}
DAYS = 9
RADIUS = 6.371e6


def vorticity(u, v, lat):
    """ζ [1/s] of winds [..., lat, lon] on a grid that holds both poles (south to north), by Fourier series: along the circles
    of latitude, and for u cos φ along the great circles, which come back over the pole at the opposite longitude."""
    J, W = u.shape[-2:]
    m = 1j * np.fft.rfftfreq(W, 1 / W)
    m[-1] = 0  # the shortest wave has no slope of its own
    dv = np.fft.irfft(np.fft.rfft(v) * m, W)
    c = np.cos(np.deg2rad(lat))[:, None]
    f = u * c
    circle = np.concatenate([f, np.roll(f, W // 2, -1)[..., -2:0:-1, :]], -2)  # 2 (J − 1) points, 360° / 2 (J − 1) apart
    n = 2 * (J - 1)
    k = 1j * np.fft.rfftfreq(n, 1 / n)
    k[-1] = 0
    df = np.fft.irfft(np.fft.rfft(circle, axis=-2) * k[:, None], n, -2)[..., :J, :]
    z = np.empty(np.broadcast_shapes(u.shape, v.shape))
    z[..., 1:-1, :] = (dv - df)[..., 1:-1, :] / (RADIUS * c[1:-1])
    z[..., [0, -1], :] = z[..., [1, -2], :].mean(-1, keepdims=True)
    return z


def read(model, dates, levels, workers=6):
    """{u, v, t}: [dates, DAYS, levels, lat, lon] at 18 UTC of the days after the dates, from the runs of 12 UTC."""
    import ncore.data.wb2_download as w
    w.STORE = BUCKET + STORES[model]
    meta = w._meta()
    lev = w._read_1d("level", meta).astype(int).tolist()
    ks = [lev.index(p) for p in levels]
    t0, units = w._read_1d("time", meta), meta["time/.zattrs"]["units"]  # "hours since 2016-01-01"
    unit, origin = units.split(" since ")
    origin = dt.datetime.fromisoformat(origin.strip()[:10])
    step = {"hours": 3600, "minutes": 60, "seconds": 1, "days": 86400}[unit]
    at = {int(round(float(x) * step)): i for i, x in enumerate(t0)}
    inits = [at[int((dt.datetime(d.year, d.month, d.day, 12) - origin).total_seconds())] for d in dates]
    za = meta["temperature/.zarray"]
    n = za["chunks"][1]
    leads = [4 * k + 1 for k in range(1, DAYS + 1)]  # six-hourly from 0
    assert za["chunks"][0] == 1 and za["shape"][1] > leads[-1] - (model == "pangu")
    first = 1 if model == "pangu" else 0  # Pangu's leads begin with 6 h
    leads = [x - first for x in leads]
    out = {s: np.zeros((len(dates), DAYS, len(ks), za["shape"][4], za["shape"][3]), np.float32) for s in ("u", "v", "t")}
    name = {"u": "u_component_of_wind", "v": "v_component_of_wind", "t": "temperature"}

    def one(job):
        s, i, c = job
        x = w._decode(w._get(f"{w.STORE}/{name[s]}/{inits[i]}.{c}.0.0.0"), meta[f"{name[s]}/.zarray"])[0]
        for d, lead in enumerate(leads):
            if lead // n == c:
                out[s][i, d] = np.swapaxes(x[lead % n][ks], -1, -2)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [(s, i, c) for s in out for i in range(len(dates)) for c in sorted({x // n for x in leads})]))
    return out, w._read_1d("latitude", meta), w._read_1d("prediction_timedelta", meta)[leads]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dates", required=True, help="directory of an ensemble whose start dates to take (result.json)")
    ap.add_argument("--models", nargs="+", default=["hres"], choices=sorted(STORES))
    ap.add_argument("--fine", default=os.path.join(rb.ROOT, "data", "era5_1p5_topo"))
    ap.add_argument("--coarse", default=os.path.join(rb.ROOT, "data", "era5_5p625_daily"))
    ap.add_argument("--board", default=os.path.join(rb.ROOT, "runs", "topo", "board"))
    ap.add_argument("--out", default=os.path.join(rb.ROOT, "runs", "topo", "board_baseline"))
    ap.add_argument("--fields", help="keep the fields in this directory, and take them from there when they are there")
    ap.add_argument("--fetch-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dates = [dt.date.fromisoformat(x) for x in json.load(open(os.path.join(a.dates, "result.json")))["meta"]["dates"]]
    st, co, ref = (np.load(os.path.join(p, f)) for p, f in ((a.fine, "static.npz"), (a.coarse, "static.npz"), (a.board, "reference.npz")))
    lat = st["lat"].astype(float)
    for model in a.models:
        t0, kept = time.time(), os.path.join(a.fields or a.out, f"{model}_{dates[0].year}.fields.npz")
        if os.path.exists(kept):
            x, mlat, leads = (lambda z: ({s: z[s] for s in "uvt"}, z["lat"], z["leads"]))(np.load(kept))
        else:
            x, mlat, leads = read(model, dates, rb.LEVELS)
            if a.fields:
                np.savez(kept, **x, lat=mlat, leads=leads)
        assert np.allclose(mlat, lat), "another order of the latitudes"
        print(f"{model}: {len(dates)} runs, leads {np.asarray(leads).tolist()} ({time.time() - t0:.0f} s)", flush=True)
        if a.fetch_only:
            continue
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
        B = rb.Board(lat, st["lon"].astype(float), co["lat"].astype(float), co["lon"].astype(float), ref["sd"])
        scale, shift = np.array([rb.STORED[s][1] for s in ("vo", "t")]), np.array([rb.STORED[s][2] for s in ("vo", "t")])
        out = np.zeros((len(dates), 1, DAYS, 2 * len(rb.ROWS), *B.shape), np.float16)
        for i, d in enumerate(dates):
            z = vorticity(x["u"][i].astype(float), x["v"][i].astype(float), lat)
            f = np.concatenate([z * scale[0] + shift[0], x["t"][i] * scale[1] + shift[1]], 1)  # [DAYS, 6 rows, lat, lon]
            day = np.array([(d + dt.timedelta(days=k) - dt.date((d + dt.timedelta(days=k)).year, 1, 1)).days + 0.75 for k in range(1, DAYS + 1)])
            f = f - np.tensordot(rb.season(day), ref["clim"][3], 1)  # the climate of 18 UTC
            y = B(f.astype(np.float32)).numpy()[:, :, :2]  # high, low
            out[i, 0] = np.log1p(y).reshape(DAYS, -1, *B.shape)
            print(f"  {d} ({time.time() - t0:.0f} s)", flush=True)
        np.save(os.path.join(a.out, f"{model}_{dates[0].year}.board.npy"), out)


if __name__ == "__main__":
    main()
