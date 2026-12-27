"""Baselines from WeatherBench2 on the core's own test: the same initial dates and the same daily-mean targets.

The core starts from the daily mean of a date d (00/06/12/18 UTC) and forecasts the daily means of d+1 … d+10. A WB2
forecast is taken from its 12 UTC run of date d (the analysis closest to the information in the core's daily mean) and
turned into the same targets: the forecast for day k is the mean of its values valid at 00, 06, 12 and 18 UTC of
d+k (leads 24k−12 … 24k+6 h). Where a model stops at 240 h (HRES, Pangu, GraphCast, Keisler) day 10 has three of the
four times; a 12-hourly model (NeuralGCM) has two (00, 12 UTC) every day. Each forecast is scored against the ERA5
mean of exactly the times it has, from the 6-hourly ERA5 of the same WB2 store (``data/era5_5p625_6h``).

    fetch:  python -I scripts/wb2_baselines.py fetch --year 2020 --out DIR [--models hres,pangu,...]
            → DIR/<model>.npz: fc [N, D, 2, lat, lon] (z500 m²/s², t850 K, lat S→N), times [D, 4] (valid times used)
    score:  python -I scripts/wb2_baselines.py score --year 2020 --dir DIR --out TABLE.json [--core NAME=MEAN.npy ...]
            → RMSE (cos-lat weights) and ACC (day-of-year climatology of $NCORE_CLIM_YEARS, default 2015–2017) of
              every model, persistence and climatology on the dates every model has; a core MEAN.npy is the
              [N, D, C, H, W] ensemble mean that scripts/ito_exchange.py keeps (daily-mean targets, all four times).

The data are public (gs://weatherbench2, read over HTTPS, no credentials). Only the chunks holding the 12 UTC runs of
the initial dates, the needed leads and the 500/850 hPa levels are read.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import time
import urllib.request

import numcodecs
import numpy as np

BUCKET = "https://storage.googleapis.com/weatherbench2/datasets/"
MODELS = {  # name → store (64x32 equiangular conservative), by year where the store is per year
    "hres": "hres/2016-2022-0012-64x32_equiangular_conservative.zarr",
    "ens_mean": "ifs_ens/2018-2022-64x32_equiangular_conservative_mean.zarr",
    "pangu": "pangu/2018-2022_0012_64x32_equiangular_conservative.zarr",
    "graphcast": {2018: "graphcast/2018/date_range_2017-11-16_2019-02-01_12_hours-64x32_equiangular_conservative.zarr",
                  2020: "graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours-64x32_equiangular_conservative.zarr"},
    "neuralgcm": {2020: "neuralgcm_deterministic/2020-64x32_equiangular_conservative.zarr"},
    "neuralgcm_ens_mean": {2020: "neuralgcm_ens/2020-64x32_equiangular_conservative_mean.zarr"},
    "keisler": {2020: "keisler/2020-64x32_equiangular_conservative.zarr"},
    "fuxi": {2020: "fuxi/2020-64x32_equiangular_conservative.zarr"},
}
VARS = {"z500": ("geopotential", 500), "t850": ("temperature", 850)}
DAYS = 10
HOURS = (0, 6, 12, 18)  # valid times of a daily mean
INIT_HOUR = 12  # hours after 00 UTC of the initial date; 24: the run of the next day's 00 UTC (``fetch --init-hour``)


def _get(url: str, retries: int = 6) -> bytes:
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            last = e
            time.sleep(2**k)
    raise RuntimeError(f"failed {url}: {last}")


def _decode(raw: bytes, za: dict) -> np.ndarray:
    data = numcodecs.get_codec(za["compressor"]).decode(raw) if za["compressor"] else raw
    return np.frombuffer(data, dtype=np.dtype(za["dtype"])).reshape(za["chunks"])


def _coord(store: str, meta: dict, name: str):
    za = meta[f"{name}/.zarray"]
    n, c = za["shape"][0], za["chunks"][0]
    vals = np.concatenate([_decode(_get(f"{store}/{name}/{i}"), za) for i in range((n + c - 1) // c)])[:n]
    return vals, meta.get(f"{name}/.zattrs", {})


def _hours_since(units: str) -> dt.datetime:
    # "hours since 2016-01-01" or "hours since 2016-01-01 00:00:00"
    ref = units.split("since", 1)[1].strip()
    return dt.datetime.fromisoformat(ref[:19] if len(ref) > 10 else ref)


def initial_dates(year: int, n_ics: int = 48, days: int = DAYS) -> list[dt.date]:
    """The initial dates of scripts/ito_exchange.py (--year, --n-ics, --days)."""
    ics = np.linspace(0, 365 - days - 1, n_ics).astype(int)
    return [dt.date(year, 1, 1) + dt.timedelta(days=int(i)) for i in ics]


def fetch(name: str, year: int, out: str, workers: int = 8, init_hour: int = INIT_HOUR) -> None:
    path = MODELS[name]
    path = path.get(year) if isinstance(path, dict) else path
    if path is None:
        print(f"{name}: no store for {year}")
        return
    store = BUCKET + path
    meta = json.loads(_get(store + "/.zmetadata"))["metadata"]
    tv, ta = _coord(store, meta, "time")
    t_ref = _hours_since(ta["units"])
    lead, la = _coord(store, meta, "prediction_timedelta")
    lead_h = lead.astype(np.int64) // (3600 * 10**9) if "units" not in la else lead.astype(np.int64)
    if la.get("units", "hours") != "hours" and "units" in la:
        raise ValueError(f"lead units {la['units']}")
    levels, _ = _coord(store, meta, "level")
    lat, _ = _coord(store, meta, "latitude")
    dates = initial_dates(year)
    # which valid times every forecast day has (same for every date)
    times = np.zeros((DAYS, 4), bool)
    want = {}  # (date i, day k, hour j) → lead index
    lead_pos = {int(h): j for j, h in enumerate(lead_h)}
    for k in range(1, DAYS + 1):
        for j, h in enumerate(HOURS):
            L = 24 * k + h - init_hour
            if L in lead_pos:
                times[k - 1, j] = True
    fc = np.full((len(dates), DAYS, len(VARS), len(lat), 64), np.nan, np.float32)
    tasks = {}  # chunk url → list of (out index, in-chunk index)
    for v, (wb_name, p) in enumerate(VARS.values()):
        za = meta[f"{wb_name}/.zarray"]
        dims = meta[f"{wb_name}/.zattrs"]["_ARRAY_DIMENSIONS"]
        lev_i = int(np.where(levels == p)[0][0])
        for i, d in enumerate(dates):
            init = dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=init_hour)
            hrs = (init - t_ref).total_seconds() / 3600
            ti = np.where(tv.astype(np.int64) == int(hrs))[0]
            if len(ti) == 0:
                continue  # the store has no run at this date
            ti = int(ti[0])
            for k in range(1, DAYS + 1):
                for j, h in enumerate(HOURS):
                    if not times[k - 1, j]:
                        continue
                    li = lead_pos[24 * k + h - init_hour]
                    idx = {"time": ti, "prediction_timedelta": li, "level": lev_i}
                    ck = [idx.get(dn, 0) // c if dn in idx else 0 for dn, c in zip(dims, za["chunks"])]
                    url = f"{store}/{wb_name}/" + ".".join(map(str, ck))
                    inner = tuple(idx[dn] % c if dn in idx else slice(None) for dn, c in zip(dims, za["chunks"]))
                    tasks.setdefault(url, (za, dims, []))[2].append(((i, k - 1, v, j), inner))
    acc = np.zeros((len(dates), DAYS, len(VARS), 4, len(lat), 64), np.float32)
    have = np.zeros((len(dates), DAYS, len(VARS), 4), bool)

    def run(item):
        url, (za, dims, items) = item
        chunk = _decode(_get(url), za)
        res = []
        for (i, k, v, j), inner in items:
            a = chunk[inner]  # remaining dims (longitude, latitude) in store order
            rest = [dn for dn, s in zip(dims, inner) if isinstance(s, slice)]
            if rest == ["longitude", "latitude"]:
                a = a.T
            res.append(((i, k, v, j), np.asarray(a, np.float32)))
        return res

    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for n, res in enumerate(ex.map(run, tasks.items())):
            for (i, k, v, j), a in res:
                acc[i, k, v, j] = a
                have[i, k, v, j] = True
            if n % 500 == 0:
                print(f"{name}: chunk {n}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
    if lat[0] > lat[-1]:
        acc = acc[..., ::-1, :]
    ok = have.all(axis=(2,))  # [N, D, 4]
    for i in range(len(dates)):
        for k in range(DAYS):
            sel = times[k]
            if ok[i, k][sel].all():
                fc[i, k] = acc[i, k][:, sel].mean(1)
    np.savez_compressed(os.path.join(out, f"{name}.npz"), fc=fc, times=times,
                        dates=np.array([d.isoformat() for d in dates]), store=path)
    print(f"{name}: {len(tasks)} chunks, {time.time() - t0:.0f} s, dates with a run {int(np.isfinite(fc[:, 0, 0, 0, 0]).sum())}",
          flush=True)


def _era5(data6h: str, year: int):
    st = np.load(os.path.join(data6h, "static.npz"))
    lev = list(st["levels"])
    arr = {}
    for v, (short, p) in zip(VARS, (("z", 500), ("t", 850))):
        a = [np.load(os.path.join(data6h, str(y), f"{short}.npy"), mmap_mode="r")[:, lev.index(p)]
             for y in (year, year + 1) if os.path.exists(os.path.join(data6h, str(y), f"{short}.npy"))]
        arr[v] = np.concatenate(a, 0)
    return arr, st["lat"]


def score(year: int, d: str, out: str, cores: list[str], data6h: str, data_daily: str) -> None:
    dates = initial_dates(year)
    era, lat = _era5(data6h, year)
    w = np.cos(np.deg2rad(lat))[:, None]
    w = w / w.mean()
    clim_years = [int(y) for y in os.environ.get("NCORE_CLIM_YEARS", "2015,2016,2017").split(",")]
    st = np.load(os.path.join(data_daily, "static.npz"))
    lev = list(st["levels"])
    clim = {}
    for v, (short, p) in zip(VARS, (("z", 500), ("t", 850))):
        a = np.stack([np.load(os.path.join(data_daily, str(y), f"{short}.npy"), mmap_mode="r")[:365, lev.index(p)]
                      for y in clim_years]).mean(0).astype(np.float64)
        pad = np.concatenate([a[-15:], a, a[:15]], 0)
        c = np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:]), pad], 0), 0)
        clim[v] = ((c[31:] - c[:-31]) / 31)[:365]

    def doy(day: dt.date) -> int:
        return min((day - dt.date(day.year, 1, 1)).days, 364)

    def truth(i: int, k: int, sel: np.ndarray) -> np.ndarray:
        day = dates[i] + dt.timedelta(days=k + 1)
        t0 = (day - dt.date(year, 1, 1)).days * 4
        return np.stack([era[v][[t0 + j for j in range(4) if sel[j]]].mean(0) for v in VARS])

    forecasts = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".npz"):
            z = np.load(os.path.join(d, f))
            forecasts[f[:-4]] = (z["fc"], z["times"])
    all4 = np.ones((DAYS, 4), bool)
    ic = np.stack([np.stack([era[v][(dd - dt.date(year, 1, 1)).days * 4:(dd - dt.date(year, 1, 1)).days * 4 + 4].mean(0)
                             for v in VARS]) for dd in dates])
    forecasts["persistence"] = (np.repeat(ic[:, None], DAYS, 1), all4)
    forecasts["climatology"] = (np.stack([np.stack([np.stack([clim[v][doy(dd + dt.timedelta(days=k + 1))] for v in VARS])
                                                     for k in range(DAYS)]) for dd in dates]).astype(np.float32), all4)
    ch = {"z500": 3 * 13 + lev.index(500), "t850": 2 * 13 + lev.index(850)}  # CHANNELS u, v, t, z, q × 13 levels, sp
    for spec in cores:
        name, path = spec.split("=", 1)
        m = np.load(path, mmap_mode="r")  # [N, D, C, H, W]
        forecasts[name] = (np.stack([m[:, :DAYS, ch[v]] for v in VARS], 2).astype(np.float32), all4)
    ok = np.ones(len(dates), bool)
    for fc, _ in forecasts.values():
        ok &= np.isfinite(fc).all(axis=(1, 2, 3, 4))
    res = {"year": year, "dates": [dd.isoformat() for i, dd in enumerate(dates) if ok[i]],
           "dates_left_out": [dd.isoformat() for i, dd in enumerate(dates) if not ok[i]],
           "init": f"{INIT_HOUR:02d} UTC run of the initial date for WB2 models; the core starts from its daily mean",
           "models": {}}
    for name, (fc, times) in forecasts.items():
        rm = {v: [] for v in VARS}
        acc = {v: [] for v in VARS}
        mse_d = {v: [] for v in VARS}  # [lead][date]: for paired / bootstrap comparisons between models and years
        for k in range(DAYS):
            for vi, v in enumerate(VARS):
                se, num, den1, den2 = [], [], [], []
                for i in np.where(ok)[0]:
                    tr = truth(i, k, times[k])[vi]
                    c = clim[v][doy(dates[i] + dt.timedelta(days=k + 1))]
                    e = fc[i, k, vi] - tr
                    se.append((w * e**2).mean())
                    fa, ta = fc[i, k, vi] - c, tr - c
                    fa, ta = fa - (w * fa).mean(), ta - (w * ta).mean()
                    num.append((w * fa * ta).mean())
                    den1.append((w * fa**2).mean())
                    den2.append((w * ta**2).mean())
                rm[v].append(float(np.sqrt(np.mean(se))))
                mse_d[v].append([round(float(x), 3) for x in se])
                acc[v].append(float(np.mean(np.array(num) / np.sqrt(np.array(den1) * np.array(den2) + 1e-30))))
        res["models"][name] = {"rmse": rm, "acc": acc, "times_per_day": times.sum(1).tolist(), "mse_by_date": mse_d}
        print(f"{name:20s} z500 " + " ".join(f"{x:6.0f}" for x in rm["z500"]) + "  t850 " +
              " ".join(f"{x:5.2f}" for x in rm["t850"]) + f"  ACC z500 d5/d10 {acc['z500'][4]:.3f}/{acc['z500'][9]:.3f}",
              flush=True)
    json.dump(res, open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--year", type=int, default=2020)
    f.add_argument("--out", required=True)
    f.add_argument("--models", default=",".join(MODELS))
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--init-hour", type=int, default=INIT_HOUR, choices=[12, 24], help="24: the run of the next day's 00 UTC")
    s = sub.add_parser("score")
    s.add_argument("--year", type=int, default=2020)
    s.add_argument("--dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--core", nargs="*", default=[], metavar="NAME=MEAN.npy")
    s.add_argument("--data6h", default="data/era5_5p625_6h")
    s.add_argument("--data", default="data/era5_5p625_daily")
    a = ap.parse_args()
    if a.cmd == "fetch":
        os.makedirs(a.out, exist_ok=True)
        for name in a.models.split(","):
            if not os.path.exists(os.path.join(a.out, f"{name}.npz")):
                fetch(name, a.year, a.out, a.workers, a.init_hour)
    else:
        score(a.year, a.dir, a.out, a.core, a.data6h, a.data)


if __name__ == "__main__":
    main()
