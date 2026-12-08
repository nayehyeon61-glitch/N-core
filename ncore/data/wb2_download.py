"""Download ERA5 5.625° (64x32) or 2.8125° (128x64, ``--grid 128x64``) equiangular conservative 6-hourly fields from the public
WeatherBench2 Zarr store over plain HTTPS, chunk by chunk, into one ``.npy`` per variable and year.

No credentials are needed. Layout written::

    <out>/<year>/<var>.npy      float32, [T, L, lat, lon] (pressure-level) or [T, lat, lon]
    <out>/static.npz            geopotential_at_surface, land_sea_mask, lat, lon, levels

Latitude order is south to north (as stored by WB2), longitude 0..354.375 east.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import urllib.request

import numcodecs
import numpy as np

BASE = "https://storage.googleapis.com/weatherbench2/datasets/era5/"
STORES = {  # --grid → WB2 store (128x64 only exists in the 1959-2022 release)
    "64x32": BASE + "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr",
    "128x64": BASE + "1959-2022-6h-128x64_equiangular_conservative.zarr",
}
STORE = STORES["64x32"]
LEVEL_VARS = {
    "geopotential": "z",
    "temperature": "t",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "specific_humidity": "q",
}
SURFACE_VARS = {"surface_pressure": "sp", "2m_temperature": "t2m"}
STATIC_VARS = ["geopotential_at_surface", "land_sea_mask"]


def _get(url: str, retries: int = 5) -> bytes:
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccup: back off and retry
            last = e
            import time

            time.sleep(2**k)
    raise RuntimeError(f"failed {url}: {last}")


def _meta() -> dict:
    return json.loads(_get(STORE + "/.zmetadata"))["metadata"]


def _decode(raw: bytes, zarray: dict) -> np.ndarray:
    codec = numcodecs.get_codec(zarray["compressor"])
    arr = np.frombuffer(codec.decode(raw), dtype=np.dtype(zarray["dtype"]))
    return arr.reshape(zarray["chunks"])


def _read_1d(name: str, meta: dict) -> np.ndarray:
    za = meta[f"{name}/.zarray"]
    return _decode(_get(f"{STORE}/{name}/0"), za)[: za["shape"][0]]


def _time_index(meta: dict, year: int) -> tuple[int, int]:
    """[start, stop) indices of ``year`` in the 6-hourly time axis (hours since 1959-01-01)."""
    t0 = dt.datetime(1959, 1, 1)
    h0 = (dt.datetime(year, 1, 1) - t0).total_seconds() / 3600
    h1 = (dt.datetime(year + 1, 1, 1) - t0).total_seconds() / 3600
    hours = _read_1d("time", meta)
    assert np.all(np.diff(hours) == 6), "time axis is not regular 6-hourly"
    return int((h0 - hours[0]) // 6), int((h1 - hours[0]) // 6)


def _fetch_range(var: str, meta: dict, i0: int, i1: int, workers: int) -> np.ndarray:
    za = meta[f"{var}/.zarray"]
    ct = za["chunks"][0]
    nd = len(za["shape"])
    chunks = list(range(i0 // ct, (i1 - 1) // ct + 1))
    suffix = ".0" * (nd - 1)
    with cf.ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda c: _decode(_get(f"{STORE}/{var}/{c}{suffix}"), za), chunks))
    full = np.concatenate(parts, axis=0)
    start = chunks[0] * ct
    out = full[i0 - start : i1 - start]
    # WB2 stores [..., lon, lat]; we keep [..., lat, lon]
    return np.ascontiguousarray(np.swapaxes(out, -1, -2)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.environ.get("NCORE_ERA5_ROOT", "data/era5_5p625_6h"))
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grid", choices=sorted(STORES), default="64x32", help="64x32 = 5.625°, 128x64 = 2.8125°")
    a = ap.parse_args()
    global STORE
    STORE = STORES[a.grid]
    os.makedirs(a.out, exist_ok=True)
    meta = _meta()
    static_path = os.path.join(a.out, "static.npz")
    if not os.path.exists(static_path):
        st = {}
        for v in STATIC_VARS:
            za = meta[f"{v}/.zarray"]
            st[v] = np.swapaxes(_decode(_get(f"{STORE}/{v}/0.0"), za), 0, 1).astype(np.float32)
        st["lat"] = _read_1d("latitude", meta)
        st["lon"] = _read_1d("longitude", meta)
        st["levels"] = _read_1d("level", meta)
        np.savez(static_path, **st)
    for year in a.years:
        ydir = os.path.join(a.out, str(year))
        os.makedirs(ydir, exist_ok=True)
        i0, i1 = _time_index(meta, year)
        for var, short in {**LEVEL_VARS, **SURFACE_VARS}.items():
            path = os.path.join(ydir, f"{short}.npy")
            if os.path.exists(path):
                continue
            arr = _fetch_range(var, meta, i0, i1, a.workers)
            np.save(path + ".tmp.npy", arr)
            os.replace(path + ".tmp.npy", path)
            print(f"{year} {short} {arr.shape}", flush=True)


if __name__ == "__main__":
    main()
