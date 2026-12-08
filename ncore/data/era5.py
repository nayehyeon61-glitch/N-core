"""ERA5 pressure-level state (u, v, t, z, q on 13 levels) from WeatherBench2, for the Riemannian core.

Layout written by ``download`` and read by ``ERA5Pairs`` (one directory per grid)::

    <root>/statics.npz        lat (S→N), lon, levels (hPa, top→bottom), orog (m²/s²), lsm
    <root>/<year>/{u,v,t,z,q}.npy   float32 [T, 13, H, W]
    <root>/<year>/time.npy          int64 unix seconds [T]

    python -m ncore.data.era5 --grid 64x32  --out data/era5_5p625_6h  --years 2015 2016 2017 2018
    python -m ncore.data.era5 --grid 128x64 --out data/era5_2p8125_6h --years 2015 2016 2017 2018

Both grids are WeatherBench2's conservative regrids of the same ERA5 (public bucket, anonymous access).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

WB2 = "gs://weatherbench2/datasets/era5/1959-2022-6h-{}_equiangular_conservative.zarr"
VARS = ("u", "v", "t", "z", "q")
ZARR_NAMES = {
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "t": "temperature",
    "z": "geopotential",
    "q": "specific_humidity",
}


def download(out: str, grid: str, years: list[int]) -> None:
    import xarray as xr

    ds = xr.open_zarr(WB2.format(grid), storage_options={"token": "anon"}).sortby("latitude")
    os.makedirs(out, exist_ok=True)
    np.savez(
        os.path.join(out, "statics.npz"),
        lat=ds.latitude.values.astype(np.float64),
        lon=ds.longitude.values.astype(np.float64),
        levels=ds.level.values.astype(np.int64),
        orog=ds["geopotential_at_surface"].transpose("latitude", "longitude").values.astype(np.float32),
        lsm=ds["land_sea_mask"].transpose("latitude", "longitude").values.astype(np.float32),
    )
    for y in years:
        d = os.path.join(out, str(y))
        os.makedirs(d, exist_ok=True)
        sl = ds.sel(time=slice(f"{y}-01-01", f"{y}-12-31T18"))
        np.save(os.path.join(d, "time.npy"), sl.time.values.astype("datetime64[s]").astype(np.int64))
        for v in VARS:
            p = os.path.join(d, f"{v}.npy")
            if os.path.exists(p):
                continue
            a = sl[ZARR_NAMES[v]].transpose("time", "level", "latitude", "longitude").values.astype(np.float32)
            np.save(p + ".tmp.npy", a)
            os.replace(p + ".tmp.npy", p)
            print(f"{grid} {y} {v} {a.shape}", flush=True)


class ERA5Pairs(torch.utils.data.Dataset):
    """Windows of ``horizon + 1`` consecutive 6-hourly states. Item: {v: [h+1, L, H, W], "time": [h+1]}."""

    def __init__(self, root: str, years, horizon: int = 1, stride: int = 1):
        st = np.load(os.path.join(root, "statics.npz"))
        self.lat, self.lon, self.levels = st["lat"], st["lon"], st["levels"]
        self.orog, self.lsm = st["orog"], st["lsm"]
        self.horizon = horizon
        self.arr = []
        self.index = []
        for k, y in enumerate(years):
            d = os.path.join(root, str(y))
            a = {v: np.load(os.path.join(d, f"{v}.npy"), mmap_mode="r") for v in VARS}
            a["time"] = np.load(os.path.join(d, "time.npy"))
            self.arr.append(a)
            n = len(a["time"]) - horizon
            self.index += [(k, i) for i in range(0, n, stride)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        k, j = self.index[i]
        a = self.arr[k]
        sl = slice(j, j + self.horizon + 1)
        out = {v: torch.from_numpy(np.ascontiguousarray(a[v][sl])) for v in VARS}
        out["time"] = torch.from_numpy(a["time"][sl].astype(np.float64))
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="64x32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    a = ap.parse_args()
    download(a.out, a.grid, a.years)
