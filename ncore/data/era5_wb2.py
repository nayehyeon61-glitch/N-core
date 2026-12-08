"""ERA5 (WeatherBench2) 5.625° -> 2.8125° paired downscaling data.

Both grids come from the same ERA5 reanalysis, conservatively regridded by
WeatherBench2:
    LR : 64 x 32  (5.625°)   gs://weatherbench2/.../1959-2022-6h-64x32_equiangular_conservative.zarr
    HR : 128 x 64 (2.8125°)  gs://weatherbench2/.../1959-2022-6h-128x64_equiangular_conservative.zarr

`download()` writes one compact .npz per split so experiments don't touch GCS.
Arrays are stored as (T, C, lat, lon) float32, latitude ascending.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

WB2 = "gs://weatherbench2/datasets/era5/1959-2022-6h-{}_equiangular_conservative.zarr"
LR_GRID, HR_GRID = "64x32", "128x64"

# (zarr variable, pressure level or None, short name)
VARIABLES = [
    ("2m_temperature", None, "t2m"),
    ("10m_u_component_of_wind", None, "u10"),
    ("10m_v_component_of_wind", None, "v10"),
    ("geopotential", 500, "z500"),
    ("temperature", 850, "t850"),
]
# HR-only static fields (like CorrDiff's invariants): orography and land-sea mask.
STATICS = [("geopotential_at_surface", "orog"), ("land_sea_mask", "lsm")]


def _open(grid: str):
    import xarray as xr

    return xr.open_zarr(WB2.format(grid), storage_options={"token": "anon"})


def _load(ds, times) -> np.ndarray:
    fields = []
    for var, level, _ in VARIABLES:
        da = ds[var].sel(time=times)
        if level is not None:
            da = da.sel(level=level)
        da = da.transpose("time", "latitude", "longitude").sortby("latitude")
        print(f"  {var}{'' if level is None else level} ...", flush=True)
        fields.append(da.values.astype(np.float32))
    return np.stack(fields, axis=1)


def download(out_dir: str, start: str, end: str, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"era5_{name}.npz"
    times = slice(start, end)
    lr_ds, hr_ds = _open(LR_GRID), _open(HR_GRID)
    print(f"[{name}] LR {LR_GRID}", flush=True)
    lr = _load(lr_ds, times)
    print(f"[{name}] HR {HR_GRID}", flush=True)
    hr = _load(hr_ds, times)
    statics = np.stack(
        [
            hr_ds[v].transpose("latitude", "longitude").sortby("latitude").values
            for v, _ in STATICS
        ]
    ).astype(np.float32)
    t = hr_ds.time.sel(time=times).values
    np.savez(
        path,
        lr=lr,
        hr=hr,
        statics=statics,
        time=t.astype("datetime64[s]").astype(np.int64),
        lat_hr=np.sort(hr_ds.latitude.values),
        lat_lr=np.sort(lr_ds.latitude.values),
        channels=np.array([v[2] for v in VARIABLES]),
    )
    print(f"saved {path} lr={lr.shape} hr={hr.shape}", flush=True)
    return path


class ERA5Downscaling:
    """In-memory paired dataset with per-channel z-score normalisation.

    Statistics are always computed on the training split (pass `stats` from it).
    Items are (hr, lr, statics) torch tensors, all normalised.
    """

    def __init__(self, path: str, stats: dict | None = None):
        import torch

        d = np.load(path)
        lr_raw, hr_raw = d["lr"], d["hr"]
        self.channels = list(d["channels"])
        self.lat_hr = d["lat_hr"]
        if stats is None:
            stats = {
                "mean": hr_raw.mean(axis=(0, 2, 3), keepdims=True)[0],
                "std": hr_raw.std(axis=(0, 2, 3), keepdims=True)[0],
                "s_mean": d["statics"].mean(axis=(1, 2), keepdims=True),
                "s_std": d["statics"].std(axis=(1, 2), keepdims=True) + 1e-6,
            }
        self.stats = stats
        norm = lambda a: (a - stats["mean"]) / stats["std"]  # noqa: E731
        self.lr = torch.from_numpy(norm(lr_raw)).float()
        self.hr = torch.from_numpy(norm(hr_raw)).float()
        self.statics = torch.from_numpy(
            (d["statics"] - stats["s_mean"]) / stats["s_std"]
        ).float()

    def __len__(self):
        return self.hr.shape[0]

    def __getitem__(self, i):
        return self.hr[i], self.lr[i], self.statics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    # 4-year experiment: 3 years train, 1 year test (6-hourly)
    p.add_argument("--train", nargs=2, default=["2015-01-01", "2017-12-31T18"])
    p.add_argument("--test", nargs=2, default=["2018-01-01", "2018-12-31T18"])
    a = p.parse_args()
    download(a.out, *a.train, "train")
    download(a.out, *a.test, "test")
