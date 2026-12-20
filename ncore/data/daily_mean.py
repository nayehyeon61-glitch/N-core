"""Daily-mean fields from the 6-hourly arrays, defined as in KAI-Alpha: the mean of 00/06/12/18 UTC.

    python -m ncore.data.daily_mean --src data/era5_5p625_6h --out data/era5_5p625_daily

Writes <out>/<year>/<var>.npy [days, (L,) lat, lon], copies static.npz and records ``step_hours: 24`` in
<out>/meta.json so that :class:`ncore.data.era5.ERA5Pairs` uses a 1-day step (sample time = 00 UTC).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/era5_5p625_6h")
    ap.add_argument("--out", default="data/era5_5p625_daily")
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017, 2018])
    ap.add_argument("--vars", nargs="+", default=["u", "v", "t", "z", "q", "sp", "t2m"])
    ap.add_argument("--drop-poles", action="store_true", help="leave out the rows at ±90° (grids with pole rows)")
    ap.add_argument("--block-days", type=int, default=30, help="days averaged at a time (bounds the memory)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = dict(np.load(os.path.join(a.src, "static.npz")))
    # the 1.5° WeatherBench2 grid has rows at both poles; the core's wind maps divide by cos(latitude), and its
    # grid → mesh maps continue the outermost rows to the poles themselves
    rows = slice(None)
    if a.drop_poles and abs(abs(float(st["lat"][0])) - 90.0) < 1e-6:
        rows = slice(1, -1)
        st = {k: (v[rows] if k == "lat" else v[rows, :] if v.ndim == 2 else v) for k, v in st.items()}
    if rows == slice(None):
        shutil.copy(os.path.join(a.src, "static.npz"), os.path.join(a.out, "static.npz"))
    else:
        np.savez(os.path.join(a.out, "static.npz"), **st)
    for y in a.years:
        os.makedirs(os.path.join(a.out, str(y)), exist_ok=True)
        for v in a.vars:
            path = os.path.join(a.src, str(y), f"{v}.npy")
            if not os.path.exists(path):
                continue
            x = np.load(path, mmap_mode="r")[..., rows, :]
            if x.shape[0] % 4:
                raise ValueError(f"{path}: {x.shape[0]} steps is not a whole number of days")
            # in blocks of days through a memmap: a 1.5° year of one 13-level variable is 2.2 GB as float32
            days = x.shape[0] // 4
            d = np.lib.format.open_memmap(os.path.join(a.out, str(y), f"{v}.npy"), mode="w+", dtype=np.float32,
                                          shape=(days, *x.shape[1:]))
            for i in range(0, days, a.block_days):
                j = min(days, i + a.block_days)
                d[i:j] = x[4 * i:4 * j].reshape(j - i, 4, *x.shape[1:]).astype(np.float64).mean(1)
            d.flush()
            print(y, v, d.shape, flush=True)
    json.dump({"step_hours": 24, "definition": "mean of 00/06/12/18 UTC", "source": os.path.abspath(a.src)},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
