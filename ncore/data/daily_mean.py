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
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shutil.copy(os.path.join(a.src, "static.npz"), os.path.join(a.out, "static.npz"))
    for y in a.years:
        os.makedirs(os.path.join(a.out, str(y)), exist_ok=True)
        for v in a.vars:
            path = os.path.join(a.src, str(y), f"{v}.npy")
            if not os.path.exists(path):
                continue
            x = np.load(path, mmap_mode="r")
            if x.shape[0] % 4:
                raise ValueError(f"{path}: {x.shape[0]} steps is not a whole number of days")
            d = x.reshape(x.shape[0] // 4, 4, *x.shape[1:]).astype(np.float64).mean(1).astype(np.float32)
            np.save(os.path.join(a.out, str(y), f"{v}.npy"), d)
            print(y, v, d.shape, flush=True)
    json.dump({"step_hours": 24, "definition": "mean of 00/06/12/18 UTC", "source": os.path.abspath(a.src)},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
