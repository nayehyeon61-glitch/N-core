"""Download the 0.25° ERA5 orography fields of the subgrid orographic drag (design.md §49) from the public
WeatherBench2 store into data/orography/era5_0p25_orography.npz (7 MB; no credentials).

    python scripts/orodrag_data.py [OUT.npz]
"""
import json
import os
import sys
import urllib.request

import numcodecs
import numpy as np

STORE = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
         "1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr")
FIELDS = ["geopotential_at_surface", "standard_deviation_of_orography", "slope_of_sub_gridscale_orography",
          "standard_deviation_of_filtered_subgrid_orography",
          "anisotropy_of_sub_gridscale_orography", "angle_of_sub_gridscale_orography", "land_sea_mask"]


def _read(key: str, chunk: str) -> np.ndarray:
    za = json.loads(urllib.request.urlopen(f"{STORE}/{key}/.zarray", timeout=60).read())
    raw = urllib.request.urlopen(f"{STORE}/{key}/{chunk}", timeout=300).read()
    comp = numcodecs.get_codec(za["compressor"]) if za["compressor"] else None
    return np.frombuffer(comp.decode(raw) if comp else raw, dtype=np.dtype(za["dtype"])).reshape(za["chunks"])


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/orography/era5_0p25_orography.npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d = {k: _read(k, "0.0").astype(np.float32) for k in FIELDS}
    d["latitude"] = _read("latitude", "0")
    d["longitude"] = _read("longitude", "0")
    np.savez_compressed(out, **d)
    print(out, {k: v.shape for k, v in d.items()})


if __name__ == "__main__":
    main()
