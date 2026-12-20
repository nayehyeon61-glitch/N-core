"""The years of the discovery chain, in one place.

Until the + version every script held them as constants: 2015–2016 fit (the one-day residuals of 2016 alone), 2017
selection, 2018 / 2020 untouched for the forecast test. They are still the defaults; a longer record sets

    NCORE_FIT_YEARS="1985 … 2016"   NCORE_VAL_YEAR=2017   NCORE_CLIM_YEARS="1985 … 2016"

(``scripts/discovery/run_plus_gpu.sh`` does). With the variables unset every script draws exactly the days it drew
before.
"""

from __future__ import annotations

import os

import numpy as np


def _years(name: str, default) -> list[int]:
    v = os.environ.get(name, "").replace(",", " ").split()
    return [int(y) for y in v] if v else list(default)


def fit_years(default=(2015, 2016)) -> list[int]:
    return _years("NCORE_FIT_YEARS", default)


def val_year(default: int = 2017) -> int:
    return _years("NCORE_VAL_YEAR", (default,))[0]


def clim_years(default=(2015, 2016, 2017)) -> list[int]:
    return _years("NCORE_CLIM_YEARS", default)


def is_set() -> bool:
    return bool(os.environ.get("NCORE_FIT_YEARS", "").strip())


def dates_over(years, n: int) -> list[str]:
    """``n`` start days over the years, 3 January … 24 December. One year: evenly spaced (as the scripts did). Several:
    the years in order, evenly, and the day of the year by the golden-ratio sequence, so that every stretch of years
    holds every season."""
    years = list(years)
    if len(years) == 1:
        return [str(np.datetime64(f"{years[0]}-01-03") + np.timedelta64(int(d), "D"))
                for d in np.linspace(0, 355, n).astype(int)]
    out = []
    for i in range(n):
        y = years[min(int(i * len(years) / n), len(years) - 1)]
        d = int(355 * ((i * 0.6180339887498949) % 1.0))
        out.append(str(np.datetime64(f"{y}-01-03") + np.timedelta64(d, "D")))
    return out
