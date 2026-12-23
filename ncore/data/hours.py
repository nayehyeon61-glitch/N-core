"""6-hourly ERA5 analyses at given times, and the same without the standing part of their hour (design.md §65.30).

An analysis of one hour of the day differs from the day's mean by something that comes back every day of the year in
nearly the same form (the thermal tides, the ground's heating). A core without a diurnal sun does not hold it: a start
from it, or a comparison with it, takes it off first. ``scripts/topo/hourly.py starts --calm`` fits it (mean, annual and
semiannual harmonics per place, hour and variable) and keeps it beside the starts as ``tide_00.npz`` … ``tide_18.npz``."""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import torch

VARS = ("u", "v", "t", "q", "z", "sp", "t2m")


def snapshots(root: str, when: list[dt.datetime]) -> dict:
    """The analyses at the UTC times ``when`` (hours 0, 6, 12, 18): {variable: [B, (levels,) lat, lon]}."""
    out = {v: [] for v in VARS}
    for t in when:
        i = int((t - dt.datetime(t.year, 1, 1)).total_seconds() // 21600)
        for v in VARS:
            out[v].append(np.array(np.load(os.path.join(root, str(t.year), f"{v}.npy"), mmap_mode="r")[i]))
    return {v: torch.from_numpy(np.stack(x)) for v, x in out.items()}


def tides(starts: str) -> dict:
    """{hour: {variable: [5, …]}} of the directory of the starts."""
    return {h: dict(np.load(os.path.join(starts, f"tide_{h:02d}.npz"))) for h in (0, 6, 12, 18)}


def calm(x: dict, when: list[dt.datetime], tide: dict) -> dict:
    """The analyses ``x`` of ``when`` (all of the same hour) without that hour's standing part ``tide``."""
    w = 2 * np.pi * np.array([t.timetuple().tm_yday - 1 for t in when]) / 365.25
    S = np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1).astype(np.float32)
    y = {v: x[v] - torch.tensor(np.tensordot(S, tide[v], 1), dtype=x[v].dtype) for v in x if v in tide}
    y["q"] = y["q"].clamp_min(0)
    return y
