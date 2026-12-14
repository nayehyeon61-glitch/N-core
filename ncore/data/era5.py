"""ERA5 5.625° arrays written by ``wb2_download`` (6-hourly) or ``daily_mean`` (daily means, KAI-style)
→ (x_t, x_{t+k}) samples in physical units.  The step is read from ``<root>/meta.json`` (default 6 h)."""

from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import torch

VARS = ("u", "v", "t", "z", "q")


class ERA5Pairs(torch.utils.data.Dataset):
    def __init__(self, root: str, years: list[int], horizon: int = 1, stride: int = 1, extra: tuple[str, ...] = (),
                 step_hours: float | None = None):
        """``extra``: additional variables to load, e.g. ``("sp",)`` for the σ core.
        ``step_hours``: time between consecutive records (None: ``meta.json`` of the root, else 6)."""
        self.root, self.horizon = root, horizon
        if step_hours is None:
            meta = os.path.join(root, "meta.json")
            step_hours = json.load(open(meta)).get("step_hours", 6) if os.path.exists(meta) else 6
        self.step_hours = float(step_hours)
        self.vars = VARS + tuple(extra)
        self.arrays = {
            y: {v: np.load(os.path.join(root, str(y), f"{v}.npy"), mmap_mode="r") for v in self.vars} for y in years
        }
        # concatenate years into one timeline (contiguous calendar years → continuous 6-hourly series)
        self.years = years
        self.offsets, n = [], 0
        for y in years:
            self.offsets.append(n)
            n += self.arrays[y]["t"].shape[0]
        self.n_total = n
        self.index = np.arange(0, n - horizon, stride)
        st = np.load(os.path.join(root, "static.npz"))
        self.lat, self.lon, self.levels = st["lat"], st["lon"], st["levels"]
        self.orog = st["geopotential_at_surface"]
        self.lsm = st["land_sea_mask"]

    def __len__(self) -> int:
        return len(self.index)

    def _get(self, i: int) -> dict[str, np.ndarray]:
        k = np.searchsorted(self.offsets, i, side="right") - 1
        y = self.years[k]
        j = i - self.offsets[k]
        return {v: np.asarray(self.arrays[y][v][j]) for v in self.vars}

    def time_of(self, i: int) -> float:
        k = np.searchsorted(self.offsets, i, side="right") - 1
        t0 = dt.datetime(self.years[k], 1, 1, tzinfo=dt.timezone.utc)
        t = t0 + dt.timedelta(hours=self.step_hours * (i - self.offsets[k]))
        return t.timestamp()

    def __getitem__(self, n: int):
        i = int(self.index[n])
        states = [self._get(i + h) for h in range(self.horizon + 1)]
        out = {v: torch.from_numpy(np.stack([s[v] for s in states])) for v in self.vars}  # [H+1, (L,) lat, lon]
        out["time"] = torch.tensor([self.time_of(i + h) for h in range(self.horizon + 1)], dtype=torch.float64)
        return out
