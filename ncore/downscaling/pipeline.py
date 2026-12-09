"""Physical-units interface to a trained downscaler, for coupling with later N-core stages.

Contract (ERA5 / WeatherBench2 conservative grids, latitude ascending, lon from 0°):
    input  lr      : (B, 5, 32, 64)   5.625°   channels t2m[K], u10[m/s], v10[m/s], z500[m²/s²], t850[K]
    output samples : (B, N, 5, 64, 128) 2.8125° same channels/units, N ensemble members
Normalisation: per-channel z-score with the HR training statistics (stats.npz),
applied to both LR and HR; statics (orography, land-sea mask) z-scored separately.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .model import FlowDownscaler

CONFIGS = {
    "fm_gaussian": ("gaussian", 0.0),
    "fm_mu2nu": ("ml", 0.0),
    "fm_mu2nu_spectral": ("ml", 0.5),
}


def save_stats(path, stats, statics, channels, lat_hr):
    np.savez(path, statics=statics, channels=np.array(channels), lat_hr=lat_hr, **stats)


class Downscaler:
    def __init__(self, run_dir, config="fm_mu2nu_spectral", base=None, device="cpu"):
        run = Path(run_dir)
        if base is None:  # architecture recorded by run_experiment.py
            base = json.loads((run / "config.json").read_text())["base"]
        s = np.load(run / "stats.npz")
        self.channels = list(s["channels"])
        self.mean = torch.from_numpy(s["mean"]).to(device)[None]
        self.std = torch.from_numpy(s["std"]).to(device)[None]
        st = (s["statics"] - s["s_mean"]) / s["s_std"]
        self.statics = torch.from_numpy(st).float().to(device)[None]
        C, hr = len(self.channels), self.statics.shape[-2:]
        if config == "reg":
            self.model = FlowDownscaler(C, self.statics.shape[1], hr, base=base)
            self.model.encoder.load_state_dict(torch.load(run / "regression.pt", map_location=device))
        else:
            src, stg = CONFIGS[config]
            self.model = FlowDownscaler(C, self.statics.shape[1], hr, src, stg, base=base)
            self.model.load_state_dict(torch.load(run / f"{config}.pt", map_location=device))
        self.config = config
        self.model.to(device).eval()

    def to(self, device):
        """Move the frozen model, normalisation and statics (this is not an nn.Module)."""
        self.mean, self.std, self.statics = self.mean.to(device), self.std.to(device), self.statics.to(device)
        self.model.to(device)
        return self

    @torch.no_grad()
    def __call__(self, lr, n=8, steps=8):
        """lr: (B,5,32,64) physical units -> (B,n,5,64,128) physical units."""
        y = (lr - self.mean) / self.std
        st = self.statics.expand(y.shape[0], -1, -1, -1)
        if self.config == "reg":
            x = self.model.mean(y, st)[0][:, None]
        else:
            x = self.model.sample(y, st, steps=steps, n=n)
            x = x.view(y.shape[0], n, y.shape[1], *st.shape[-2:])
        return x * self.std[:, None] + self.mean[:, None]
