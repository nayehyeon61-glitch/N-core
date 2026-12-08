"""The coupled N-core forecaster: (1) downscale → (2) Riemannian core at high resolution → (3) upscale.

    x_LR(t)  5.625°, u v t z q × 13 levels
      │ (1) D: flow-matching downscaler, μ_y = N(E(y), σ_ML²) → ν_y   (or bilinear / regression mean)
      ▼
    x_HR(t)  2.8125°, N ensemble members
      │ (2) RiemannianGCM on icosahedral mesh level 5 (10242 vertices), IMEX, k × 6 h
      ▼
    x_HR(t + 6k h)
      │ (3) U: conservative 2×2 average
      ▼
    x_LR(t + 6k h)

``CoupledForecaster.rollout`` returns both the HR trajectory and its U-coarsened LR trajectory.
"""

from __future__ import annotations

import numpy as np
import torch

from ncore.downscaling.model import upsample
from ncore.model import RiemannianGCM

from .regrid import coarsen_2x, pack_state, unpack_state


class CoupledForecaster:
    def __init__(self, core_hr: RiemannianGCM, lat_hr: np.ndarray, downscaler=None, mode: str = "fm"):
        """mode: "fm" (flow-matching ensemble), "reg" (regression mean E(y)), "bilinear"."""
        self.core = core_hr
        self.lat_hr = np.asarray(lat_hr)
        self.ds = downscaler
        self.mode = mode
        self.L = len(core_hr.levels)

    @torch.no_grad()
    def downscale(self, x_lr: dict[str, torch.Tensor], n: int = 1, ode_steps: int = 8) -> dict[str, torch.Tensor]:
        """{v: [B, L, 32, 64]} → {v: [B*n, L, 64, 128]} (members contiguous per initial condition)."""
        a = pack_state(x_lr)
        hr_shape = (2 * a.shape[-2], 2 * a.shape[-1])
        if self.mode == "bilinear":
            out = upsample(a, hr_shape).repeat_interleave(n, 0)
        else:
            e = self.ds(a, n=n, steps=ode_steps)  # [B, n or 1, C, H, W]
            if e.shape[1] != n:
                e = e.expand(-1, n, -1, -1, -1)
            out = e.reshape(-1, *e.shape[2:])
        x = unpack_state(out, self.L)
        x["q"] = x["q"].clamp_min(0)
        return x

    def upscale(self, x_hr: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: coarsen_2x(v, self.lat_hr) for k, v in x_hr.items()}

    @torch.no_grad()
    def rollout(self, x_hr0: dict[str, torch.Tensor], times: torch.Tensor, steps: int):
        """times: [B, steps] unix seconds at the start of each 6 h step. Yields (k, x_hr, x_lr) for k = 1..steps."""
        x = x_hr0
        for k in range(1, steps + 1):
            x = self.core(x, {"time": times[:, k - 1]})
            yield k, x, self.upscale(x)
