"""``type: riemann_ds`` — N-core's (1) downscale → (2) Riemannian core → (3) upscale as one KAI network.

KAI sees an ordinary 5.625° network: normalized state in, normalized next state out. Inside, each step

1. downscales the 5.625° state to 2.8125° (``downscale: fm`` flow-matching ensemble of ``n_members``,
   ``reg`` regression mean E(y), or ``bilinear``; the trained downscaler is frozen and loaded from
   ``downscaler_dir``),
2. integrates the Riemannian core + learned physics on an icosahedral mesh of ``mesh_level`` (5 ≈ 2.8125°),
3. returns x_LR + mean_members U[x_HR(t+Δt) − x_HR(t)], with U the conservative 2×2 average. Only the
   increment is coarsened, so the downscale/upscale round trip (U∘D ≠ id) does not add error.

``fm``/``reg`` need the downscaler's channels (u, v, t, z, q on its levels) to be present in KAI's
channel set; ``bilinear`` works with any set the plain ``riemann`` network accepts.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field

from kai.core.models.base import Architecture
from kai.core.registry import REGISTRY
from ncore.coupled.regrid import coarsen_2x
from ncore.downscaling.model import upsample
from ncore.hybrid import ManifoldPhysics
from ncore.kai_plugin.architecture import CORE_VARS, RiemannArchConfig, RiemannCoreArchitecture
from ncore.model import RiemannianGCM


def fine_grid(lat_sn: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres of the 2× finer equiangular grid nested in (lat S→N, lon) cells."""
    d = abs(lat_sn[1] - lat_sn[0])
    lat = np.stack([lat_sn - d / 4, lat_sn + d / 4], 1).reshape(-1)
    dl = abs(lon[1] - lon[0])
    return lat, lon[0] + 0.5 * dl * np.arange(2 * len(lon))


class RiemannDSConfig(RiemannArchConfig):
    """Riemannian core run at twice the data resolution, inside N-core's downscaling (``type: riemann_ds``)."""

    type: Literal["riemann_ds"] = "riemann_ds"  # type: ignore[assignment]
    mesh_level: int = Field(5, ge=2, le=7, description="mesh for the 2× grid (5: 10242 vertices, ~240 km)")
    n_substeps: int = Field(12, gt=0)
    downscale: Literal["fm", "reg", "bilinear"] = "fm"
    downscaler_dir: str | None = None
    downscaler_config: str = "fm_mu2nu"
    n_members: int = Field(1, ge=1)
    ode_steps: int = Field(8, gt=0)


@REGISTRY.register("architecture", "riemann_ds")
class RiemannDSArchitecture(RiemannCoreArchitecture):
    Config = RiemannDSConfig

    def __init__(self, cfg: RiemannDSConfig, names, lat, lon, step_hours, mean, std, delta_std, n_aux):
        Architecture.__init__(self)
        levels = sorted({int(n[1:]) for n in names if n[:1] in CORE_VARS and n[1:].isdigit()})
        levels = [lv for lv in levels if all(f"{v}{lv}" in names for v in CORE_VARS)]
        if len(levels) < 2:
            raise ValueError("riemann_ds needs u, v, t, z on at least two common pressure levels")
        self.has_q = all(f"q{lv}" in names for lv in levels)
        idx = {n: i for i, n in enumerate(names)}
        vars_ = (*CORE_VARS, "q") if self.has_q else CORE_VARS
        self.core_index = {v: [idx[f"{v}{lv}"] for lv in levels] for v in vars_}
        self.flip_lat = bool(lat[0] > lat[-1])
        lat_s = lat[::-1].copy() if self.flip_lat else np.asarray(lat)
        self.lat_hr, self.lon_hr = fine_grid(lat_s, np.asarray(lon))
        L = len(levels)
        self.physics = ManifoldPhysics(L, hidden=cfg.hidden, n_blocks=cfg.n_blocks, n_static=0, n_aux=n_aux)
        self.model = RiemannianGCM(levels, self.lat_hr, self.lon_hr, mesh_level=cfg.mesh_level,
                                   step_hours=step_hours, n_substeps=cfg.n_substeps,
                                   hyperdiffusion_tau_h=cfg.hyperdiffusion_tau_h, physics=self.physics,
                                   stochastic=cfg.stochastic, initialization=cfg.initialization)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.register_buffer("delta_std", torch.as_tensor(delta_std, dtype=torch.float32))
        self._levels = levels
        self.mode, self.n_members, self.ode_steps = cfg.downscale, cfg.n_members, cfg.ode_steps
        self.downscaler = None
        if cfg.downscale != "bilinear":
            from ncore.downscaling.pipeline import Downscaler

            if cfg.downscaler_dir is None:
                raise ValueError("downscale: fm/reg needs downscaler_dir")
            self.downscaler = Downscaler(cfg.downscaler_dir, config="reg" if cfg.downscale == "reg"
                                         else cfg.downscaler_config)
            want = [f"{v}{lv}" for v in (*CORE_VARS, "q") for lv in levels]
            if sorted(self.downscaler.channels) != sorted(want) or not self.has_q:
                raise ValueError(f"downscaler channels {self.downscaler.channels[:3]}… do not match the "
                                 f"core state {want[:3]}…; use downscale: bilinear or retrain the downscaler")
            self._ds_order = [(c[0], levels.index(int(c[1:]))) for c in self.downscaler.channels]
        self._meta = {"type": "riemann_ds", "levels": levels, "mesh_level": cfg.mesh_level,
                      "n_substeps": cfg.n_substeps, "channels": list(names), "has_q": self.has_q,
                      "downscale": cfg.downscale, "downscaler_config": cfg.downscaler_config,
                      "n_members": cfg.n_members, "initialization": cfg.initialization}

    # -------------------------------------------------------------- (1) downscale
    @torch.no_grad()
    def _downscale(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        H, W = len(self.lat_hr), len(self.lon_hr)
        if self.downscaler is None:
            return {v: upsample(a, (H, W)).repeat_interleave(self.n_members, 0) for v, a in x.items()}
        packed = torch.stack([x[v][:, i] for v, i in self._ds_order], 1)
        if self.downscaler.mean.device != packed.device:  # frozen, not a submodule: follow the inputs
            self.downscaler.to(packed.device)
        n = self.n_members if self.mode == "fm" else 1
        e = self.downscaler(packed.float(), n=n, steps=self.ode_steps)  # [B, n, C, H, W]
        e = e.expand(-1, self.n_members, -1, -1, -1).reshape(-1, e.shape[2], H, W)
        out = {v: torch.empty(e.shape[0], len(self._levels), H, W, dtype=e.dtype, device=e.device) for v in x}
        for c, (v, i) in enumerate(self._ds_order):
            out[v][:, i] = e[:, c]
        out["q"] = out["q"].clamp_min(0)
        return out

    # -------------------------------------------------------------- KAI contract
    def forward_steps(self, previous, current, aux=None, lead=None):
        phys = current * self.std[None, :, None, None] + self.mean[None, :, None, None]
        x = {v: self._grid(phys[:, ix]) for v, ix in self.core_index.items()}
        if not self.has_q:
            x["q"] = torch.zeros_like(x["t"])
        B, n = phys.shape[0], self.n_members
        xh = self._downscale(x)
        forc = {}
        if aux is not None and self.physics.n_aux:
            a_hr = upsample(self._grid(aux.to(current.dtype)), xh["t"].shape[-2:])
            forc["aux"] = self.model.remap.scalar_to_mesh(a_hr).repeat_interleave(n, 0)
        if not bool(self.physics.initialized):
            self._init_statistics(xh)
        yh = self.model(xh, forc)
        out = phys.clone()
        for v, ix in self.core_index.items():
            inc = coarsen_2x(yh[v] - xh[v], self.lat_hr)  # (3) upscale the increment only
            inc = inc.view(B, n, *inc.shape[1:]).mean(1)
            out[:, ix] = self._grid(x[v] + inc)
        return (out - self.mean[None, :, None, None]) / self.std[None, :, None, None]

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)
