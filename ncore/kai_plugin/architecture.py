"""``type: riemann`` — the hybrid Riemannian GCM behind KAI's ``Architecture`` contract.

KAI hands the network the *normalized* lat-lon state ``[B, C, H, W]`` and expects the normalized next
state. This adapter

1. picks the pressure-level channels the core understands (u, v, t, z and optionally q, at every level
   where u, v, t, z all exist), sorts them top → bottom, and denormalizes them with KAI's statistics;
2. runs one ``RiemannianGCM`` step of ``spec.step_hours`` (encode → IMEX core + learned physics → decode);
3. renormalizes. Channels the core does not model (surface fields such as t2m or msl) are passed
   through unchanged (persistence) in this version.

``aux`` (KAI's data features: tisr, orography, coordinates, …) is remapped to the mesh and given to
the physics network. The physics network's normalisation statistics are set from the first training
batch (data-dependent init) and saved with the weights.
"""

from __future__ import annotations

import math

from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field

from kai.core.config.schemas import ArchitectureConfig, GridKind
from kai.core.models.base import Architecture
from kai.core.registry import REGISTRY
from ncore.dynamics import CoreState
from ncore.hybrid import ManifoldPhysics
from ncore.model import RiemannianGCM

CORE_VARS = ("u", "v", "t", "z")


class RiemannArchConfig(ArchitectureConfig):
    """Settings of the Riemannian manifold core (``type: riemann``)."""

    type: Literal["riemann"] = "riemann"
    supported_grids: tuple[GridKind, ...] = ("latlon",)
    n_history: int = Field(0, ge=0, le=0)
    mesh_level: int = Field(4, ge=2, le=7, description="icosahedral subdivisions (4: 2562 vertices, ~480 km)")
    n_substeps: int = Field(6, gt=0, description="IMEX SIL3 steps per model step (minimum)")
    max_substep_h: float = Field(
        1.0, gt=0, description="longest IMEX sub-step; KAI's daily step (dt = 24 h) then gets 24 sub-steps")
    hyperdiffusion_tau_h: float = Field(3.0, gt=0)
    hidden: int = Field(192, gt=0)
    n_blocks: int = Field(3, ge=0)
    stochastic: bool = False
    initialization: Literal["none", "nnmi"] = Field(
        "none", description="'nnmi': slow-manifold (Machenhauer) initialisation of each step's encoded state")


@REGISTRY.register("architecture", "riemann")
class RiemannCoreArchitecture(Architecture):
    Config = RiemannArchConfig

    def __init__(self, cfg: RiemannArchConfig, names: tuple[str, ...], lat: np.ndarray, lon: np.ndarray,
                 step_hours: int, mean: np.ndarray, std: np.ndarray, delta_std: np.ndarray, n_aux: int):
        super().__init__()
        levels = sorted({int(n[1:]) for n in names if n[:1] in CORE_VARS and n[1:].isdigit()})
        levels = [lv for lv in levels if all(f"{v}{lv}" in names for v in CORE_VARS)]
        if len(levels) < 2:
            raise ValueError("the riemann core needs u, v, t, z on at least two common pressure levels "
                             "(vertical derivatives, ω and hydrostatics)")
        self.has_q = all(f"q{lv}" in names for lv in levels)
        idx = {n: i for i, n in enumerate(names)}
        vars_ = (*CORE_VARS, "q") if self.has_q else CORE_VARS
        self.core_index = {v: [idx[f"{v}{lv}"] for lv in levels] for v in vars_}
        self.flip_lat = bool(lat[0] > lat[-1])
        lat_s = lat[::-1].copy() if self.flip_lat else lat
        L = len(levels)
        self.physics = ManifoldPhysics(L, hidden=cfg.hidden, n_blocks=cfg.n_blocks, n_static=0, n_aux=n_aux)
        n_sub = max(cfg.n_substeps, math.ceil(step_hours / cfg.max_substep_h - 1e-9))
        self.model = RiemannianGCM(levels, lat_s, lon, mesh_level=cfg.mesh_level, step_hours=step_hours,
                                   n_substeps=n_sub, hyperdiffusion_tau_h=cfg.hyperdiffusion_tau_h,
                                   physics=self.physics, stochastic=cfg.stochastic,
                                   initialization=cfg.initialization)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.register_buffer("delta_std", torch.as_tensor(delta_std, dtype=torch.float32))
        self._levels = levels
        self._meta = {"type": "riemann", "levels": levels, "mesh_level": cfg.mesh_level,
                      "n_substeps": n_sub, "step_hours": step_hours, "channels": list(names), "has_q": self.has_q}

    # -------------------------------------------------------------- KAI contract
    @classmethod
    def build(cls, cfg: Any, spec: Any) -> RiemannCoreArchitecture:
        names = tuple(spec.channels.names)
        mean, std = spec.stats.mean_std(names)
        grid = spec.grid
        net = cls(cfg, names, np.asarray(grid.lat), np.asarray(grid.lon), int(spec.step_hours),
                  np.asarray(mean), np.asarray(std), np.asarray(spec.stats.delta_std), spec.n_features)
        net._meta.update(cls.statistics_record(spec))
        return net

    @property
    def n_history(self) -> int:
        return 0

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def _grid(self, x: torch.Tensor) -> torch.Tensor:
        return x.flip(-2) if self.flip_lat else x

    def forward_steps(self, previous, current, aux=None, lead=None):
        phys = current * self.std[None, :, None, None] + self.mean[None, :, None, None]
        x = {v: self._grid(phys[:, ix]) for v, ix in self.core_index.items()}
        if not self.has_q:
            x["q"] = torch.zeros_like(x["t"])
        forc = {}
        if aux is not None and self.physics.n_aux:
            forc["aux"] = self.model.remap.scalar_to_mesh(self._grid(aux.to(current.dtype)))
        if not bool(self.physics.initialized):
            self._init_statistics(x)
        y = self.model(x, forc)
        out = phys.clone()
        for v, ix in self.core_index.items():
            out[:, ix] = self._grid(y[v])
        return (out - self.mean[None, :, None, None]) / self.std[None, :, None, None]

    @torch.no_grad()
    def _init_statistics(self, x: dict[str, torch.Tensor]) -> None:
        s: CoreState = self.model.encode(x)
        T = self.model.step_seconds
        d = {v: self.delta_std[ix] for v, ix in self.core_index.items()}  # normalized tendency std per level
        st = {}
        pairs = {"zeta": ("zeta", 0.5 * (d["u"] + d["v"])), "div": ("div", 0.5 * (d["u"] + d["v"])),
                 "temp": ("temp", d["t"]), "q": ("q", d.get("q", d["t"]))}
        for f, (attr, ratio) in pairs.items():
            a = getattr(s, attr)
            st[f"{f}_mean"] = a.mean((0, -1)) if f in ("temp", "q") else torch.zeros(a.shape[1])
            st[f"{f}_std"] = a.std((0, -1)).clamp_min(1e-12)
            st[f"{f}_tscale"] = (st[f"{f}_std"] * ratio / T).clamp_min(1e-15)
        st["phib_mean"] = s.phib.mean().reshape(1)
        st["phib_std"] = s.phib.std().reshape(1).clamp_min(1e-6)
        st["phib_tscale"] = st["phib_std"] * d["z"][-1] / T
        st["wind_std"] = self.std[self.core_index["u"]]
        self.physics.set_statistics(st)
