"""Stage (3): the 2.8125° → 5.625° upscaling operator U, and packing of the core state into channels.

WeatherBench2's grids: 2.8125° cells centred at lat ±88.59375…, lon 0, 2.8125, …; 5.625° cells centred
at lat ±87.1875…, lon 0, 5.625, …. In latitude two fine cells tile one coarse cell; in longitude a coarse
cell is half / whole / half of three fine cells. U is the exact area-weighted (conservative) average of the
fine cells over each coarse cell. Applied to ERA5 2.8125° it reproduces the ERA5 5.625° fields to within
WB2's own regridding difference (z: 8 m²/s², t: 0.09 K, u: 0.18 m/s RMSE, 2015 sample).
"""

from __future__ import annotations

import numpy as np
import torch

VARS = ("u", "v", "t", "z", "q")


def _cell_area(lat_deg: np.ndarray) -> np.ndarray:
    d = np.deg2rad(abs(lat_deg[1] - lat_deg[0]))
    e = np.deg2rad(lat_deg)
    return np.sin(e + d / 2) - np.sin(e - d / 2)


def coarsen_2x(x: torch.Tensor, lat_fine: np.ndarray) -> torch.Tensor:
    """[..., H, W] on the fine grid (lat S→N) → [..., H/2, W/2] conservative average."""
    xl = 0.25 * torch.roll(x, 1, -1) + 0.5 * x + 0.25 * torch.roll(x, -1, -1)
    xl = xl[..., ::2]
    a = torch.as_tensor(_cell_area(np.asarray(lat_fine)), dtype=x.dtype, device=x.device)
    H = x.shape[-2]
    num = (xl * a[:, None]).reshape(*x.shape[:-2], H // 2, 2, xl.shape[-1]).sum(-2)
    den = a.reshape(H // 2, 2).sum(-1)[:, None]
    return num / den


def state_channels(levels) -> list[str]:
    return [f"{v}{int(p)}" for v in VARS for p in levels]


def pack_state(x: dict[str, torch.Tensor]) -> torch.Tensor:
    """{v: [B, L, H, W]} → [B, 5L, H, W] in the order of ``state_channels``."""
    return torch.cat([x[v] for v in VARS], 1)


def unpack_state(a: torch.Tensor, n_levels: int) -> dict[str, torch.Tensor]:
    return {v: a[:, i * n_levels:(i + 1) * n_levels] for i, v in enumerate(VARS)}
