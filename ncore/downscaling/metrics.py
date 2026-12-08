"""Latitude-weighted deterministic/probabilistic scores and zonal spectra.

All inputs are physical units, shapes: truth (B,C,H,W), ens (B,N,C,H,W).
"""

import torch


def lat_weights(lat_deg, device=None):
    w = torch.cos(torch.deg2rad(torch.as_tensor(lat_deg, dtype=torch.float32)))
    return (w / w.mean()).to(device)[:, None]  # (H,1)


def _wmean(a, w):  # mean over (B,H,W) per channel -> (C,)
    return (a * w).mean(dim=(0, -2, -1))


def rmse(pred, truth, w):
    return _wmean((pred - truth) ** 2, w).sqrt()


def crps_ensemble(ens, truth, w):
    """Fair-ish ensemble CRPS: E|X-x| - 0.5 E|X-X'|."""
    skill = (ens - truth[:, None]).abs().mean(1)
    n = ens.shape[1]
    spread = (ens[:, :, None] - ens[:, None]).abs().sum(dim=(1, 2)) / (2 * n * (n - 1))
    return _wmean(skill - spread, w)


def spread_skill(ens, truth, w):
    n = ens.shape[1]
    var = ens.var(1) * (n + 1) / n
    return _wmean(var, w).sqrt() / rmse(ens.mean(1), truth, w)


def zonal_spectrum(x, lat_deg, band=60.0):
    """Mean zonal power spectrum over |lat|<band: (B,C,H,W) -> (C, W//2+1)."""
    keep = torch.as_tensor(abs(lat_deg) < band)
    p = torch.fft.rfft(x[..., keep, :], dim=-1).abs() ** 2
    return p.mean(dim=(0, 2))
