"""Dry convective adjustment for the hydrostatic cores.

A hydrostatic model has no vertical acceleration, so a statically unstable layer (N² < 0) grows at a
rate that *increases* with horizontal wavenumber: the fastest mode is always the grid scale, and the
finer the mesh, the faster it grows. Real atmospheres remove such layers by convection within minutes;
here we do the same in the classical way (Manabe et al. 1965): adjacent levels whose potential
temperature decreases with height are mixed to a common θ, conserving the column enthalpy
Σ c_p T Δp (and the moisture Σ q Δp). Sweeps alternate over even/odd level pairs so every sweep is
vectorised over the mesh; a few sweeps per level suffice to remove multi-level unstable layers.

Works on any column coordinate where p_k = c·η_k (c constant in the column): isobaric (c = 1) and σ
(c = pₛ), because only ratios (η_k/η_{k+1})^κ and relative layer weights enter.
"""

from __future__ import annotations

import torch

KAPPA = 287.05 / 1004.6


def dry_adjust(temp: torch.Tensor, q: torch.Tensor | None, eta: torch.Tensor, deta: torch.Tensor,
               n_sweeps: int | None = None, tol: float = 0.0):
    """temp, q: [..., L, V] (levels top → bottom, increasing η); eta, deta: [L].
    Returns (temp, q, n_unstable_before)."""
    L = temp.shape[-2]
    pi = (eta / eta[-1]) ** KAPPA  # Exner function up to a column constant
    n_sweeps = 2 * L if n_sweeps is None else n_sweeps
    pi_, w_ = pi[:, None], deta[:, None]
    theta = temp / pi_
    n0 = int((theta[..., :-1, :] < theta[..., 1:, :] - tol).sum())
    if n0 == 0:
        return temp, q, 0
    for it in range(n_sweeps):
        start = it % 2
        k = torch.arange(start, L - 1, 2, device=temp.device)
        if len(k) == 0:
            continue
        th_u, th_l = theta[..., k, :], theta[..., k + 1, :]
        bad = th_u < th_l - tol
        if not bool(bad.any()):
            if it > 0:
                # converged if the other parity is also stable
                if not bool((theta[..., :-1, :] < theta[..., 1:, :] - tol).any()):
                    break
            continue
        wu, wl = w_[k] * pi_[k], w_[k + 1] * pi_[k + 1]  # enthalpy weights: T Δη = θ π Δη
        th_m = (th_u * wu + th_l * wl) / (wu + wl)
        theta = theta.clone()
        theta[..., k, :] = torch.where(bad, th_m, th_u)
        theta[..., k + 1, :] = torch.where(bad, th_m, th_l)
        if q is not None:
            qu, ql = q[..., k, :], q[..., k + 1, :]
            q_m = (qu * w_[k] + ql * w_[k + 1]) / (w_[k] + w_[k + 1])
            q = q.clone()
            q[..., k, :] = torch.where(bad, q_m, qu)
            q[..., k + 1, :] = torch.where(bad, q_m, ql)
    return theta * pi_, q, n0
