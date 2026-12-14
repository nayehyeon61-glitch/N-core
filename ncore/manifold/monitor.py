"""Monitor functions: where should the partition be fine? (design.md §29)

A partition with vertex density ρ (area mean 1, so the vertex count is fixed) has cell size h ∝ ρ^(-1/2). A
second-order scheme leaves a squared error ∝ h⁴ f, where f(x) ≥ 0 is the local squared amplitude of what the scheme
truncates, so the partition should minimise the equidistribution functional

    E[ρ] = ∫ f ρ⁻² dA / ∫ f dA,        ∫ ρ dA / ∫ dA = 1.

E = 1 for the uniform partition, the minimiser is ρ ∝ f^(1/3) and its value is ⟨f^(1/3)⟩³ / ⟨f⟩. A monitor is a rule
that gives ρ: a fixed field (static partition), a function of the calendar, or an operator of the state. The neural
operator here maps the state, a set of functions on the manifold, to log ρ, another function on it, with the kernel
integral layers of the commutator closure (per-degree weights in the Laplace–Beltrami eigenbasis), so it is defined on
functions and not on vertices: the same weights give ρ on whatever partition the state is sampled on, which is what a
partition that changes needs. It is trained on E itself.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ncore.physics.commutator import KernelIntegralLayer

__all__ = ["eigenbasis", "lowpass", "density", "equidistribution", "MonitorOperator"]


def eigenbasis(ops, n_max: int | None = None):
    """Laplace–Beltrami eigenbasis of a mesh: (fwd [V, M], inv [M, V], degree [M]) with x̂ = x @ fwd, x = x̂ @ inv."""
    M = ops.mass.double().cpu().numpy()
    K = ops.K_dense.double().cpu().numpy()
    r = 1 / np.sqrt(M)
    mu, U = np.linalg.eigh(r[:, None] * K * r[None, :])
    a = float(ops.mesh.radius)
    deg = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(mu, 0) * a * a)) / 2).astype(int)
    sel = slice(None) if n_max is None else deg <= n_max
    fwd = torch.as_tensor((np.sqrt(M)[:, None] * U)[:, sel])
    inv = torch.as_tensor((U / np.sqrt(M)[:, None]).T[sel])
    return fwd, inv, torch.as_tensor(deg[sel])


def lowpass(x: torch.Tensor, fwd: torch.Tensor, inv: torch.Tensor, deg: torch.Tensor, scale: float) -> torch.Tensor:
    """Heat-kernel smoothing exp(-n(n+1)/(L(L+1))), L = ``scale``: keeps the mean and positivity (to rounding)."""
    taper = torch.exp(-(deg * (deg + 1)).to(x.dtype) / (scale * (scale + 1)))
    return ((x @ fwd.to(x.dtype)) * taper) @ inv.to(x.dtype)


def density(s: torch.Tensor, w: torch.Tensor, ratio: float | None = None) -> torch.Tensor:
    """ρ = exp(s) / ⟨exp(s)⟩ from a log-density ``s`` [..., V]; ``ratio`` caps max ρ / min ρ by scaling s about its mean."""
    s = s - (s * w).sum(-1, keepdim=True)
    if ratio is not None:
        span = (s.max(-1, keepdim=True).values - s.min(-1, keepdim=True).values).clamp_min(1e-12)
        s = s * torch.clamp(np.log(ratio) / span, max=1.0)
    rho = torch.exp(s)
    return rho / (rho * w).sum(-1, keepdim=True)


def equidistribution(f: torch.Tensor, rho: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """E[ρ] over a set of days: Σ_t ⟨f_t ρ_t⁻²⟩ / Σ_t ⟨f_t⟩ (1 = uniform partition; lower is better)."""
    return ((f / rho**2) * w).sum() / (f * w).sum()


class MonitorOperator(nn.Module):
    """Neural operator from the state [B, C, V] to the departure of log ρ from a base log-density [B, V]."""

    def __init__(self, n_in: int, width: int = 16, depth: int = 2, n_max: int = 20, scale: float = 6.0, span: float = 1.0):
        super().__init__()
        self.n_max, self.scale, self.span = n_max, float(scale), float(span)
        self.lift = nn.Conv1d(n_in, width, 1)
        self.layers = nn.ModuleList([KernelIntegralLayer(width, width, n_max) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 1, 1))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x, fwd, inv, deg):
        v = self.lift(x)
        for layer in self.layers:
            v = torch.nn.functional.gelu(layer(v, fwd, inv, deg))
        out = self.proj(v)[:, 0]
        return self.span * torch.tanh(lowpass(out, fwd, inv, deg, self.scale))
