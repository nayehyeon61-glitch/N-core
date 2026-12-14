"""Manifold structure on the space of worlds (design.md §12.4).

Three layers, used by the Kalman graph (``kalman_graph.py``) instead of flat per-channel averaging:

1. Points: a world is a point of the state space X of the core (ζ, δ, T, q, ln pₛ on the sphere), with the
   total-energy metric (Ehrendorfer and Errico; moist form)

       ‖δx‖² = ½ ∫∫ [u² + v² + (c_p/T_r) T′² + (L²/(c_p T_r)) q′²] dA dp/p_r  +  ½ ∫ R T_r (pₛ′/p_r)² dA

   which puts the variables in common physical units. The BLUE of the worlds becomes their weighted Fréchet mean in
   this metric: one weight per world for every group of channels that the metric couples (all variables of a
   pressure level, or the whole column), not one per channel. Since the metric has constant coefficients and the
   spherical-harmonic levels of the V are orthogonal in it, the mean is still a weighted sum, band by band; z,
   which the metric does not contain (it is diagnostic), takes the weights of its level.

2. Uncertainty: the error covariance P of the K worlds is a point of SPD(K). The Fisher-Rao metric of the Gaussian
   N(0, P) is (half) the affine-invariant metric d(P₁, P₂) = ‖log(P₁^{-1/2} P₂ P₁^{-1/2})‖_F. P is measured from a
   few dozen forecasts per lead, so it is smoothed along the lead axis by a kernel-weighted Fréchet mean; with the
   log-Euclidean approximation (Arsigny et al. 2007) that is exp(Σ_i κ_i log P_i), which keeps P positive and
   interpolates its growth geometrically, as the error growth P_{d+1} = A P_d A + Q does.

3. Constraint: balanced worlds lie on the slow invariant manifold S ⊂ X (Nipp-Stoffer); the analysis step
   x ← w + g (y − w) is a straight line in X and leaves S. ``retract_slow`` maps a grid state back with the core's
   own slow-manifold initialisation (NNMI), applied as an increment so that the grid ↔ mesh remap does not smooth
   the state itself.
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.dynamics.moisture import LATENT_HEAT
from ncore.dynamics.primitive import CP_DRY, R_DRY

T_REF = 270.0
P_REF = 1.0e5
VARS = ("u", "v", "t", "z", "q")


def energy_metric(levels_hpa, include_q: bool = True):
    """Per-channel weights of the energy metric and the channel groups it couples.

    Channel layout: u, v, t, z, q × L levels, then surface pressure (C = 5 L + 1). Returns
    (weights (C,), level group of every channel (C,), with the surface pressure in group L)."""
    lev = np.asarray(levels_hpa, dtype=float)
    L = len(lev)
    edges = np.concatenate([[0.0], 0.5 * (lev[1:] + lev[:-1]), [1000.0]])
    dp = np.diff(edges) * 100.0 / P_REF  # layer thickness / p_r
    per_var = {"u": 1.0, "v": 1.0, "t": CP_DRY / T_REF, "z": 0.0,
               "q": LATENT_HEAT**2 / (CP_DRY * T_REF) if include_q else 0.0}
    w = np.concatenate([per_var[v] * dp for v in VARS] + [[R_DRY * T_REF / P_REF**2]])
    group = np.concatenate([np.arange(L)] * len(VARS) + [[L]])
    return w, group


def group_covariance(P: torch.Tensor, weights, group, column: bool = False) -> torch.Tensor:
    """(..., C, K, K) per-channel error covariances → (..., G, K, K) energy-metric covariances of the groups
    (G = L + 1 levels-and-surface, or G = 1 for the whole column)."""
    w = torch.as_tensor(weights, dtype=P.dtype)
    g = torch.as_tensor(group if not column else np.zeros_like(group))
    G = int(g.max()) + 1
    out = torch.zeros(*P.shape[:-3], G, *P.shape[-2:], dtype=P.dtype)
    out.index_add_(P.dim() - 3, g, P * w[:, None, None])
    return out


def expand_group_weights(Sg: torch.Tensor, group, column: bool = False) -> torch.Tensor:
    """(..., G, K) weights of the groups → (..., C, K) weights of the channels."""
    g = torch.as_tensor(group if not column else np.zeros_like(group))
    return Sg.index_select(Sg.dim() - 2, g)


def spd_log(P: torch.Tensor) -> torch.Tensor:
    lam, U = torch.linalg.eigh(P)
    return (U * lam.clamp_min(1e-30).log()[..., None, :]) @ U.mT


def spd_exp(X: torch.Tensor) -> torch.Tensor:
    lam, U = torch.linalg.eigh(0.5 * (X + X.mT))
    return (U * lam.exp()[..., None, :]) @ U.mT


def affine_invariant_distance(P1: torch.Tensor, P2: torch.Tensor) -> torch.Tensor:
    """Riemannian distance on SPD(K): ‖log(P₁^{-1/2} P₂ P₁^{-1/2})‖_F (twice the Fisher-Rao distance)."""
    lam, U = torch.linalg.eigh(P1)
    isq = (U * lam.rsqrt()[..., None, :]) @ U.mT
    mu = torch.linalg.eigvalsh(isq @ P2 @ isq)
    return mu.log().pow(2).sum(-1).sqrt()


def spd_smooth_leads(P: torch.Tensor, kernel=(0.25, 0.5, 0.25), dim: int = 0, eps: float = 1e-9) -> torch.Tensor:
    """Kernel-weighted log-Euclidean Fréchet mean of P along the lead axis ``dim`` (edges renormalised).

    A small ridge eps × mean variance keeps singular covariances (a world without error, e.g. a forcing) finite."""
    P = P.movedim(dim, 0)
    D = P.shape[0]
    tr = torch.diagonal(P, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    eye = torch.eye(P.shape[-1], dtype=P.dtype)
    Lg = spd_log(P + eps * tr.clamp_min(1e-30) * eye)
    k = torch.as_tensor(kernel, dtype=P.dtype)
    h = len(kernel) // 2
    out = []
    for d in range(D):
        idx = [d + i - h for i in range(len(kernel)) if 0 <= d + i - h < D]
        kk = torch.stack([k[i] for i in range(len(kernel)) if 0 <= d + i - h < D])
        out.append(spd_exp((Lg[idx] * (kk / kk.sum())[:, *([None] * (Lg.dim() - 1))]).sum(0)))
    return torch.stack(out).movedim(0, dim)


@torch.no_grad()
def retract_slow(model, y: dict) -> dict:
    """Map a grid state y (dict as the model's input) onto the slow manifold of ``model.core`` (NNMI), as an
    increment: y + R[diag(balance(enc(y))) − diag(enc(y))]."""
    s = model.encode(y)
    inc = model.to_grid_increment(model.diagnose(s), model.diagnose(model.balance(s)))
    return {k: y[k] + inc[k] if k in inc else y[k] for k in y}
