"""Q-Wiener process on the manifold: the field-valued ``dW`` of the stochastic core.

A cylindrical (white-in-space) noise is not a function on M; the model noise is the Q-Wiener
process W_t = Σ_k √q_k β_k(t) e_k, with e_k the eigenfunctions of the Laplace–Beltrami operator of the
mesh (−Δe_k = μ_k e_k, ∫e_j e_k dA = δ_jk), independent scalar Brownian motions β_k, and the
Whittle–Matérn spectrum q_k ∝ (1 + ℓ²μ_k)^{−α}  (the covariance operator Q = c(1 − ℓ²Δ)^{−α}, i.e. the
solution of the SPDE (1 − ℓ²Δ)^{α/2} ξ = white noise on (M, g); Lindgren et al. 2011).

Itô calculus in differential form (the rules the tests check):

    dW dW = Q dt,     dW dt = 0,     dt dt = 0
    E[W_t] = 0 (martingale),   E‖∫G dW‖² = E∫‖G Q^{1/2}‖² dt (Itô isometry),   [W, W]_t = t·Tr Q.

The spectrum is normalised so that the area-mean pointwise variance of W_1 is 1, i.e. Tr Q = |M|.
"""

from __future__ import annotations

import torch
from torch import nn
from ncore.stochastic import rng


class ManifoldWiener(nn.Module):
    def __init__(self, eig_inv: torch.Tensor, eig_mu: torch.Tensor, mass: torch.Tensor,
                 length_scale_m: float = 1.5e6, alpha: float = 2.0, zero_mean: bool = True):
        """``eig_inv``: [modes, V], row k = eigenfunction e_k at the vertices (M-orthonormal, as
        ``PressurePrimitiveEquations.hm_inv``); ``eig_mu``: the eigenvalues μ_k ≥ 0 (ascending)."""
        super().__init__()
        q = (1 + length_scale_m**2 * eig_mu.double()) ** (-alpha)
        if zero_mean:
            q[0] = 0.0  # the constant mode: keeps ∫W dA = 0 (needed for ζ and δ on a closed manifold)
        q = q * mass.double().sum() / q.sum()  # Tr Q = |M|
        self.register_buffer("sqrt_q", q.sqrt().to(eig_inv.dtype), persistent=False)
        self.register_buffer("eig_inv", eig_inv, persistent=False)

    def increment(self, shape: tuple[int, ...], dt: float, generator: torch.Generator | None = None) -> torch.Tensor:
        """ΔW ~ N(0, Q·dt), shape [*shape, V]."""
        z = rng.randn(*shape, self.sqrt_q.shape[0], generator=generator, dtype=self.eig_inv.dtype,
                      device=self.eig_inv.device)
        return (z * (self.sqrt_q * dt**0.5)) @ self.eig_inv
