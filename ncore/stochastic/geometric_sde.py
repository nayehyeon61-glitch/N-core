"""Geometric SDEs on the sphere: the Lagrangian (particle) counterpart of the core's PDEs.

Following Cheng, Zhang & Sra, "Theory and Algorithms for Diffusion Processes on Riemannian
Manifolds" (arXiv:2204.13665), the SDE on (M, g)

    dx(t) = β(x(t)) dt + σ dB^g_t                                    (their Eq. 1.1)

is simulated by the *geometric Euler–Maruyama* step

    x_{k+1} = Exp_{x_k}( δ β(x_k) + √δ σ ξ_k ),   ξ_k ~ N_{x_k}(0, I) on T_{x_k}M     (Eq. 1.2)

whose one-step error is O(δ^{3/2}) and whose W₁ distance to the exact diffusion is Õ(δ^{1/2})
(their Lemma 4 / Theorem 1; the constants depend on the Ricci curvature, which on the round
sphere of radius a is the constant 1/a²). The random-walk variant (their Eq. 1.3) replaces the
Gaussian by any zero-mean, identity-covariance tangent noise (here: Rademacher in an orthonormal
frame) and converges to the same SDE (their Theorem 2).

Why this belongs to a dynamical core. By Itô's formula on the manifold,

    d f(x_t) = ( ⟨df, β⟩ + ½σ² Δ_g f ) dt + σ ⟨df, dB^g⟩,

so u(x, t) = E[f(x_t) | x_0 = x] solves the Kolmogorov backward equation ∂u/∂t = β·∇u + ½σ²Δ_g u
(Feynman–Kac), and the law ρ of x_t solves the Fokker–Planck equation ∂ρ/∂t = −div(ρβ) + ½σ²Δ_g ρ.
With β the wind, these are exactly the advection–diffusion equations the Eulerian core solves with
J, D and the Laplace–Beltrami operator: Brownian motion on (S², g) *is* the stochastic process whose
generator is ½Δ_g. ``tests/test_stochastic.py`` checks this PDE ⇄ SDE correspondence numerically
against the mesh operators.

All points are unit vectors in R³ (the embedding is used only to evaluate Exp); lengths are scaled
by ``radius``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def exp_map(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Riemannian exponential map on the unit sphere: follow the great circle from x with tangent v."""
    n = v.norm(dim=-1, keepdim=True)
    y = torch.cos(n) * x + torch.sinc(n / torch.pi) * v  # sin(n)/n · v, smooth at n = 0
    return y / y.norm(dim=-1, keepdim=True)


def tangent_frame(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An orthonormal basis (E¹, E²) of T_xS² (any choice: N_x(0, I) does not depend on it)."""
    ref = torch.zeros_like(x)
    ref[..., 2] = 1.0
    alt = torch.zeros_like(x)
    alt[..., 0] = 1.0
    ref = torch.where((x[..., 2:].abs() > 0.9), alt, ref)
    e1 = torch.cross(ref, x, dim=-1)
    e1 = e1 / e1.norm(dim=-1, keepdim=True)
    return e1, torch.cross(x, e1, dim=-1)


def tangent_noise(x: torch.Tensor, kind: str = "gaussian", generator: torch.Generator | None = None) -> torch.Tensor:
    """ξ(x) ∈ T_xS² with zero mean and identity covariance.

    ``gaussian``: N_x(0, I) (Eq. 1.2). ``rademacher``: ±1 coefficients in a frame — non-Gaussian and
    not invariant under parallel transport, the setting of Eq. 1.3.
    """
    e1, e2 = tangent_frame(x)
    shape = (*x.shape[:-1], 2)
    if kind == "gaussian":
        c = torch.randn(shape, generator=generator, dtype=x.dtype)
    elif kind == "rademacher":
        c = torch.randint(0, 2, shape, generator=generator).to(x.dtype) * 2 - 1
    else:
        raise ValueError(kind)
    return c[..., :1] * e1 + c[..., 1:] * e2


def geometric_euler_maruyama(
    x0: torch.Tensor,
    drift: Callable[[torch.Tensor], torch.Tensor] | None,
    sigma: float,
    dt: float,
    n_steps: int,
    radius: float = 1.0,
    noise: str = "gaussian",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Integrate dx = β(x)dt + σ dB^g on the sphere of radius ``radius`` from unit vectors ``x0`` [..., 3].

    ``drift(x)`` returns tangent vectors in physical units (e.g. m/s); ``sigma`` in length/√time.
    """
    x = x0
    for _ in range(n_steps):
        step = (sigma * dt**0.5) * tangent_noise(x, noise, generator)
        if drift is not None:
            b = drift(x)
            step = step + dt * (b - (b * x).sum(-1, keepdim=True) * x)
        x = exp_map(x, step / radius)
    return x
