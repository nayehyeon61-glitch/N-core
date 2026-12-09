"""Itô calculus on the manifold: Q-Wiener increments, and the SDE ⇄ PDE (Feynman–Kac) link."""

import math

import torch

from ncore.stochastic import ManifoldWiener, geometric_euler_maruyama


def test_wiener_increment_ito_rules(core, ops):
    """E[ΔW] = 0, area-mean E[ΔW²] = dt (Tr Q = |M| normalisation), ∫ΔW dA = 0, and the quadratic variation
    of a path Σ(ΔW)² → t·(mean variance) as the partition is refined (dW dW = Q dt)."""
    W = ManifoldWiener(core.hm_inv, core.hm_mu, ops.mass)
    g = torch.Generator().manual_seed(0)
    dt = 0.25
    dW = W.increment((4000,), dt, g).double()
    m = ops.mass.double()
    var = ((dW**2).mean(0) * m).sum() / m.sum()
    assert abs(var.item() / dt - 1) < 0.03
    assert (dW.mean(0).abs().max() / dt**0.5) < 0.12
    assert ops.mean(dW.float()).abs().max() < 1e-4  # ∫ΔW dA = 0: no constant mode
    # quadratic variation on [0, 1] with 400 increments (Itô: [W,W]_1 = Tr Q / |M| = 1 per unit area)
    path = W.increment((400,), 1 / 400, g).double()
    qv = (((path**2).sum(0)) * m).sum() / m.sum()
    assert abs(qv.item() - 1) < 0.1


def test_ito_isometry(core, ops):
    """E‖Σ_k G_k ΔW_k‖² = Σ_k G_k² E‖ΔW_k‖² for a non-anticipating (here deterministic) integrand."""
    W = ManifoldWiener(core.hm_inv, core.hm_mu, ops.mass)
    g = torch.Generator().manual_seed(1)
    n, dt = 20, 0.05
    G = torch.linspace(0.5, 2.0, n)
    I = sum(G[k] * W.increment((400,), dt, g) for k in range(n))
    m = ops.mass
    lhs = ((I**2).mean(0) * m).sum() / m.sum()
    rhs = (G**2).sum() * dt
    assert abs(lhs.item() / rhs.item() - 1) < 0.05


def _brownian_check(noise):
    """Brownian motion on S² (generator ½σ²Δ_g): E⟨x_t, x_0⟩ = exp(−σ²t) on the unit sphere, since the
    coordinate functions are Δ-eigenfunctions with eigenvalue −2."""
    g = torch.Generator().manual_seed(3)
    x0 = torch.tensor([0.3, -0.2, 0.93], dtype=torch.float64)
    x0 = (x0 / x0.norm()).expand(20000, 3).clone()
    sigma, T, n = 1.0, 0.5, 100
    xT = geometric_euler_maruyama(x0, None, sigma, T / n, n, noise=noise, generator=g)
    assert torch.allclose(xT.norm(dim=-1), torch.ones(len(xT), dtype=xT.dtype))
    est = (xT * x0).sum(-1).mean().item()
    assert abs(est - math.exp(-(sigma**2) * T)) < 0.01


def test_geometric_euler_maruyama_gaussian():
    _brownian_check("gaussian")  # Cheng–Zhang–Sra Eq. 1.2


def test_geometric_random_walk_non_gaussian():
    _brownian_check("rademacher")  # Eq. 1.3: non-Gaussian, frame-dependent noise → same diffusion limit


def test_feynman_kac_matches_mesh_heat_equation(mesh, ops64):
    """u(x,t) = E f(x_t^x) for Brownian particles  ==  heat equation ∂u/∂t = ½σ²Δ_g u solved with the mesh
    Laplace–Beltrami operator: the Lagrangian SDE and the Eulerian manifold PDE agree."""
    xyz = torch.tensor(mesh.xyz / mesh.radius)
    f = 3 * xyz[:, 2] ** 2 - 1 + xyz[:, 0]  # Y_2^0 + Y_1^1 type mixture
    a = mesh.radius
    sigma = 0.8 * a  # physical units: σ²/a² = 0.64 per unit time
    T, n = 0.6, 120
    # Eulerian: backward-Euler heat equation on the mesh
    u = f.clone()
    Kd, M = ops64.K_dense, ops64.mass
    A = torch.diag(M) + (T / n) * 0.5 * sigma**2 * Kd  # (M − ½σ²dt Δ_weak), SPD
    Lc = torch.linalg.cholesky(A)
    for _ in range(n):
        u = torch.cholesky_solve((M * u)[:, None], Lc)[:, 0]
    # Lagrangian: particles from one vertex
    i0 = 123
    g = torch.Generator().manual_seed(4)
    x = xyz[i0].expand(40000, 3).clone()
    xT = geometric_euler_maruyama(x, None, sigma, T / n, n, radius=a, generator=g)
    fT = 3 * xT[:, 2] ** 2 - 1 + xT[:, 0]
    assert abs(fT.mean().item() - u[i0].item()) < 0.02
