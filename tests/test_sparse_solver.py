"""The sparse-LU solvers (mesh level ≥ 5) reproduce the dense pseudo-inverse / eigenbasis solvers."""

import numpy as np
import torch

from ncore.dynamics import CoreState, PressurePrimitiveEquations
from ncore.manifold import ManifoldOperators, SphereMesh

LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])


def _pair(level=3):
    mesh = SphereMesh.icosahedral(level)
    d = ManifoldOperators(mesh, dtype=torch.float64, solver="dense")
    s = ManifoldOperators(mesh, dtype=torch.float64, solver="sparse")
    return mesh, d, s


def test_poisson_and_lambda_max_match():
    mesh, d, s = _pair()
    assert abs(d.lambda_max - s.lambda_max) / d.lambda_max < 1e-6
    x = torch.randn(4, mesh.n_vertices, dtype=torch.float64)
    assert torch.allclose(d.inverse_laplacian(x), s.inverse_laplacian(x), rtol=1e-8, atol=1e-6 * x.abs().max())


def test_poisson_gradient_matches_dense():
    mesh, d, s = _pair()
    x = torch.randn(3, mesh.n_vertices, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, mesh.n_vertices, dtype=torch.float64)
    gd, = torch.autograd.grad((d.inverse_laplacian(x) * w).sum(), x)
    gs, = torch.autograd.grad((s.inverse_laplacian(x) * w).sum(), x)
    assert torch.allclose(gd, gs, rtol=1e-7, atol=1e-9 * gd.abs().max())


def test_implicit_inverse_and_step_match():
    mesh, d, s = _pair()
    cd, cs = PressurePrimitiveEquations(d, LEVELS), PressurePrimitiveEquations(s, LEVELS)
    V, L = mesh.n_vertices, len(LEVELS)
    g = torch.Generator().manual_seed(0)
    st = CoreState(1e-5 * torch.randn(2, L, V, generator=g, dtype=torch.float64),
                   1e-6 * torch.randn(2, L, V, generator=g, dtype=torch.float64),
                   250 + 5 * torch.randn(2, L, V, generator=g, dtype=torch.float64),
                   1e-3 * torch.rand(2, L, V, generator=g, dtype=torch.float64),
                   500 * torch.randn(2, V, generator=g, dtype=torch.float64))
    a, b = cd.implicit_inverse(st, 600.0), cs.implicit_inverse(st, 600.0)
    for f in ("div", "temp", "phib"):
        x, y = getattr(a, f), getattr(b, f)
        assert torch.allclose(x, y, rtol=1e-7, atol=1e-7 * x.abs().max()), f
    a, b = cd.integrate(st, 3600.0, 2), cs.integrate(st, 3600.0, 2)
    for f in ("zeta", "div", "temp", "q", "phib"):
        x, y = getattr(a, f), getattr(b, f)
        assert torch.allclose(x, y, rtol=1e-6, atol=1e-6 * x.abs().max()), f
