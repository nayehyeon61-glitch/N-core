"""The spectral cover over the two manifolds (design.md §36)."""

import numpy as np
import torch

from ncore.manifold.mesh import SphereMesh
from ncore.manifold.operators import ManifoldOperators
from ncore.manifold.spectral_cover import SpectralCover, real_harmonics


def _setup(level=3, n_max=12):
    mesh = SphereMesh.icosahedral(level, radius=1.0)
    ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False)
    ops.coboundary_form = True
    return mesh, ops, SpectralCover(mesh, n_max, quad=2, dtype=torch.float64)


def test_cells_of_the_dual_manifold_tile_the_sphere_and_harmonics_integrate_to_zero():
    mesh, ops, cov = _setup()
    assert abs(cov.total_area - 4 * np.pi) < 1e-12
    tot = (cov.mass[:, None] * cov.Bc).sum(0)  # ∫ Y_k dA over all cells
    assert abs(float(tot[0]) - np.sqrt(4 * np.pi)) < 1e-12 and float(tot[1:].abs().max()) < 1e-13


def test_transport_inside_the_cover_has_the_true_speed_for_forms_of_both_kinds():
    mesh, ops, cov = _setup()
    x = torch.as_tensor(mesh.xyz)
    psi = -x[:, 2]  # solid-body rotation: −J(ψ, Y) = −∂Y/∂λ
    n, m = 10, 5
    re, im = n * n + 2 * m - 1, n * n + 2 * m
    for kind, basis in (("cell", cov.Bc), ("point", cov.B)):
        t = -cov.jacobian(psi, basis[:, re], kind, ops.jacobian)
        true = m * basis[:, im]
        assert float((t - true).norm() / true.norm()) < 2e-3
    first = -ops.jacobian(psi, cov.B[:, re])
    assert float((first - m * cov.B[:, im]).norm() / (m * cov.B[:, im]).norm()) > 0.1  # the mesh alone: 2nd order


def test_circulation_is_exact_for_any_field_and_constants_are_not_moved():
    mesh, ops, cov = _setup()
    g = torch.Generator().manual_seed(0)
    psi = torch.randn(mesh.n_vertices, generator=g, dtype=torch.float64)
    x = torch.randn(3, mesh.n_vertices, generator=g, dtype=torch.float64)  # rough: mostly outside the cover
    for kind in ("cell", "point"):
        j = cov.jacobian(psi, x, kind, ops.jacobian)
        assert float((ops.mass * j).sum(-1).abs().max() / (ops.mass * j.abs()).sum(-1).max()) < 1e-12
        one = torch.ones(mesh.n_vertices, dtype=torch.float64)
        if kind == "cell":  # the constant 1 as cell values: (1/M_i)∫_cell dA
            one = cov.Bc[:, 0] / cov.B[0, 0]
        j1 = cov.jacobian(psi, one, kind, ops.jacobian)
        assert float(j1.abs().max()) < 1e-9 * float(j.abs().max())


def test_what_the_cover_does_not_see_goes_through_the_mesh_jacobian():
    mesh, ops, cov = _setup()
    x = torch.as_tensor(mesh.xyz)
    Y, deg = real_harmonics(mesh.xyz, 20)
    hi = torch.as_tensor(Y[:, 18 * 18 + 5])  # degree 18 > 12
    hi = hi - cov.reconstruct(cov.hat(hi))  # its part outside the cover
    psi = -x[:, 2]
    assert torch.allclose(cov.jacobian(psi, hi, "point", ops.jacobian), ops.jacobian(psi, hi), atol=1e-10)


def test_the_cover_inverts_the_laplacian_of_what_it_sees_exactly():
    mesh, ops, cov = _setup()
    n, k = 9, 9 * 9 + 4
    zeta = cov.Bc[:, k]  # cell values of Y_9
    psi_mesh = torch.zeros_like(zeta)  # whatever the mesh inverted: the cover's part is replaced
    _, dpsi, _ = cov.stream(psi_mesh, zeta=zeta)
    true = cov.edge_differential(-torch.eye(cov.n_coeff, dtype=torch.float64)[k] / (n * (n + 1)))
    assert float((dpsi - true).abs().max() / true.abs().max()) < 1e-10


def test_cover_dissipation_keeps_circulation_and_the_grid_scale_rate_and_spares_the_large_scales():
    from types import SimpleNamespace

    from ncore.dynamics.sigma import SigmaPrimitiveEquations

    mesh, ops, cov = _setup()
    core = SimpleNamespace(ops=ops, mu1=2.0, cover=cov, cover_dissipation=2.0)
    kil = lambda y: ops.laplacian(y) + 2.0 * y  # noqa: E731
    g = torch.Generator().manual_seed(1)
    z = torch.randn(2, mesh.n_vertices, generator=g, dtype=torch.float64)
    z = z - (ops.mass * z).sum(-1, keepdim=True) / ops.mass.sum()  # ∫ζ = 0, as in the core
    h = SigmaPrimitiveEquations._cover_hyper(core, z)
    assert float((ops.mass * h).sum(-1).abs().max()) < 1e-10 * float((ops.mass * h.abs()).sum(-1).max())

    def rate(f, n):
        b = cov.Bc[:, n * n + 1]
        return float((ops.mass * f(b) * b).sum() / (ops.mass * b * b).sum())

    top = cov.n_max
    assert abs(rate(lambda b: SigmaPrimitiveEquations._cover_hyper(core, b), top) / rate(lambda b: kil(kil(b)), top) - 1) < 0.05
    assert rate(lambda b: SigmaPrimitiveEquations._cover_hyper(core, b), 6) < 0.1 * rate(lambda b: kil(kil(b)), 6)


def test_the_four_eta_terms_on_the_edges_of_B_keep_circulation_and_divergence_and_are_exact_inside_the_cover():
    mesh, ops, cov = _setup()
    g = torch.Generator().manual_seed(2)
    K = cov.n_coeff
    eta, psi, chi = (torch.randn(2, K, generator=g, dtype=torch.float64) for _ in range(3))
    dz, dd = cov.eta_terms(eta, psi, chi)
    for t in (dz, dd):
        assert float((ops.mass * t).sum(-1).abs().max()) < 1e-12 * float((ops.mass * t.abs()).sum(-1).max())
    n, k = 7, 7 * 7 + 3
    one = torch.zeros(K, dtype=torch.float64)
    one[0] = 1 / float(cov.B[0, 0])  # η = 1
    y = torch.zeros(K, dtype=torch.float64)
    y[k] = 1.0
    dz, dd = cov.eta_terms(one, y, y)  # η = 1: −∇·u = −Δχ, k·∇×u = Δψ
    true = -n * (n + 1) * cov.Bc[:, k]
    assert float((dd - true).norm() / true.norm()) < 1e-3
    assert float((dz + true).norm() / true.norm()) < 1e-3
