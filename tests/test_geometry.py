"""Discrete de Rham complex, Hodge theory and curvature of the computational manifold."""

import numpy as np
import pytest

from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.manifold.complex import DeRhamComplex


@pytest.fixture(scope="module")
def small():
    m = SphereMesh.icosahedral(2, radius=1.0)
    return m, DeRhamComplex(m)


def test_dd_is_zero_and_euler_characteristic(small):
    _, c = small
    assert abs(c.d1 @ c.d0).max() == 0  # d∘d = 0 exactly (pure topology)
    assert c.euler_characteristic == 2


def test_betti_numbers_of_sphere(small):
    """Hodge–de Rham: dim ker Δ_k = (1, 0, 1) for S² — no harmonic 1-forms, so u♭ = ⋆dψ + dχ."""
    _, c = small
    assert c.betti_numbers() == (1, 0, 1)


def test_cotangent_stiffness_is_d0T_star1_d0(small):
    m, c = small
    ops = ManifoldOperators(m, poisson=False)
    np.testing.assert_allclose(c.stiffness().toarray(), ops.K_dense.double().numpy(), atol=1e-6)


def test_discrete_gauss_bonnet_and_curvature(mesh):
    c = DeRhamComplex(mesh)
    np.testing.assert_allclose(c.angle_defect.sum(), 4 * np.pi, rtol=1e-12)  # ∫K dA = 2πχ
    Ka2 = c.gauss_curvature * mesh.radius**2
    assert 0.99 < np.median(Ka2) < 1.01  # K ≈ 1/a² on the round sphere
