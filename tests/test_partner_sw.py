"""Complex partners of the two manifolds (design.md §39): the exchange is exact, and memory-less partners are ∇⁴."""
import numpy as np
import pytest

from ncore.dynamics.dual_sw import TriskPartnerSW, rk4
from ncore.manifold.mesh import SphereMesh

A = 6.371e6


@pytest.fixture(scope="module")
def mesh():
    return SphereMesh.icosahedral(3, radius=A)


def _state(m, seed=0):
    rng = np.random.default_rng(seed)
    d = m.d
    h = 5500 + 50 * rng.standard_normal(d.n_cells)
    u = 5 * rng.standard_normal(len(d.dc))
    cA = rng.standard_normal(len(u)) + 1j * rng.standard_normal(len(u))
    return h, u, cA, cA[::-1].copy()


@pytest.mark.parametrize("quaternion", [False, True])
def test_exchange_is_exact(mesh, quaternion):
    """Kinetic energy that leaves the wind arrives in the partners (γ = 0, any κ per edge, any Ω)."""
    m = TriskPartnerSW(mesh, nu4=1e16, gamma=0.0, omega="f", quaternion=quaternion)
    m.kappa = np.sqrt(1e16 / 3600) * (1 + 0.3 * np.sin(np.arange(len(m.f_e))))
    h, u, cA, cB = _state(m)
    d = m.d
    he = d.CELL_TO_EDGE @ h
    du = (m.H / he) * (m.Ld @ (m.kappa * cA.real) + m.Lr @ (m.kappa * cB.real))
    _, _, dA, dB = m.tendency([h, u, cA, cB])
    d_ke = 2 * (d.area_edge * he * u * du).sum()
    d_p = 2 * (d.area_edge * m.H * (np.real(np.conj(cA) * dA) + np.real(np.conj(cB) * dB))).sum()
    assert abs(d_ke + d_p) < 1e-12 * abs(d_ke)


def test_memoryless_partner_is_hyperdiffusion(mesh):
    """γ ≫ every other rate, κ² = νγ, at rest depth: one hour of partner exchange alone equals one hour of −ν LAP² u."""
    nu = 1e16
    m = TriskPartnerSW(mesh, nu4=nu, gamma=1 / 60.0, omega=0.0)
    _, u, _, _ = _state(m, seed=1)
    m.H = 5500.0
    k = m.kappa

    def exchange(y):
        u, cA, cB = y
        du = m.Ld @ (k * cA.real) + m.Lr @ (k * cB.real)
        return [du, -k * (m.Ld @ u) - m.gamma * cA, -k * (m.Lr @ u) - m.gamma * cB]

    z = np.zeros(len(u), dtype=np.complex128)
    y = [u, z, z.copy()]
    for _ in range(360):
        y = rk4(exchange, y, 10.0)
    lap = m.LAP
    y_ref = [u]
    for _ in range(36):
        y_ref = rk4(lambda y: [-nu * (lap @ (lap @ y[0]))], y_ref, 100.0)
    du, du_ref = y[0] - u, y_ref[0] - u
    assert np.linalg.norm(du - du_ref) < 0.05 * np.linalg.norm(du_ref)
