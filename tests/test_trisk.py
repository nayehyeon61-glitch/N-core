"""Both manifolds carry variables: the discrete duality of A and B (design.md §37)."""

import numpy as np
import scipy.sparse as sp

from ncore.dynamics.dual_sw import TriskSW
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.trisk import DualMesh


def _mesh(level=3):
    return SphereMesh.icosahedral(level)


def test_the_cells_and_triangles_tile_the_sphere_and_the_sequences_are_exact():
    d = DualMesh(_mesh())
    a2 = 4 * np.pi * d.radius ** 2
    assert abs(d.area_cell.sum() / a2 - 1) < 1e-12 and abs(d.area_tri.sum() / a2 - 1) < 1e-12
    assert abs(d.CURL @ d.GRAD).max() < 1e-20 and abs(d.DIV @ d.SKEW).max() < 1e-20


def test_div_and_grad_are_adjoint_and_coriolis_does_no_work_and_the_f_plane_balance_holds():
    d = DualMesh(_mesh())
    rng = np.random.default_rng(0)
    phi, F = rng.standard_normal(d.n_cells), rng.standard_normal(d.n_edges)
    lhs, rhs = (d.area_cell * phi * (d.DIV @ F)).sum(), -(d.dc * d.dv * F * (d.GRAD @ phi)).sum()
    assert abs(lhs - rhs) < 1e-12 * abs(rhs)
    M = sp.diags(d.dc * d.dv) @ d.W
    assert abs(M + M.T).max() < 1e-13 * abs(M).max()
    cw, rd = d.CURL @ (d.W @ F), d.CELL_TO_VERTEX @ (d.DIV @ F)
    assert np.abs(cw + rd).max() < 1e-12 * np.abs(rd).max()


def test_the_perpendicular_reconstruction_carries_solid_body_rotation():
    d = DualMesh(_mesh(4))
    vel = np.cross(np.array([0, 0, 1.0]), d.mid)
    un, ut = np.einsum("ei,ei->e", vel, d.n_e), np.einsum("ei,ei->e", vel, d.t_e)
    rec = d.W @ un
    assert abs((rec * ut).sum() / (ut * ut).sum() - 1) < 0.01


def test_the_shallow_water_tendency_conserves_mass_and_energy():
    m = TriskSW(_mesh())
    d = m.d
    rng = np.random.default_rng(1)
    h = 5000 + 100 * rng.standard_normal(d.n_cells)
    u = 10 * rng.standard_normal(d.n_edges)
    dh, du = m.tendency([h, u])
    assert abs((d.area_cell * dh).sum()) < 1e-12 * (d.area_cell * np.abs(dh)).sum()
    eps = 1e-3
    de = (m.energy([h + eps * dh, u + eps * du]) - m.energy([h - eps * dh, u - eps * du])) / (2 * eps)
    scale = (d.area_edge * (d.CELL_TO_EDGE @ h) * np.abs(u * du)).sum()
    assert abs(de) < 1e-9 * scale
