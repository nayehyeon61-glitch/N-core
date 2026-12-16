"""Mesh orientations as points of SO(3)/I (design.md §51)."""
import numpy as np
import pytest
import torch

from ncore.manifold.mesh import SphereMesh
from ncore.manifold.symmetry import icosahedral_rotations, interpolate_vertex_field, orientation_matrix


def test_orientation_matrix_forms():
    assert orientation_matrix("default") is None
    r = orientation_matrix([0.3, -0.2, 0.9])
    assert np.allclose(r @ r.T, np.eye(3)) and np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(orientation_matrix(r.ravel().tolist()), r)
    with pytest.raises(ValueError):
        orientation_matrix([1.0, 0.0])


def test_icosahedral_rotation_leaves_mesh_unchanged():
    # a rotation of I turns the mesh onto itself: it is the same point of SO(3)/I as the default orientation
    m0 = SphereMesh.icosahedral(2)
    for R in icosahedral_rotations()[:7]:
        m1 = SphereMesh.icosahedral(2, rotation=R)
        d = (m1.xyz / np.linalg.norm(m1.xyz, axis=1, keepdims=True)) @ (m0.xyz / np.linalg.norm(m0.xyz, axis=1,
                                                                                                  keepdims=True)).T
        assert np.allclose(d.max(1), 1.0)


def test_interpolation_exact_for_linear_and_close_for_smooth():
    m0 = SphereMesh.icosahedral(4)
    u0 = m0.xyz / np.linalg.norm(m0.xyz, axis=1, keepdims=True)
    R = orientation_matrix([0.4, 0.1, -0.7])
    pts = u0 @ R.T
    # the vertices themselves are reproduced
    f = np.sin(3 * u0[:, 0]) + u0[:, 2] ** 2
    assert np.allclose(interpolate_vertex_field(m0.xyz, m0.faces, f, u0), f)
    # a smooth field at turned points: error of a linear interpolant on ~480 km triangles
    g = lambda x: np.sin(2 * x[:, 0]) * np.cos(x[:, 1]) + x[:, 2]  # noqa: E731
    err = interpolate_vertex_field(m0.xyz, m0.faces, g(u0), pts) - g(pts)
    assert np.abs(err).max() < 5e-3
    # batch dimensions are kept
    two = interpolate_vertex_field(m0.xyz, m0.faces, np.stack([g(u0), 2 * g(u0)]), pts)
    assert two.shape == (2, len(pts)) and np.allclose(two[1], 2 * two[0])


def test_pi_tables_follow_the_turned_mesh():
    from ncore.stochastic.pifield import rotate_vertex_tables

    m0 = SphereMesh.icosahedral(3)
    u0 = m0.xyz / np.linalg.norm(m0.xyz, axis=1, keepdims=True)
    R = orientation_matrix([0.0, 0.5, 0.2])
    m1 = SphereMesh.icosahedral(3, rotation=R)
    x1 = m1.xyz / np.linalg.norm(m1.xyz, axis=1, keepdims=True)
    field = lambda x: 1 + x[:, 2] + 0.5 * x[:, 0] * x[:, 1]  # noqa: E731
    tables = {"xbar": torch.as_tensor(np.stack([field(u0)] * 2), dtype=torch.float32),
              "src": torch.as_tensor(np.stack([[field(u0)] * 2] * 3), dtype=torch.float32), "n_max": 4}
    out = rotate_vertex_tables(tables, m1.xyz)
    assert out["xbar"].shape == tables["xbar"].shape and out["src"].shape == tables["src"].shape
    assert torch.allclose(out["xbar"][0].double(), torch.as_tensor(field(x1)), atol=2e-2)
    assert out["mesh_rotation"] == "interpolated" and "mesh_rotation" not in tables
