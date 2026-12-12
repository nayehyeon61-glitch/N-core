"""The icosahedral group I acting on the mesh, and the axis subgroup that the Coriolis term keeps (§13)."""

import numpy as np
import torch

from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.manifold.symmetry import _axis_rotation, icosahedral_rotations, polar_rotation, vertex_permutation


def _axis_subgroup(mesh):
    x = mesh.xyz / mesh.radius
    keep = []
    for k in (2, 3, 5):
        try:
            vertex_permutation(x, _axis_rotation(np.array([0.0, 0.0, 1.0]), 2 * np.pi / k))
            keep.append(k)
        except ValueError:
            pass
    return keep


def test_laplacian_commutes_with_icosahedral_rotations(mesh, ops):
    rots = icosahedral_rotations()
    assert len(rots) == 60
    x = mesh.xyz / mesh.radius
    f = torch.tensor(np.sin(3 * mesh.lat) * np.cos(2 * mesh.lon) + x[:, 0] * x[:, 1], dtype=torch.float32)
    for R in rots[1:60:7]:
        p = torch.as_tensor(vertex_permutation(x, R))
        lhs, rhs = ops.laplacian(f[p]), ops.laplacian(f)[p]
        assert (lhs - rhs).abs().max() < 1e-4 * rhs.abs().max()


def test_pole_vertex_orientation_keeps_c5():
    assert _axis_subgroup(SphereMesh.icosahedral(2)) == [2]
    rotated = SphereMesh.icosahedral(2, rotation=polar_rotation())
    assert _axis_subgroup(rotated) == [5]
    assert np.isclose(np.abs(rotated.lat).max(), np.pi / 2)
    # a rigid rotation leaves the intrinsic (Regge) geometry unchanged
    assert np.allclose(np.sort(rotated.area), np.sort(SphereMesh.icosahedral(2).area))
    ManifoldOperators(rotated)
