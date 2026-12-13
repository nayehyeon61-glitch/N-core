"""Non-uniform partitions of the sphere (design.md §29): vertices follow a density, the result is a valid
triangulation of the sphere, and the form calculus on it keeps its exact properties."""

import numpy as np
import pytest
import torch

from ncore.manifold import SphereMesh
from ncore.manifold.operators import ManifoldOperators
from ncore.manifold.partition import (
    SmoothDensity,
    TabulatedDensity,
    consistent_orientation,
    cvt_partition,
    icosahedral_points,
    load_partition,
    quality,
    save_partition,
    warp_partition,
)

LEVEL = 3                                    # 642 vertices: enough to see the density, cheap enough for a test


def band_density(contrast=2.0):
    """More activity in the mid-latitudes than in the tropics, like the core's one-day error."""
    xyz, _ = icosahedral_points(LEVEL)
    mesh = SphereMesh.icosahedral(LEVEL)
    lat = np.arcsin(xyz[:, 2])
    values = 1.0 + (contrast - 1.0) * np.sin(2 * lat) ** 2
    return SmoothDensity.fit(xyz, values, np.asarray(mesh.mass, dtype=np.float64), power=1.0, lmax=4), mesh


@pytest.fixture(scope="module")
def warped():
    rho, base = band_density()
    xyz, faces = warp_partition(TabulatedDensity(rho, samples=40_000), level=LEVEL, iters=1500)
    return rho, base, xyz, faces


def test_uniform_density_leaves_the_icosahedral_partition(tmp_path):
    xyz0, faces0 = icosahedral_points(LEVEL)
    xyz, faces = warp_partition(SmoothDensity.uniform(), level=LEVEL, iters=200)
    assert np.array_equal(faces, faces0)
    assert np.abs(xyz - xyz0).max() < 0.02    # edge lengths are equalised a little, nothing more


def test_warp_keeps_the_sphere_and_follows_the_density(warped):
    rho, base, xyz, faces = warped
    assert np.allclose(np.linalg.norm(xyz, axis=1), 1.0, atol=1e-12)
    V, F = len(xyz), len(faces)
    E = len({tuple(sorted(e)) for f in faces for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))})
    assert V - E + F == 2                     # Euler characteristic of the sphere: the topology does not change
    mesh = SphereMesh.from_simplicial(xyz, faces, base.radius)
    q = quality(mesh, rho)
    assert q["consistent_orientation"]
    assert q["dual_area_max_over_min"] > 1.3 * quality(base)["dual_area_max_over_min"]
    assert q["log_area_vs_log_density_slope"] < -0.5   # cells shrink where the density is high
    area = np.asarray(mesh.mass, dtype=np.float64)
    assert abs(area.sum() / (4 * np.pi * base.radius**2) - 1) < 0.02


def test_cvt_changes_connectivity_but_not_topology(warped):
    rho, base, xyz, _ = warped
    x, faces = cvt_partition(TabulatedDensity(rho, samples=40_000), start=xyz, iters=30, samples=40_000)
    V, F = len(x), len(faces)
    E = len({tuple(sorted(e)) for f in faces for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))})
    assert V - E + F == 2 and F == 2 * V - 4
    assert consistent_orientation(faces)
    mesh = SphereMesh.from_simplicial(x, faces, base.radius)
    assert quality(mesh)["negative_edge_weights"] == 0   # Delaunay: every cotangent weight is non-negative


def test_exact_identities_hold_on_a_warped_partition(warped, tmp_path):
    """d and ∧ are metric-free: global circulation and mass stay exact whatever the cell sizes."""
    rho, base, xyz, faces = warped
    path = str(tmp_path / "p.npz")
    save_partition(path, xyz, faces, coef=rho.coef, lmax=rho.lmax)
    mesh = load_partition(path)
    ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False)
    g = torch.Generator().manual_seed(0)
    a = torch.randn(mesh.n_vertices, generator=g, dtype=torch.float64)
    b = torch.randn(mesh.n_vertices, generator=g, dtype=torch.float64)
    mass = ops.mass
    lap = ops.laplacian(a)
    jac = ops.jacobian(a, b)
    scale_l = (mass * lap.abs()).sum()
    scale_j = (mass * jac.abs()).sum()
    assert (mass * lap).sum().abs() < 1e-10 * scale_l      # ∫ Δa dA = 0: an exact 2-form has no total
    assert (mass * jac).sum().abs() < 1e-10 * scale_j      # ∫ J(a, b) dA = 0: da ∧ db is exact
    assert (mass * a * jac).sum().abs() < 1e-10 * (mass * (a * jac).abs()).sum()   # ∫ a J(a, b) dA = 0


def test_a_density_too_steep_for_fixed_connectivity_is_refused():
    """Moving vertices alone folds faces over when the density asks for too much; that must not pass silently,
    because a folded face breaks Σ_faces ∫ da∧db = 0 (the test above) once it is re-oriented."""
    xyz, _ = icosahedral_points(2)
    lat = np.arcsin(xyz[:, 2])
    mesh = SphereMesh.icosahedral(2)
    rho = SmoothDensity.fit(xyz, 1.0 + 400.0 * np.sin(2 * lat) ** 2, np.asarray(mesh.mass, dtype=np.float64), power=1.0, lmax=4)
    with pytest.raises(ValueError, match="folded"):
        warp_partition(TabulatedDensity(rho, samples=20_000), level=2, iters=1500, step=0.3)
