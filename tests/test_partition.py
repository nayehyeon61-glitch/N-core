"""Non-uniform partitions of the sphere (design.md §29): vertices follow a density, the result is a valid
triangulation of the sphere, and the form calculus on it keeps its exact properties."""

import numpy as np
import pytest
import torch

from ncore.manifold import SphereMesh
from ncore.manifold.operators import ManifoldOperators
from ncore.manifold.partition import (
    ShapeField,
    SmoothDensity,
    TabulatedDensity,
    consistent_orientation,
    cvt_partition,
    delaunay_flips,
    delaunay_sphere,
    edge_weights,
    embedding_metric,
    icosahedral_points,
    inverted_faces,
    load_partition,
    metric_partition,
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


# ---- tensor (metric) partitions and Delaunay edge flips (design.md §30) ----


def face_set(faces):
    return {tuple(sorted(f)) for f in np.asarray(faces).tolist()}


def test_edge_flips_reach_the_delaunay_triangulation():
    """Lawson: from any triangulation of the points, flipping the edges whose opposite angles sum to more than π ends
    at the Delaunay triangulation, the one with a non-negative cotangent weight on every edge."""
    xyz, faces = icosahedral_points(LEVEL)
    rng = np.random.default_rng(0)
    x = xyz + 0.022 * rng.standard_normal(xyz.shape)          # edges are 0.14 long: enough to break Delaunay, not to fold
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert not inverted_faces(x, faces).any()                 # flips re-connect a valid triangulation; they cannot unfold one
    assert (edge_weights(x, faces)[0] < -1e-9).sum() > 20     # the icosahedral connectivity is no longer Delaunay
    flipped, n = delaunay_flips(x, faces)
    assert n > 20
    assert (edge_weights(x, flipped)[0] > -1e-9).all()
    assert consistent_orientation(flipped) and len(flipped) == 2 * len(x) - 4
    assert face_set(flipped) == face_set(delaunay_sphere(x))  # the same triangulation as the convex hull gives


def test_embedding_metric_measures_the_lifted_edge():
    """g = P + α²∇φ⊗∇φ gives an edge the length it has on the lifted surface (x, αφ(x))."""
    mesh = SphereMesh.icosahedral(4)
    x, faces = mesh.xyz / mesh.radius, np.asarray(mesh.faces)
    lat, lon = mesh.lat, mesh.lon
    phi, alpha = np.sin(2 * lat) * np.cos(lon), 0.8
    g = embedding_metric(x, faces, [phi], [alpha])
    e = mesh.edges
    d = x[e[:, 1]] - x[e[:, 0]]
    gm = 0.5 * (g[e[:, 0]] + g[e[:, 1]])
    metric = np.sqrt(np.einsum("ni,nij,nj->n", d, gm, d))
    lifted = np.sqrt((d**2).sum(1) + alpha**2 * (phi[e[:, 1]] - phi[e[:, 0]]) ** 2)
    assert np.abs(metric / lifted - 1).max() < 0.03
    assert (lifted / np.sqrt((d**2).sum(1))).max() > 1.3      # and the lift does lengthen the edges across ∇φ


def north_south_shortening(x, faces):
    """Mean east–west over mean north–south extent of the edges near the equator (about 1 on the icosahedral mesh)."""
    e = SphereMesh.from_simplicial(x, faces, 1.0).edges
    m = 0.5 * (x[e[:, 0]] + x[e[:, 1]])
    d = x[e[:, 1]] - x[e[:, 0]]
    eq = np.abs(m[:, 2]) < 0.3
    dz = np.abs(d[eq, 2])
    return float(np.sqrt(np.maximum((d[eq] ** 2).sum(1) - dz**2, 0)).mean() / dz.mean())


@pytest.fixture(scope="module")
def stretched():
    """A virtual dimension z = α sin(latitude): cells should be short north–south, most at the equator."""
    xyz, faces = icosahedral_points(LEVEL)
    mesh = SphereMesh.icosahedral(LEVEL)
    g = embedding_metric(xyz, faces, [xyz[:, 2]], [1.0])
    shape = ShapeField.fit(xyz, g, np.asarray(mesh.mass, dtype=np.float64), lmax=4, cap=1.5, samples=40_000)
    tab = TabulatedDensity(SmoothDensity.uniform(), samples=40_000)
    x, f = metric_partition(tab, shape, xyz, faces, iters=2000)
    return shape, tab, mesh, xyz, faces, x, f


def test_shape_field_has_unit_determinant_and_the_asked_direction(stretched):
    shape = stretched[0]
    q = shape.points
    eq = np.abs(q[:, 2]) < 0.1
    assert abs(shape.ratio[eq].mean() - np.sqrt(2)) < 0.03    # √(1 + α²cos²φ) at the equator
    assert shape.ratio[np.abs(q[:, 2]) > 0.98].mean() < 1.08   # isotropic at the poles
    north = np.stack([-q[:, 2] * q[:, 0], -q[:, 2] * q[:, 1], 1 - q[:, 2] ** 2], 1)[eq]
    north /= np.linalg.norm(north, axis=1, keepdims=True)
    east = np.cross(north, q[eq])
    nn = np.einsum("ni,nij,nj->n", north, shape.tensors[eq], north)
    ee = np.einsum("ni,nij,nj->n", east, shape.tensors[eq], east)
    assert np.allclose(nn * ee, 1.0, atol=0.02)               # det Â = 1 (north and east are the eigenvectors here)
    assert (nn > 1.3).all() and (ee < 0.8).all()              # distances count more north–south


def test_metric_partition_is_more_uniform_in_the_metric_and_stays_a_sphere(stretched):
    shape, tab, mesh, xyz0, faces0, x, f = stretched
    assert consistent_orientation(f) and len(f) == 2 * len(x) - 4 and not inverted_faces(x, f).any()
    before = quality(SphereMesh.from_simplicial(xyz0, faces0, mesh.radius), tab, shape)
    after = quality(SphereMesh.from_simplicial(x, f, mesh.radius), tab, shape)
    assert after["metric_edge_cv"]["metric"] < 0.75 * before["metric_edge_cv"]["metric"]
    assert after["negative_edge_weights"] <= 0.01 * len(f) * 1.5     # the round-sphere Hodge star stays (almost) positive
    assert north_south_shortening(xyz0, faces0) < 1.1 and north_south_shortening(x, f) > 1.2
    assert after["valence"].get(7, 0) > 0                     # rows were removed and added: 5–7 pairs appeared


def test_fixed_connectivity_holds_only_part_of_a_metric(stretched):
    """Fewer cells around a latitude circle cannot be had by moving vertices: without flips most of the asked
    stretch is missing, and the mesh keeps its twelve 5-valent vertices."""
    shape, tab, mesh, xyz0, faces0, x, f = stretched
    xn, fn = metric_partition(tab, shape, xyz0, faces0, iters=1500, flips="none")
    assert np.array_equal(fn, faces0)
    assert north_south_shortening(xn, fn) < 0.5 * (north_south_shortening(xyz0, faces0) + north_south_shortening(x, f))


def test_flips_in_the_metric_give_its_delaunay_triangulation(stretched):
    shape, tab, mesh, _, _, x, f = stretched
    fm, n = delaunay_flips(x, f, shape)
    assert consistent_orientation(fm) and len(fm) == 2 * len(x) - 4
    assert (edge_weights(x, fm, shape)[0] < -1e-6).sum() == 0
