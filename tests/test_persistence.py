import numpy as np
import torch

from ncore.manifold.mesh import SphereMesh
from ncore.manifold.persistence import (basin_persistence, diagram, grid_edges, lower_star_pairs,
                                        sliced_wasserstein)


def test_path_graph_pairs():
    #  values: two minima (0 at v0, 1 at v2) separated by a saddle 3 at v1; v2's component dies at v1
    f = np.array([0.0, 3.0, 1.0, 5.0])
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    pairs = lower_star_pairs(f, edges)
    assert pairs.tolist() == [[2, 1]]


def test_euler_characteristic_of_the_sphere():
    """Minima − saddles + maxima = 2 on the sphere; in persistence terms: (#low bars + 1) + (#high bars + 1) −
    #saddles = 2 where every bar's death is one saddle, checked through the counts of critical vertices."""
    mesh = SphereMesh.icosahedral(3)
    rng = np.random.default_rng(0)
    f = rng.standard_normal(mesh.n_vertices)
    E = mesh.edges
    nb = [[] for _ in range(mesh.n_vertices)]
    for a, b in E:
        nb[a].append(b)
        nb[b].append(a)
    n_min = sum(all(f[v] < f[w] for w in nb[v]) for v in range(mesh.n_vertices))
    n_max = sum(all(f[v] > f[w] for w in nb[v]) for v in range(mesh.n_vertices))
    lows, highs = lower_star_pairs(f, E), lower_star_pairs(-f, E)
    assert len(lows) == n_min - 1 and len(highs) == n_max - 1


def test_gaussian_lows_are_found_with_their_depth():
    mesh = SphereMesh.icosahedral(4)
    x = mesh.xyz / mesh.radius
    c1, c2 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    f = -3.0 * np.exp(-((x - c1) ** 2).sum(1) / 0.05) - 1.0 * np.exp(-((x - c2) ** 2).sum(1) / 0.05)
    D, pairs = diagram(torch.as_tensor(f), mesh.edges, min_persistence=0.1)
    assert D.shape[0] == 1  # the deeper low is the oldest component; the shallower one dies at the background
    assert abs(float(D[0, 1] - D[0, 0]) - 1.0) < 0.1
    assert np.linalg.norm(x[pairs[0, 0]] - c2) < 0.1


def test_gradient_reaches_centre_and_saddle():
    mesh = SphereMesh.icosahedral(3)
    g = torch.Generator().manual_seed(1)
    f = torch.randn(mesh.n_vertices, generator=g, dtype=torch.float64, requires_grad=True)
    D, pairs = diagram(f, mesh.edges)
    (D[0, 1] - D[0, 0]).backward()
    nz = torch.nonzero(f.grad).flatten().tolist()
    assert sorted(nz) == sorted(pairs[0].tolist())
    assert f.grad[pairs[0, 0]] == -1 and f.grad[pairs[0, 1]] == 1


def test_sliced_wasserstein_is_a_distance_and_stable():
    mesh = SphereMesh.icosahedral(3)
    g = torch.Generator().manual_seed(2)
    f = torch.randn(mesh.n_vertices, generator=g, dtype=torch.float64)
    D = diagram(f, mesh.edges)[0]
    assert float(sliced_wasserstein(D, D)) < 1e-12
    eps = 1e-3 * torch.randn(mesh.n_vertices, generator=g, dtype=torch.float64)
    near = float(sliced_wasserstein(D, diagram(f + eps, mesh.edges)[0]))
    far = float(sliced_wasserstein(D, diagram(2 * f, mesh.edges)[0]))
    assert 0 < near < 0.05 * far
    assert float(sliced_wasserstein(D, D[:0])) > 0  # against the empty diagram: the distance to the diagonal


def test_grid_is_a_sphere_and_basin_field():
    E = grid_edges(32, 64)
    lat = np.linspace(-87.2, 87.2, 32)[:, None] * np.pi / 180
    lon = np.arange(64)[None, :] * 2 * np.pi / 64
    f = (-2.0 * np.exp(-((lat - 0.8) ** 2 + (np.cos(lat) * np.sin((lon - 1.0) / 2) * 2) ** 2) / 0.05)
         + 0.2 * np.sin(lat)).ravel()
    D, pairs = diagram(torch.as_tensor(f), E, min_persistence=0.5)
    assert D.shape[0] == 1 or D.shape[0] == 0  # one deep low (or it is the global minimum itself)
    b = basin_persistence(f, E)
    assert b.shape == f.shape and b.min() >= 0
    if D.shape[0] == 1:
        assert b[pairs[0, 0]] == float(D[0, 1] - D[0, 0])


def test_topo_measure_loss_falls_toward_the_truth():
    from ncore.manifold.persistence import TopoMeasure
    mesh = SphereMesh.icosahedral(3)
    V = mesh.n_vertices
    g = torch.Generator().manual_seed(3)
    # a stand-in for the law's modes: an orthonormal basis and made-up degrees
    Q, _ = torch.linalg.qr(torch.randn(V, 40, generator=g, dtype=torch.float64))
    deg = torch.arange(40) // 4
    topo = TopoMeasure(mesh.edges, Q, Q.T, deg, 1.0, {"psi": [0], "temp": [1]})
    T = torch.randn(2, 2, 40, generator=g, dtype=torch.float64) @ Q.T
    F = (T + 0.5 * torch.randn(2, 2, 40, generator=g, dtype=torch.float64) @ Q.T).requires_grad_(True)
    assert float(topo.loss(T, T)) < 1e-12
    l0 = topo.loss(F, T)
    l0.backward()
    assert torch.isfinite(F.grad).all() and F.grad.abs().sum() > 0
    with torch.no_grad():
        l1 = topo.loss(F - 0.05 * F.grad / F.grad.abs().max(), T)
    assert float(l1) < float(l0)
    st = topo.stats(T, T)
    assert st["psi n"] == 1.0 and st["temp pers"] == 1.0 and st["psi sw"] == 0.0


def test_diagram_matching_events():
    from ncore.manifold.persistence import diagram_matching
    P = np.array([[0.0, 5.0], [1.0, 1.2]])
    Q = np.array([[0.1, 5.1], [2.0, 6.0]])
    pairs, died, born, cost = diagram_matching(P, Q)
    assert pairs == [(0, 0)] and died == [1] and born == [1]
    assert abs(cost - (0.1**2 + 0.1**2 + 2.0**2)) < 1e-9


def test_zigzag_follows_a_moving_blob_and_sees_birth_merge_split_death():
    from ncore.manifold.persistence import zigzag_h0
    # a path graph of 12 vertices; regions (value −1) are intervals
    E = np.array([[i, i + 1] for i in range(11)])

    def day(*intervals):
        f = np.zeros(12)
        for a, b, d in intervals:
            f[a:b] = d
        return f

    F = np.stack([
        day((0, 3, -2.0)),                     # one blob
        day((2, 5, -2.0)),                     # moved, overlaps → same bar
        day((4, 7, -2.0), (9, 11, -1.0)),      # moved; a new blob far away → birth
        day((5, 11, -1.5)),                    # the two meet → the younger ends by merge
        day((5, 7, -1.5), (9, 11, -1.2)),      # split → the elder goes on, a new bar by split
        day((9, 11, -1.2)),                    # the elder's region is gone → death
    ])
    bars = zigzag_h0(F, E, -0.5)
    first = [b for b in bars if b["how"] == "start"]
    assert len(first) == 1 and first[0]["death"] == 4 and first[0]["end"] == "death"
    born = [b for b in bars if b["how"] == "birth"]
    assert len(born) == 1 and born[0]["birth"] == 2 and born[0]["end"] == "merge" and born[0]["death"] == 2
    split = [b for b in bars if b["how"] == "split"]
    assert len(split) == 1 and split[0]["birth"] == 4 and split[0]["death"] is None
