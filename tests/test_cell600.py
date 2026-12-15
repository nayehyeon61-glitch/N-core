"""The 600-cell and the core's level-0 dual mesh (design.md §43)."""
import numpy as np

from ncore.manifold.cell600 import Cell600, shell_complex
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.trisk import DualMesh


def _match(p, q):
    """Index of the row of q that points the same way as each row of p (unit vectors)."""
    d = p @ q.T
    idx = d.argmax(1)
    assert np.allclose(d[np.arange(len(p)), idx], 1, atol=1e-9) and len(set(idx.tolist())) == len(p)
    return idx


def test_counts_and_shells():
    c = Cell600()
    assert (len(c.vertices), len(c.edges), len(c.triangles), len(c.cells)) == (120, 720, 1200, 600)
    assert np.allclose(np.linalg.norm(c.vertices, axis=1), 1)
    assert np.allclose(np.linalg.norm(c.vertices[c.edges[:, 0]] - c.vertices[c.edges[:, 1]], axis=1), 2 * np.sin(c.arc / 2))
    assert [len(c.shell(x)) for x in (0, 36, 60, 72, 90, 108, 120, 144, 180)] == [1, 12, 20, 12, 30, 12, 20, 12, 1]
    assert (c.adjacency().sum(1) == 12).all()  # the vertex figure is an icosahedron
    vals, mult = c.laplacian_spectrum()
    assert mult[:6].tolist() == [1, 4, 9, 16, 25, 36]  # the harmonics of S³ up to k = 5, each level unsplit
    assert abs(vals[1] / 3 - 1) < 0.04 and abs(vals[2] / 8 - 1) < 0.13


def test_shells_and_links_are_the_level0_dual_mesh():
    """Every shell lies in the directions of A, B or the rhombi of the level-0 mesh, and the 600-cell's edges between
    the shells are the incidences of the dual mesh's operators."""
    c = Cell600()
    d = DualMesh(SphereMesh.icosahedral(0))
    # one rotation takes the 600-cell's 36° shell onto the mesh's 12 vertices (both are icosahedra)
    ico, x = c.direction[c.shell(36)], np.asarray(d.x) / np.linalg.norm(d.x, axis=1, keepdims=True)
    i, j, k = 0, int(np.argsort(-(ico @ ico[0]))[1]), int(np.argsort(-(ico @ ico[0]))[2])
    best = None
    for a in range(12):
        nb = np.argsort(-(x @ x[a]))[1:6]
        for b in nb:
            for e in nb:
                if e == b or abs(x[b] @ x[e] - ico[j] @ ico[k]) > 1e-9:
                    continue
                r = np.linalg.solve(np.stack([ico[i], ico[j], ico[k]]), np.stack([x[a], x[b], x[e]])).T
                if np.allclose(r @ r.T, np.eye(3), atol=1e-9) and np.linalg.det(r) > 0:
                    best = r
    assert best is not None
    rot = lambda p: p @ best.T  # noqa: E731
    on = {"A": x, "B": np.asarray(d.cB) / np.linalg.norm(d.cB, axis=1, keepdims=True),
          "E": np.asarray(d.mid) / np.linalg.norm(d.mid, axis=1, keepdims=True)}
    idx = {chi: _match(rot(c.direction[c.shell(chi)]), on[kind]) for chi, kind in
           ((36, "A"), (60, "B"), (72, "A"), (90, "E"), (108, "A"), (120, "B"), (144, "A"))}
    s = shell_complex(d)
    pairs = {(36, 36): "AA", (60, 60): "BB", (36, 60): "AB", (72, 60): "AB", (72, 90): "AE", (60, 90): "BE",
             (90, 90): "EE", (36, 72): "same", (72, 108): "same", (108, 90): "AE", (120, 90): "BE", (108, 120): "AB",
             (144, 120): "AB", (144, 144): "AA", (120, 120): "BB", (108, 144): "same"}
    total = 0
    for (ca, cb), name in pairs.items():
        link = c.links(ca, cb)
        want = s[name][np.ix_(idx[ca], idx[cb])]
        assert np.array_equal(link, want), (ca, cb, name)
        total += int(link.sum()) // (2 if ca == cb else 1)
    assert total + 24 == 720  # every edge of the 600-cell but the 24 at the two poles is one of the mesh's incidences
    # the 30 cells with two A and two B corners are the rhombi: an edge of A and the edge of B across it
    n = 0
    for cell in c.cells:
        ch = sorted(c.chi[cell].tolist())
        if ch == [36, 36, 60, 60]:
            a, b = cell[c.chi[cell] == 36], cell[c.chi[cell] == 60]
            da, db = c.direction[a[0]] - c.direction[a[1]], c.direction[b[0]] - c.direction[b[1]]
            assert abs(da @ db) < 1e-9
            n += 1
    assert n == 30


def test_hopf_fibres():
    c = Cell600()
    base, fibre = c.hopf()
    assert len(base) == 12 and (np.bincount(fibre) == 10).all()  # an icosahedron, a decagon over each vertex
    d = np.sort(np.round(base @ base.T, 6), axis=1)
    assert np.allclose(d[:, -6:-1], 1 / 5**0.5)  # five neighbours at the icosahedron's angle
    base_d, fibre_d = c.hopf(c.dual_vertices())
    assert len(base_d) == 60 and (np.bincount(fibre_d) == 10).all()
