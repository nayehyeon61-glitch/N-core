"""The 600-cell, the regular 4-polytope that holds the core's two staggered manifolds (design.md §43).

Its 120 vertices are the unit icosians, the double cover of the icosahedron's rotations, on S³ ⊂ R⁴. Seen from one
vertex (the first coordinate w = cos χ as the fourth direction) they lie on shells

    χ =   0°   36°   60°   72°   90°   108°  120°  144°  180°
          1    12    20    12    30    12    20    12    1
          P    A     B     A     E     A     B     A     P'

whose directions in R³ are those of the core's level-0 mesh: A = the icosahedron's vertices (the cells of the
triangulation's dual), B = its face centres (the dodecahedron: the dual manifold), E = its edge midpoints (the
icosidodecahedron: the rhombi that carry the wind). Four icosahedral shells, two dual shells, one rhombus shell.

The 720 edges, all of one length (36° on S³), are the incidences the dual core's operators use:

    A–A  (30 on a shell)    the icosahedron's edges                       Laplacian on A, GRAD along a rhombus' A diagonal
    B–B  (30)               the dodecahedron's edges                      SKEW along a rhombus' B diagonal
    A–B  (60)               a face centre and its 3 corners               CELL_TO_VERTEX / VERTEX_TO_CELL (the kites)
    A–E  (60)               an edge midpoint and its 2 end vertices       DIV / GRAD
    B–E  (60)               an edge midpoint and the 2 faces beside it    CURL / SKEW
    E–E  (60)               two rhombi that share a triangle and a vertex
    A–A  (12 across shells) the same vertex one shell further

and among its 600 tetrahedral cells, the 30 with two A and two B corners are the rhombi themselves: an edge of A and
the edge of B that crosses it at right angles.

The Hopf map q ↦ q n q̄ with n a 5-fold axis sends the 120 vertices onto the 12 vertices of an icosahedron, 10 on each
fibre: a field on A with a 10-step phase. (The 600 cell centres, the vertices of the dual 120-cell, go to 60 points,
3 around each face centre, 10 on each fibre.)

Only level 0 is a regular polytope. ``shell_complex`` gives the same ladder of shells on the working mesh, where the
links are the dual mesh's own stencils.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import ConvexHull

__all__ = ["Cell600", "SHELLS", "shell_complex"]

PHI = (1 + 5**0.5) / 2
# (polar angle on S³ in degrees, kind) of the shells seen from a vertex
SHELLS = ((0, "P"), (36, "A"), (60, "B"), (72, "A"), (90, "E"), (108, "A"), (120, "B"), (144, "A"), (180, "P"))


def _even_permutations(n: int):
    for p in itertools.permutations(range(n)):
        if sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n)) % 2 == 0:
            yield p


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Cell600:
    """Vertices [120, 4] on the unit S³, edges [720, 2], triangles [1200, 3], cells [600, 4] (vertex indices)."""

    def __init__(self):
        pts = set()
        for i in range(4):
            for s in (1.0, -1.0):
                v = [0.0] * 4
                v[i] = s
                pts.add(tuple(v))
        pts.update(itertools.product((0.5, -0.5), repeat=4))
        base = (PHI / 2, 0.5, 1 / (2 * PHI), 0.0)
        for p in _even_permutations(4):
            for s in itertools.product((1, -1), repeat=4):
                v = [0.0] * 4
                for k in range(4):
                    v[p[k]] = s[k] * base[k]
                pts.add(tuple(round(x, 12) + 0.0 for x in v))
        self.vertices = np.array(sorted(pts))
        self.cells = np.unique(np.sort(ConvexHull(self.vertices).simplices, 1), axis=0)
        self.edges = np.array(sorted({e for c in self.cells for e in itertools.combinations(c.tolist(), 2)}))
        self.triangles = np.array(sorted({t for c in self.cells for t in itertools.combinations(c.tolist(), 3)}))
        self.arc = 2 * np.arcsin(0.5 / PHI)  # edge length on S³ (36°)
        # shells seen from the vertex (1, 0, 0, 0)
        self.chi = np.round(np.degrees(np.arccos(np.clip(self.vertices[:, 0], -1, 1)))).astype(int)
        self.kind = np.array([dict(SHELLS)[c] for c in self.chi])
        d = np.zeros((120, 3))
        m = (self.chi % 180) != 0
        d[m] = _unit(self.vertices[m, 1:])
        self.direction = d  # where the vertex lies on S² (0 for the two poles)

    def shell(self, chi: int) -> np.ndarray:
        return np.where(self.chi == chi)[0]

    def adjacency(self) -> np.ndarray:
        a = np.zeros((120, 120))
        a[self.edges[:, 0], self.edges[:, 1]] = 1
        return a + a.T

    def links(self, chi_a: int, chi_b: int) -> np.ndarray:
        """[n_a, n_b] 0/1: the edges between two shells (rows and columns in the order of ``shell``)."""
        return self.adjacency()[np.ix_(self.shell(chi_a), self.shell(chi_b))]

    def dual_vertices(self) -> np.ndarray:
        """The 600 vertices of the dual 120-cell (the cell centres, on S³)."""
        return _unit(self.vertices[self.cells].mean(1))

    def laplacian_spectrum(self):
        """Eigenvalues of the graph Laplacian scaled to −Δ on the unit S³ (12 neighbours at arc h: λ/(2h²)) and their
        multiplicities; the continuum has k(k+2) with multiplicity (k+1)²."""
        a = self.adjacency()
        ev = np.linalg.eigvalsh(np.diag(a.sum(1)) - a) / (2 * self.arc**2)
        vals, mult = np.unique(np.round(ev, 6), return_counts=True)
        return vals, mult

    @staticmethod
    def _qmul(a, b):
        a0, a1, a2, a3 = np.moveaxis(a, -1, 0)
        b0, b1, b2, b3 = np.moveaxis(b, -1, 0)
        return np.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                         a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], -1)

    def hopf(self, points: np.ndarray | None = None, axis: np.ndarray | None = None):
        """The Hopf map q ↦ q n q̄ ∈ S² (fibre through q: q exp(n t)) and the fibre index of every point.
        ``axis``: n, by default a 5-fold axis of the icosians (the direction of a vertex of the 36° shell)."""
        q = self.vertices if points is None else points
        n = self.direction[self.shell(36)[0]] if axis is None else np.asarray(axis, float)
        nq = np.tile(np.concatenate([[0.0], n]), (len(q), 1))
        x = self._qmul(self._qmul(q, nq), q * np.array([1.0, -1, -1, -1]))[:, 1:]
        reps, lab = [], np.zeros(len(x), int)
        for i, p in enumerate(x):
            for k, r in enumerate(reps):
                if np.linalg.norm(p - r) < 1e-6:
                    lab[i] = k
                    break
            else:
                reps.append(p)
                lab[i] = len(reps) - 1
        return np.array(reps), lab


def shell_complex(dual) -> dict:
    """The ladder of shells of the 600-cell on a dual mesh (``ncore.manifold.trisk.DualMesh``): for every pair of
    neighbouring shell kinds the 0/1 incidence [n_a, n_b] the mesh's own stencils give. At level 0 these are the
    600-cell's links between the shells (tests/test_cell600.py); on the working mesh they are the same operators'
    sparsity, and the complex is no longer regular (as the level-4 triangulation is no longer an icosahedron)."""
    nz = lambda m: (abs(m) > 0).astype(float).toarray()  # noqa: E731
    div, curl, c2v = nz(dual.DIV), nz(dual.CURL), nz(dual.CELL_TO_VERTEX)
    ae = div  # [A, E]: an edge and its two end cells
    be = curl  # [B, E]: an edge and the two triangles beside it
    ab = c2v.T  # [A, B]: a triangle centre and its three corners
    aa = ((ae @ ae.T) > 0).astype(float)
    np.fill_diagonal(aa, 0)  # cells that share an edge
    bb = ((be @ be.T) > 0).astype(float)
    np.fill_diagonal(bb, 0)  # triangles that share an edge
    ee = (((ae.T @ ae) > 0) & ((be.T @ be) > 0)).astype(float)
    np.fill_diagonal(ee, 0)  # rhombi that share a cell and a triangle
    return {"AA": aa, "BB": bb, "AB": ab, "AE": ae, "BE": be, "EE": ee, "same": np.eye(ae.shape[0])}
