"""Both manifolds carry variables: the discrete duality of the triangulation A and its circumcentric dual B.

The two staggered icosahedral manifolds (design.md §33) as a C-grid (TRiSK: Thuburn, Ringler, Skamarock & Klemp 2009;
Ringler, Thuburn, Klemp & Skamarock 2010), design.md §37:

    A's vertices i (2,562 at level 4)  — the cells of B (Voronoi): scalars as cell averages (h, T, q, pₛ: 2-forms / area)
    the rhombi e (7,680)               — A edge ⟂ B edge: the wind as the normal velocity u_e across the B edge = along
                                          the A edge (a 1-form on A's edges, a flux form on B's edges)
    B's vertices v (5,120)             — the triangles of A: vorticity, potential vorticity (circulation of A's edges)

The operators are incidence matrices with the two metrics, and they come in adjoint pairs, which is where energy
flows:

    GRAD  A → rhombi    (φ_i2 − φ_i1)/dc_e                     DIV   rhombi → A    (1/A_i) Σ n_ei dv_e F_e
    CURL  rhombi → B    (1/A_v) Σ t_ev dc_e u_e                 SKEW  B → rhombi    (ψ_v2 − ψ_v1)/dv_e
    W     rhombi → rhombi: the tangential (perpendicular) flux from the normal fluxes of the two cells of the edge

    Σ_i A_i φ_i DIV(F)_i = −Σ_e dc_e dv_e F_e GRAD(φ)_e        (A ↔ rhombi: pressure work ↔ kinetic energy)
    CURL ∘ GRAD = 0, DIV ∘ SKEW = 0                              (exact sequences: no spurious sources)
    dc_e dv_e W_ee' = −dc_e' dv_e' W_e'e                         (Coriolis does no work)
    CURL ∘ W = −R̃ ∘ DIV                                          (f-plane: ∂ζ/∂t = −fδ exactly, geostrophic modes stay)

where R̃_vi = (kite area of i in v) / A_v. The geometry is spherical (great-circle lengths, spherical areas).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ncore.manifold.mesh import SphereMesh


def _sph_tri_area(a, b, c):
    """Unsigned area of the spherical triangles (a, b, c), unit vectors [..., 3]."""
    num = np.abs(np.einsum("...i,...i->...", a, np.cross(b, c)))
    den = 1 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c) + np.einsum("...i,...i->...", c, a)
    return 2 * np.arctan2(num, den)


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class DualMesh:
    """The C-grid of the two manifolds over a :class:`SphereMesh` (any Delaunay triangulation of the sphere with acute
    triangles). All lengths in metres, areas in m². Operators are ``scipy.sparse`` CSR matrices."""

    def __init__(self, mesh: SphereMesh):
        a = float(mesh.radius)
        x = np.asarray(mesh.xyz, dtype=np.float64) / a
        F = np.asarray(mesh.faces)
        V, nF = len(x), len(F)
        # B's vertices: circumcentres of A's faces (on the sphere, the normalised normal of the flat face)
        nrm = _unit(np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]]))
        cB = nrm * np.sign(np.einsum("fi,fi->f", nrm, x[F[:, 0]]))[:, None]
        # edges with their two faces
        edges: dict[tuple[int, int], list[int]] = {}
        for f, (p, q, r) in enumerate(F):
            for i, j in ((p, q), (q, r), (r, p)):
                edges.setdefault((min(i, j), max(i, j)), []).append(f)
        ek = np.array(list(edges.keys()))
        fg = np.array(list(edges.values()))
        i1, i2 = ek[:, 0], ek[:, 1]
        E = len(i1)
        mid = _unit(x[i1] + x[i2])
        n_e = _unit(x[i2] - x[i1] - np.einsum("ei,ei->e", x[i2] - x[i1], mid)[:, None] * mid)  # i1 → i2, tangent
        t_e = np.cross(mid, n_e)  # k × n
        v1, v2 = fg[:, 0].copy(), fg[:, 1].copy()
        swap = np.einsum("ei,ei->e", cB[v2] - cB[v1], t_e) < 0  # t points from v1 to v2
        v1[swap], v2[swap] = fg[swap, 1], fg[swap, 0]
        dc = np.arccos(np.clip(np.einsum("ei,ei->e", x[i1], x[i2]), -1, 1)) * a
        dv = np.arccos(np.clip(np.einsum("ei,ei->e", cB[v1], cB[v2]), -1, 1)) * a
        # kites: the part of cell i inside triangle v, corners x_i, m_ij, c_v, m_ik
        kite = np.zeros((nF, 3))
        for k in range(3):
            p, q, r = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
            m_pq, m_pr = _unit(x[p] + x[q]), _unit(x[p] + x[r])
            kite[:, k] = (_sph_tri_area(x[p], m_pq, cB) + _sph_tri_area(x[p], cB, m_pr)) * a * a
        area_cell = np.zeros(V)
        np.add.at(area_cell, F.ravel(), kite.ravel())
        area_tri = kite.sum(1)
        # orientation of the A edge i1 → i2 around the triangle v (+1 counter-clockwise seen from outside)
        def ccw(v):
            return np.sign(np.einsum("ei,ei->e", np.cross(x[i1] - cB[v], x[i2] - cB[v]), cB[v]))
        t_v1, t_v2 = ccw(v1), ccw(v2)
        e_idx = np.arange(E)
        self.DIV = sp.csr_matrix((np.concatenate([dv, -dv]) / area_cell[np.concatenate([i1, i2])],
                                  (np.concatenate([i1, i2]), np.concatenate([e_idx, e_idx]))), shape=(V, E))
        self.GRAD = sp.csr_matrix((np.concatenate([-1 / dc, 1 / dc]), (np.concatenate([e_idx, e_idx]),
                                   np.concatenate([i1, i2]))), shape=(E, V))
        self.CURL = sp.csr_matrix((np.concatenate([t_v1 * dc, t_v2 * dc]) / area_tri[np.concatenate([v1, v2])],
                                   (np.concatenate([v1, v2]), np.concatenate([e_idx, e_idx]))), shape=(nF, E))
        self.SKEW = sp.csr_matrix((np.concatenate([-1 / dv, 1 / dv]), (np.concatenate([e_idx, e_idx]),
                                   np.concatenate([v1, v2]))), shape=(E, nF))
        # cell ↔ vertex (kite weights): h_v = Σ_i R̃_vi h_i, R̃_vi = kite / A_v; and R_iv = kite / A_i
        rows, cols = np.repeat(np.arange(nF), 3), F.ravel()
        self.CELL_TO_VERTEX = sp.csr_matrix((kite.ravel() / area_tri[rows], (rows, cols)), shape=(nF, V))
        self.VERTEX_TO_CELL = sp.csr_matrix((kite.ravel() / area_cell[cols], (cols, rows)), shape=(V, nF))
        self.CELL_TO_EDGE = sp.csr_matrix((np.full(2 * E, 0.5), (np.concatenate([e_idx, e_idx]),
                                           np.concatenate([i1, i2]))), shape=(E, V))
        self.VERTEX_TO_EDGE = sp.csr_matrix((np.full(2 * E, 0.5), (np.concatenate([e_idx, e_idx]),
                                             np.concatenate([v1, v2]))), shape=(E, nF))
        # kinetic energy at cells: K_i = (1/A_i) Σ_e∈i (dc_e dv_e / 4) u_e²
        self.KE = sp.csr_matrix((np.concatenate([dc * dv / 4, dc * dv / 4]) / area_cell[np.concatenate([i1, i2])],
                                 (np.concatenate([i1, i2]), np.concatenate([e_idx, e_idx]))), shape=(V, E))
        self.W = self._trisk_weights(x, F, i1, i2, v1, v2, kite, area_cell, dc, dv)
        self.radius, self.x, self.cB = a, x, cB
        self.i1, self.i2, self.v1, self.v2 = i1, i2, v1, v2
        self.dc, self.dv, self.area_cell, self.area_tri, self.kite = dc, dv, area_cell, area_tri, kite
        self.n_e, self.t_e, self.mid = n_e, t_e, mid
        self.n_cells, self.n_edges, self.n_vertices = V, E, nF
        self.area_edge = dc * dv / 2  # the rhombus

    @staticmethod
    def _trisk_weights(x, F, i1, i2, v1, v2, kite, area_cell, dc, dv):
        """W_ee' (Thuburn et al. 2009): around each cell i, with its edges e_1 … e_n counter-clockwise and v_k the
        vertex between e_k and e_k+1, the outward fluxes φ_k = n_{e_k,i} dv u give at e_k the perpendicular flux
        Σ_j (½ − Σ_{m=k}^{k+j−1} R_{i,v_m}) φ_{k+j}; the two cells of an edge add, scaled by 1/dc_e and turned into the
        direction t_e = k × n_e. Antisymmetric around every cell (Σ_v R_iv = 1), so dc dv W is skew."""
        V, E = len(x), len(i1)
        edge_of = {}
        for e, (p, q) in enumerate(zip(i1, i2)):
            edge_of[(p, q)] = e
            edge_of[(q, p)] = e
        face_of = {}
        for f, (p, q, r) in enumerate(F):
            for s_, t_ in ((p, q), (q, r), (r, p)):
                face_of[(s_, t_)] = f  # the face to the left of the directed edge s → t (counter-clockwise)
        kite_of = {}
        for f in range(len(F)):
            for k in range(3):
                kite_of[(F[f, k], f)] = kite[f, k]
        nbrs = [[] for _ in range(V)]
        for p, q in zip(i1, i2):
            nbrs[p].append(q)
            nbrs[q].append(p)
        rows, cols, vals = [], [], []
        for i in range(V):
            # neighbours counter-clockwise around i (seen from outside)
            xi = x[i]
            ref = x[nbrs[i][0]] - xi
            ref -= ref.dot(xi) * xi
            ref /= np.linalg.norm(ref)
            oth = np.cross(xi, ref)
            ang = [np.arctan2((x[j] - xi).dot(oth), (x[j] - xi).dot(ref)) for j in nbrs[i]]
            ring = [nbrs[i][k] for k in np.argsort(ang)]
            n = len(ring)
            es = [edge_of[(i, j)] for j in ring]
            sgn = [1.0 if i1[e] == i else -1.0 for e in es]  # n_{e,i}: outward of i
            # vertex between e_k (to ring[k]) and e_k+1 (to ring[k+1]): the face left of i → ring[k] … i.e. (i, k, k+1)
            R = [kite_of[(i, face_of[(i, ring[k])])] / area_cell[i] for k in range(n)]
            for k in range(n):
                e = es[k]
                # t_e = k × n_e; the perpendicular flux at e_k from cell i, in the direction k × (outward normal of i)
                # = counter-clockwise around i, is −Σ…; turned into t_e: × n_{e,i}
                acc = 0.0
                for j in range(1, n):
                    acc += R[(k + j - 1) % n]
                    ep = es[(k + j) % n]
                    w = (0.5 - acc) * sgn[(k + j) % n] * dv[ep] / dc[e] * sgn[k]
                    rows.append(e)
                    cols.append(ep)
                    vals.append(w)
        Wm = sp.csr_matrix((vals, (rows, cols)), shape=(E, E))
        Wm.sum_duplicates()
        return Wm
