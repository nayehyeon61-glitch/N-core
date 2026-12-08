"""The discrete de Rham complex of the simplicial sphere, with its Hodge stars and curvature.

    Ω⁰ --d₀--> Ω¹ --d₁--> Ω²          (cochains on vertices, oriented edges, oriented faces)
     ⋆₀ ↕        ⋆₁ ↕       ⋆₂ ↕
    Ω̃² <-d̃₁-- Ω̃¹ <-d̃₀-- Ω̃⁰          (the circumcentric dual complex)

* ``d₀`` and ``d₁`` are signed incidence matrices: pure topology, ``d₁ d₀ = 0`` exactly
  (the discrete d∘d = 0, Lee *Smooth Manifolds* Ch. 12/16).
* the Hodge stars carry the whole Riemannian metric (Regge edge lengths):
  ``⋆₀ = M`` (dual cell area), ``⋆₁ = ½(cot α + cot β)`` (dual/primal length), ``⋆₂ = 1/|T|``.
* Hodge Laplacians Δ_k = d⋆⁻¹dᵀ⋆ + ⋆⁻¹dᵀ⋆d on k-forms. Their kernels are the harmonic forms; by
  Hodge–de Rham their dimensions are the Betti numbers of S²: (b₀, b₁, b₂) = (1, 0, 1). b₁ = 0 is why the
  wind has no harmonic part in u♭ = ⋆dψ + dχ.
* Gaussian curvature by angle defect: K_i = (2π − Σ_T θ_i^T) / M_i. Discrete Gauss–Bonnet
  Σ_i K_i M_i = 2π χ(S²) = 4π holds exactly for any closed triangulated surface (Lee *Riemannian
  Manifolds* Ch. 9). On the round sphere K ≈ 1/a².

The vertex operators in :mod:`ncore.manifold.operators` are compositions of these: the cotangent stiffness
is ``K = d₀ᵀ ⋆₁ d₀``, Δ = −⋆₀⁻¹ d₀ᵀ ⋆₁ d₀, and ⋆(da ∧ db) is the cup product of the two 1-cochains d₀a, d₀b.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ncore.manifold.mesh import SphereMesh


class DeRhamComplex:
    def __init__(self, mesh: SphereMesh):
        f = mesh.faces
        V, F = mesh.n_vertices, len(f)
        edges = mesh.edges  # [E, 2], oriented low → high
        E = len(edges)
        eid = {(int(a), int(b)): k for k, (a, b) in enumerate(edges)}
        self.edges = edges
        # d0: E×V
        r = np.repeat(np.arange(E), 2)
        c = edges.ravel()
        v = np.tile([-1.0, 1.0], E)
        self.d0 = sp.csr_matrix((v, (r, c)), shape=(E, V))
        # d1: F×E (boundary of an outward face, counter-clockwise)
        rows, cols, vals = [], [], []
        for t, (a, b, cc) in enumerate(f):
            for i, j in ((a, b), (b, cc), (cc, a)):
                k = eid[(min(i, j), max(i, j))]
                rows.append(t), cols.append(k), vals.append(1.0 if i < j else -1.0)
        self.d1 = sp.csr_matrix((vals, (rows, cols)), shape=(F, E))
        # Hodge stars from the Regge metric
        star1 = np.zeros(E)
        for a in range(3):
            i, j = f[:, (a + 1) % 3], f[:, (a + 2) % 3]  # edge opposite local vertex a
            k = np.array([eid[(min(x, y), max(x, y))] for x, y in zip(i, j)])
            np.add.at(star1, k, 0.5 * mesh.cot[:, a])
        self.star0 = mesh.mass.copy()
        self.star1 = star1
        self.star2 = 1.0 / mesh.area
        # interior angles and angle-defect curvature
        theta = np.arctan2(1.0, mesh.cot)  # cot θ → θ ∈ (0, π)
        angle_sum = np.zeros(V)
        np.add.at(angle_sum, f.ravel(), theta.ravel())
        self.angle_defect = 2 * np.pi - angle_sum
        self.gauss_curvature = self.angle_defect / mesh.mass
        self.V, self.E, self.F = V, E, F

    @property
    def euler_characteristic(self) -> int:
        return self.V - self.E + self.F

    def stiffness(self) -> sp.csr_matrix:
        """d₀ᵀ ⋆₁ d₀: equals the cotangent stiffness K of the vertex operators."""
        return (self.d0.T @ sp.diags(self.star1) @ self.d0).tocsr()

    def hodge_laplacians(self) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """Δ₀, Δ₁, Δ₂ (positive semi-definite, each self-adjoint in its ⋆-inner product)."""
        s0, s1, s2 = (sp.diags(x) for x in (self.star0, self.star1, self.star2))
        s0i, s1i, s2i = (sp.diags(1 / x) for x in (self.star0, self.star1, self.star2))
        d0, d1 = self.d0, self.d1
        L0 = s0i @ d0.T @ s1 @ d0
        L1 = d0 @ s0i @ d0.T @ s1 + s1i @ d1.T @ s2 @ d1
        L2 = d1 @ s1i @ d1.T @ s2
        return L0.tocsr(), L1.tocsr(), L2.tocsr()

    def betti_numbers(self, tol: float = 1e-8) -> tuple[int, int, int]:
        """Dimensions of the harmonic spaces ker Δ_k (dense eigen-solve: use on small meshes)."""
        out = []
        for L, star in zip(self.hodge_laplacians(), (self.star0, self.star1, self.star2)):
            s = np.sqrt(star)
            sym = (sp.diags(s) @ L @ sp.diags(1 / s)).toarray()  # similar to a symmetric matrix
            sym = 0.5 * (sym + sym.T)
            ev = np.linalg.eigvalsh(sym)
            out.append(int((np.abs(ev) < tol * max(1.0, np.abs(ev).max())).sum()))
        return tuple(out)
