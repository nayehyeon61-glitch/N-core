"""Exterior calculus on the simplicial sphere (DEC / lowest-order FEEC, Whitney forms).

Fields are 0-forms: values at the vertices, shape ``[..., V]``. All operators come from two
bilinear structures plus the Hodge star, which separates what is *topological* from what is
*metric*:

* ``jacobian(a, b) = ⋆(da ∧ db)``  — the wedge product of exact 1-forms. It needs no metric at all
  (only the orientation), which is why the Galerkin (P1) form below is exactly Arakawa's
  energy- and enstrophy-conserving Jacobian (Jespersen 1974): with ``t(φ,a,b) = ∫ φ da∧db``,
  Stokes' theorem on the closed surface gives ``t(φ,a,b) = t(a,b,φ)`` and antisymmetry in ``(a,b)``,
  hence ``Σ_i a_i M_i J_i = Σ_i b_i M_i J_i = 0``.
* ``div_flux(a, b) = ⋆d(a ⋆db) = ∇·(a∇b)`` — needs the Hodge star ``⋆₁``, i.e. the Riemannian metric.
  On each triangle ``⋆₁`` is the cotangent stiffness ``S_ab = ∫ ∇φ_a·∇φ_b``, built from the Regge
  edge lengths only. ``laplacian = div_flux(1, ·)`` is the Laplace–Beltrami operator.

Weak (Galerkin) forms are used throughout: ``(M Lf)_i = ∫ φ_i Δf = -∫ ∇φ_i·∇f`` — the
integration-by-parts identity of Evans §2.2/§6.1, here exact on the piecewise-linear space.
``M`` is the lumped mass (barycentric dual area, the discrete ``⋆₀``).

The elliptic problem ``Δψ = ζ`` (Evans §6.2, Lax–Milgram on H¹ with zero mean / Fredholm
alternative: solvable iff ``∫ζ = 0``) is solved by a precomputed pseudo-inverse on the
mean-zero subspace.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import nn

from ncore.manifold.mesh import SphereMesh


class ManifoldOperators(nn.Module):
    """Differentiable operators on a :class:`SphereMesh`. Buffers follow ``.to(device)``."""

    def __init__(self, mesh: SphereMesh, dtype: torch.dtype = torch.float32, poisson: bool = True,
                 dense: bool | None = None):
        """``dense``: keep the assembled V×V stiffness (``K_dense``, dense λ_max). None = only up to 12,000 vertices
        (level 5); finer meshes (level 6: 40,962) are sparse only, with ``poisson=False`` (design.md §37)."""
        super().__init__()
        self.mesh = mesh
        f = mesh.faces
        cot = mesh.cot
        # per-face stiffness S_ab (the Hodge star ⋆₁ restricted to a triangle)
        S = np.zeros((len(f), 3, 3))
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            S[:, a, b] = S[:, b, a] = -0.5 * cot[:, c]
        S[:, range(3), range(3)] = -S.sum(axis=2)
        V = mesh.n_vertices
        dense = V <= 12000 if dense is None else bool(dense)
        if not dense and poisson:
            raise ValueError("the dense Poisson inverse needs dense=True")
        if dense:
            K = np.zeros((V, V))
            np.add.at(K, (f[:, :, None].repeat(3, 2), f[:, None, :].repeat(3, 1)), S)
        else:
            import scipy.sparse as sp

            K = sp.csr_matrix((S.ravel(), (f[:, :, None].repeat(3, 2).ravel(), f[:, None, :].repeat(3, 1).ravel())),
                              shape=(V, V))
        self.register_buffer("faces", torch.as_tensor(f, dtype=torch.long), persistent=False)
        self.register_buffer("S", torch.as_tensor(S, dtype=dtype), persistent=False)
        self.register_buffer("area", torch.as_tensor(mesh.area, dtype=dtype), persistent=False)
        self.register_buffer("mass", torch.as_tensor(mesh.mass, dtype=dtype), persistent=False)
        self.register_buffer("grad_basis", torch.as_tensor(mesh.grad_basis, dtype=dtype), persistent=False)
        n = np.cross(mesh.xyz[f[:, 1]] - mesh.xyz[f[:, 0]], mesh.xyz[f[:, 2]] - mesh.xyz[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        self.register_buffer("normal", torch.as_tensor(n, dtype=dtype), persistent=False)
        if dense:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ks = torch.as_tensor(K).to_sparse_csr()
            self.register_buffer("K_dense", torch.as_tensor(K, dtype=dtype), persistent=False)
        else:
            Kc = K.tocsr()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ks = torch.sparse_csr_tensor(torch.as_tensor(Kc.indptr, dtype=torch.long), torch.as_tensor(Kc.indices, dtype=torch.long),
                                             torch.as_tensor(Kc.data), size=(V, V))
            self.K_dense = None
        self._K_sparse = ks.to(dtype)
        # the same stiffness as the coboundary chain dᵀ ⋆₁ d on the unique edges (i < j, weight w_ij = −K_ij):
        # (Kx)_i = Σ_j w_ij (x_i − x_j) annihilates constants exactly in floating point (d·1 = 0) and its global
        # sum cancels edge by edge, so ∫Δx dA = 0 to the round-off of the differences, not of the field itself
        if dense:
            iu, ju = np.nonzero(np.triu(K, 1))
            wu = -K[iu, ju]
        else:
            import scipy.sparse as sp

            Ku = sp.triu(K, 1).tocoo()
            keep = Ku.data != 0
            iu, ju, wu = Ku.row[keep], Ku.col[keep], -Ku.data[keep]
            order = np.lexsort((ju, iu))
            iu, ju, wu = iu[order], ju[order], wu[order]
        self.register_buffer("edge_i", torch.as_tensor(iu, dtype=torch.long), persistent=False)
        self.register_buffer("edge_j", torch.as_tensor(ju, dtype=torch.long), persistent=False)
        self.register_buffer("edge_w", torch.as_tensor(wu, dtype=dtype), persistent=False)
        # True: K and the per-face S act on differences (exact on constants); False: the assembled matrices of v1–v4
        # (kept as default so that trained hybrids reproduce; RiemannianGCM(structure_preserving=True) switches it on)
        self.coboundary_form = False
        east, north = mesh.tangent_frames()
        self.register_buffer("east", torch.as_tensor(east, dtype=dtype), persistent=False)
        self.register_buffer("north", torch.as_tensor(north, dtype=dtype), persistent=False)
        self.register_buffer("unit_xyz", torch.as_tensor(mesh.xyz / mesh.radius, dtype=dtype), persistent=False)
        # largest eigenvalue of -Δ (for stable time steps and hyperdiffusion scaling)
        Mi = 1 / np.sqrt(mesh.mass)
        if dense:
            self.lambda_max = float(np.linalg.eigvalsh(Mi[:, None] * K * Mi[None, :])[-1])
        else:
            import scipy.sparse as sp
            import scipy.sparse.linalg as spl

            self.lambda_max = float(spl.eigsh(sp.diags(Mi) @ K @ sp.diags(Mi), k=1, which="LA")[0][0])
        if poisson:
            # Δψ = ζ  ⇔  Kψ = −Mζ, on the mean-zero subspace: pinv via a rank-one shift of the null space
            one = np.ones((V, 1))
            Kinv = np.linalg.inv(K + one @ one.T / V) - one @ one.T / V
            P = -Kinv @ np.diag(mesh.mass)
            # project input to zero mean (Fredholm compatibility) and output to zero mean
            w = mesh.mass / mesh.mass.sum()
            Pi = np.eye(V) - one @ w[None, :]
            P = Pi @ P @ Pi
            self.register_buffer("poisson_T", torch.as_tensor(P.T, dtype=dtype), persistent=False)

    # ----------------------------------------------------------------- helpers
    # Internally fields are laid out vertex-first ``[V, N]`` so that gathers/scatters over faces are
    # row index_select / index_add (much faster than gathers on the last axis).
    @staticmethod
    def _vf(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(-1, x.shape[-1]).T

    @staticmethod
    def _back(y: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        return y.T.reshape(shape)

    def _corners(self, xv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """[V, N] → three [F, N] tensors: the field at local vertex 0, 1, 2 of each face."""
        g = xv.index_select(0, self.faces.reshape(-1)).view(-1, 3, xv.shape[-1])
        return g[:, 0], g[:, 1], g[:, 2]

    def _to_vertices(self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
        """Per-(face, local vertex) contributions [F, N]×3 → Σ into vertices / M, [V, N]."""
        per = torch.stack([c0, c1, c2], 1).reshape(-1, c0.shape[-1])
        out = per.new_zeros(self.mass.shape[0], c0.shape[-1])
        out.index_add_(0, self.faces.reshape(-1), per)
        return out / self.mass[:, None]

    def _face_to_vertices(self, w: torch.Tensor) -> torch.Tensor:
        """A per-face integral [F, N] shared equally by the three vertices, / M."""
        w3 = w / 3
        return self._to_vertices(w3, w3, w3)

    def _S_apply(self, b0, b1, b2):
        """Per-face S b in coboundary form: (Sb)_a = Σ_{c≠a} S_ac (b_c − b_a), since the rows of S sum to zero.
        Exactly zero for a constant b in floating point (the assembled form leaked S's float32 row-sum error times
        the field's offset, e.g. ln pₛ ≈ 11.5 or Φ ≈ 1e5 m²/s², into the global means; design.md §20.3)."""
        S = self.S
        if not self.coboundary_form:
            return (
                S[:, 0, 0, None] * b0 + S[:, 0, 1, None] * b1 + S[:, 0, 2, None] * b2,
                S[:, 1, 0, None] * b0 + S[:, 1, 1, None] * b1 + S[:, 1, 2, None] * b2,
                S[:, 2, 0, None] * b0 + S[:, 2, 1, None] * b1 + S[:, 2, 2, None] * b2,
            )
        d10, d20, d21 = b1 - b0, b2 - b0, b2 - b1
        return (
            S[:, 0, 1, None] * d10 + S[:, 0, 2, None] * d20,
            -S[:, 1, 0, None] * d10 + S[:, 1, 2, None] * d21,
            -S[:, 2, 0, None] * d20 - S[:, 2, 1, None] * d21,
        )

    @staticmethod
    def _wedge(a0, a1, a2, b0, b1, b2):
        """∫_T da∧db = ½[(a1−a0)(b2−b0) − (a2−a0)(b1−b0)] on an outward-oriented face."""
        return 0.5 * ((a1 - a0) * (b2 - b0) - (a2 - a0) * (b1 - b0))

    def integrate(self, x: torch.Tensor) -> torch.Tensor:
        """∫ x dA (lumped quadrature)."""
        return (x * self.mass).sum(-1)

    def mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.integrate(x) / self.mass.sum()

    # ----------------------------------------------------------------- scalar calculus
    def stiffness(self, x: torch.Tensor) -> torch.Tensor:
        """K x, K_ij = ∫∇φ_i·∇φ_j (sparse cotangent matrix)."""
        shp = x.shape
        flat = x.reshape(-1, shp[-1])
        if self.coboundary_form:
            xv = flat.T  # [V, N]
            d = (xv.index_select(0, self.edge_i) - xv.index_select(0, self.edge_j)) * self.edge_w.to(x.dtype)[:, None]
            y = xv.new_zeros(xv.shape)
            y.index_add_(0, self.edge_i, d)
            y.index_add_(0, self.edge_j, -d)
            return y.T.reshape(shp)
        if self._K_sparse.device == x.device and self._K_sparse.dtype == x.dtype:
            y = torch.sparse.mm(self._K_sparse, flat.T).T
        else:
            y = flat @ self.K_dense
        return y.reshape(shp)

    def laplacian(self, x: torch.Tensor) -> torch.Tensor:
        """Laplace–Beltrami Δx (negative semi-definite)."""
        return -self.stiffness(x) / self.mass

    def inverse_laplacian(self, x: torch.Tensor) -> torch.Tensor:
        """ψ with Δψ = x − mean(x), mean(ψ) = 0."""
        return x @ self.poisson_T

    def div_flux(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """∇·(a∇b) in weak form: (M·)_i = −Σ_T ā_T Σ_c S^T_ic b_c."""
        a, b = torch.broadcast_tensors(a, b)
        shape = a.shape
        a0, a1, a2 = self._corners(self._vf(a))
        abar = -(a0 + a1 + a2) / 3
        s0, s1, s2 = self._S_apply(*self._corners(self._vf(b)))
        return self._back(self._to_vertices(abar * s0, abar * s1, abar * s2), shape)

    def jacobian(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """J(a,b) = k·(∇a × ∇b) = ⋆(da∧db), Galerkin/Arakawa form (metric-free numerator)."""
        a, b = torch.broadcast_tensors(a, b)
        shape = a.shape
        w = self._wedge(*self._corners(self._vf(a)), *self._corners(self._vf(b)))
        return self._back(self._face_to_vertices(w), shape)

    def grad_dot(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """∇a·∇b at vertices (area-weighted average of the per-face constant value)."""
        a, b = torch.broadcast_tensors(a, b)
        shape = a.shape
        a0, a1, a2 = self._corners(self._vf(a))
        s0, s1, s2 = self._S_apply(*self._corners(self._vf(b)))
        g = a0 * s0 + a1 * s1 + a2 * s2  # = |T| (∇a·∇b)_T
        return self._back(self._face_to_vertices(g), shape)

    def kinetic_energy(self, psi: torch.Tensor, chi: torch.Tensor) -> torch.Tensor:
        """½|u|² for u = k×∇ψ + ∇χ (Helmholtz–Hodge), averaged from faces to vertices."""
        shape = psi.shape
        p = self._corners(self._vf(psi))
        c = self._corners(self._vf(chi))
        sp, sc = self._S_apply(*p), self._S_apply(*c)
        gpp = p[0] * sp[0] + p[1] * sp[1] + p[2] * sp[2]
        gcc = c[0] * sc[0] + c[1] * sc[1] + c[2] * sc[2]
        e = 0.5 * (gpp + gcc) + self._wedge(*p, *c)  # = |T|·½|u_T|²
        return self._back(self._face_to_vertices(e), shape)

    # legacy helpers used by the vector interface
    def _gather(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.faces]  # [..., F, 3]

    def _scatter(self, per_face_vertex: torch.Tensor) -> torch.Tensor:
        """Σ over faces of per-(face, local vertex) values into vertices; [..., F, 3] → [..., V]."""
        shape = per_face_vertex.shape[:-2]
        flat = per_face_vertex.reshape(-1, per_face_vertex.shape[-2] * 3)
        out = flat.new_zeros(flat.shape[0], self.mass.shape[0])
        out.index_add_(1, self.faces.reshape(-1), flat)
        return out.reshape(*shape, -1)

    # ----------------------------------------------------------------- vector interface (embedding)
    def face_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """∇x on each face as an embedded vector, [..., F, 3]."""
        return torch.einsum("...fa,fai->...fi", self._gather(x), self.grad_basis)

    def velocity_xyz(self, psi: torch.Tensor, chi: torch.Tensor) -> torch.Tensor:
        """u = k×∇ψ + ∇χ at vertices as Cartesian vectors [..., V, 3] (area-weighted face average)."""
        gp, gc = self.face_gradient(psi), self.face_gradient(chi)
        u_face = torch.cross(self.normal.expand_as(gp), gp, dim=-1) + gc
        w = (self.area / 3)[:, None]
        per = (u_face * w).unsqueeze(-2).expand(*u_face.shape[:-1], 3, 3)  # [..., F, 3(local), 3(xyz)]
        per = per.movedim(-1, 0)  # [3, ..., F, 3]
        out = self._scatter(per) / self.mass  # [3, ..., V]
        return out.movedim(0, -1)

    def velocity_en(self, psi: torch.Tensor, chi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.velocity_xyz(psi, chi)
        return (u * self.east).sum(-1), (u * self.north).sum(-1)

    def en_to_xyz(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return u.unsqueeze(-1) * self.east + v.unsqueeze(-1) * self.north

    def casimir_dissipation(self, psi: torch.Tensor, q: torch.Tensor, tau: float,
                            k_max: float | None = None) -> torch.Tensor:
        """∇·(c u (u·∇q)) with u = k×∇ψ, built face by face (anticipated-vorticity / Casimir dissipation;
        Sadourny & Basdevant 1985, Gay-Balmaz & Holm 2013, design.md §15).

        c = τ / (1 + τ|u|²/K_max) on each face: APVM with time scale τ in weak flow, along-stream diffusion of q
        with diffusivity at most K_max in strong flow (keeps the explicit step stable in the jets).
        Exact discrete identities for any c ≥ 0 per face (weak divergence = −adjoint of the face gradient):
          Σ_i M_i ψ_i (·)_i = −Σ_T |T| c (u·∇q)(u·∇ψ) = 0         energy (Hamiltonian) is conserved,
          Σ_i M_i q_i (·)_i = −Σ_T |T| c (u·∇q)² ≤ 0              the Casimir ∫q² only decays,
        so the term carries enstrophy to its sink without touching energy: the 2-D dual cascade
        (Kraichnan–Batchelor; Frisch §9.7) in one bracket-compatible operator."""
        gp, gq = self.face_gradient(psi), self.face_gradient(q)
        u = torch.cross(self.normal.expand_as(gp), gp, dim=-1)  # k×∇ψ on each face
        c = tau if k_max is None else tau / (1 + tau * (u * u).sum(-1, keepdim=True) / k_max)
        flux = c * (u * gq).sum(-1, keepdim=True) * u  # [..., F, 3]
        per = -torch.einsum("fai,...fi->...fa", self.grad_basis, flux) * self.area[:, None]
        return self._scatter(per) / self.mass

    def vort_div(self, u_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(ζ, δ) of a vertex vector field [..., V, 3] in weak form:
        ∫φ_i δ = −∫∇φ_i·u,  ∫φ_i ζ = ∫∇φ_i·(k×u)."""
        uf = u_xyz[..., self.faces, :].mean(-2)  # [..., F, 3]
        kxu = torch.cross(self.normal.expand_as(uf), uf, dim=-1)
        div = -torch.einsum("fai,...fi->...fa", self.grad_basis, uf) * self.area[:, None]
        vor = torch.einsum("fai,...fi->...fa", self.grad_basis, kxu) * self.area[:, None]
        return self._scatter(vor) / self.mass, self._scatter(div) / self.mass
