"""A spectral cover of the two staggered manifolds (design.md §36).

The triangulation A and its dual B stay what they are: the place of the values (0-forms at A's vertices, 2-forms on
B's cells, 1-forms on the rhombi). Over them lies the smooth sphere with the spherical harmonics of degree n ≤ N: a
differentiable manifold on which the derivative is exact. The cover passes two things to the mesh, both on the edges
of B (one diagonal of every rhombus):

    the value of the transported field x and the differential dψ of the stream function along the edge.

The cell of B around the vertex i then does what it already does for the winds of the input (§33.7): it adds what
crosses its edges (Stokes),

    M_i J(ψ, x)_i = −∮_∂cell x dψ        (the flux of x carried by u = k×∇ψ, since u·n dl = −dψ on a counter-clockwise edge)

so every edge integral enters two cells with opposite signs and Σ_i M_i J_i = 0 exactly, whatever the cover hands over.
The accuracy is the cover's: for fields inside its span the transport has no dispersion error.

Two kinds of vertex values meet the cover:

* ``"cell"``  — a 2-form divided by the lumped mass, x_i = (1/M_i)∫_cell x dA (the core's ζ and δ: §33.7 builds them by
  Stokes and Gauss on these cells). Fitted with the cell integrals of the harmonics, B̃_ik = (1/M_i)∫_cell Y_k dA,
  themselves boundary integrals: ∫_cell Y dA = −∮ ∂_n Y dl / (n(n+1)).
* ``"point"`` — a 0-form, x_i = x(v_i) (T, q, pₛ, ψ). Fitted with the vertex values B_ik = Y_k(v_i). Its tendency comes
  off the cells as a cell value; ``to_point`` turns the part of it inside the span back into vertex values and removes
  the quadrature residue of that step from the mean, so the lumped integral stays exact.

What the cover does not see (the part of a mesh field outside the span of the n ≤ N harmonics) is left to the mesh's
own Jacobian by the caller (``SigmaCore._rot``): J = J_cover(ψ_c, x_c) + J_mesh(ψ, x_r) + J_mesh(ψ_r, x_c).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import sph_harm_y
from torch import nn

from ncore.manifold.mesh import SphereMesh


def real_harmonics(xyz: np.ndarray, n_max: int, grad: bool = False):
    """Real spherical harmonics n ≤ n_max at unit vectors ``xyz`` [P, 3]: values [P, K], K = (n_max + 1)², the degree of
    every column [K] and, with ``grad``, the two components of the tangent gradient [P, K] along the unit vectors
    e_θ (southward) and e_φ (eastward), which are returned too [P, 3] (points off the poles)."""
    theta = np.arccos(np.clip(xyz[:, 2], -1, 1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0]) % (2 * np.pi)
    r2 = np.sqrt(2.0)

    def real(c):  # complex [P, n+1] (m = 0…n) → real [P, 2n+1]: m = 0, then (√2 Re, √2 Im) for m = 1…n
        return np.concatenate([c[:, :1].real, np.stack([r2 * c[:, 1:].real, r2 * c[:, 1:].imag], -1).reshape(len(c), -1)], 1)

    vals, degs, gth, gph = [], [], [], []
    for n in range(n_max + 1):
        m = np.arange(0, n + 1)[None, :]
        degs += [n] * (2 * n + 1)
        if grad:
            y, g = sph_harm_y(n, m, theta[:, None], phi[:, None], diff_n=1)
            gth.append(real(g[..., 0]))
            gph.append(real(g[..., 1]))
        else:
            y = sph_harm_y(n, m, theta[:, None], phi[:, None])
        vals.append(real(y))
    Y = np.concatenate(vals, 1)
    deg = np.array(degs)
    if not grad:
        return Y, deg
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    e_th = np.stack([ct * cp, ct * sp, -st], 1)
    e_ph = np.stack([-sp, cp, np.zeros_like(sp)], 1)
    return Y, deg, np.concatenate(gth, 1), np.concatenate(gph, 1) / st[:, None], e_th, e_ph


def _triangle_area(a, b, c):
    """Signed area of the spherical triangles (a, b, c) on the unit sphere (van Oosterom & Strackee)."""
    num = np.einsum("ki,ki->k", a, np.cross(b, c))
    den = 1 + np.einsum("ki,ki->k", a, b) + np.einsum("ki,ki->k", b, c) + np.einsum("ki,ki->k", c, a)
    return 2 * np.arctan2(num, den)


class SpectralCover(nn.Module):
    """The harmonics n ≤ ``n_max`` over a :class:`SphereMesh` and the maps between them and the two manifolds.

    ``quad``: Gauss points on every edge of B (an even number keeps them off the edge's midpoint, where the default
    orientation puts the poles)."""

    def __init__(self, mesh: SphereMesh, n_max: int = 30, quad: int = 4, dtype: torch.dtype = torch.float32):
        super().__init__()
        if quad % 2:
            raise ValueError("quad must be even (the midpoint of a dual edge can be a pole)")
        self.n_max, self.quad = int(n_max), int(quad)
        R = float(mesh.radius)
        x = np.asarray(mesh.xyz, dtype=np.float64) / R
        F = np.asarray(mesh.faces)
        V = len(x)
        # B's vertices: the circumcentres of A's faces, on the sphere
        nrm = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        cB = nrm * np.sign(np.einsum("fi,fi->f", nrm, x[F[:, 0]]))[:, None]
        edges: dict[tuple[int, int], list[int]] = {}
        for f, (a, b, c) in enumerate(F):
            for i, j in ((a, b), (b, c), (c, a)):
                edges.setdefault((min(i, j), max(i, j)), []).append(f)
        ek = np.array(list(edges.keys()))
        fg = np.array(list(edges.values()))
        i, j, f, g = ek[:, 0], ek[:, 1], fg[:, 0], fg[:, 1]
        # the edge of B that crosses the A edge (i, j) runs f → g; s = +1 when that is counter-clockwise around i
        s = np.sign(np.einsum("ki,ki->k", np.cross(cB[f] - x[i], cB[g] - x[i]), x[i]))
        E = len(i)
        om = np.arccos(np.clip(np.einsum("ki,ki->k", cB[f], cB[g]), -1, 1))  # arc length of the B edge
        tq, wq = np.polynomial.legendre.leggauss(quad)
        tq, wq = 0.5 * (tq + 1), 0.5 * wq
        so = np.sin(om)[:, None, None]
        a_ = (om[:, None] * (1 - tq[None, :]))[:, :, None]
        b_ = (om[:, None] * tq[None, :])[:, :, None]
        r = (np.sin(a_) * cB[f][:, None, :] + np.sin(b_) * cB[g][:, None, :]) / so  # [E, q, 3] points of the arc
        t = (-np.cos(a_) * cB[f][:, None, :] + np.cos(b_) * cB[g][:, None, :]) / so  # unit tangent f → g
        nout = np.cross(t, r)  # outward normal of the cell the edge runs counter-clockwise around
        rq, tqv, nq = r.reshape(-1, 3), t.reshape(-1, 3), nout.reshape(-1, 3)
        Yq, deg, g_th, g_ph, e_th, e_ph = real_harmonics(rq, n_max, grad=True)
        dot = lambda u, v: np.einsum("qi,qi->q", u, v)[:, None]  # noqa: E731
        Tt = g_th * dot(e_th, tqv) + g_ph * dot(e_ph, tqv)  # dY along the edge
        Tn = g_th * dot(e_th, nq) + g_ph * dot(e_ph, nq)  # ∂_n Y across it
        del g_th, g_ph
        w_edge = (om[:, None] * wq[None, :])  # [E, q] ds weights
        # vertex values and cell integrals of the harmonics (unit sphere)
        Bv, _ = real_harmonics(x, n_max)
        K = Bv.shape[1]
        # the quadrature of dY along an edge is shifted by a constant so that ∫_f→g dY = Y(g) − Y(f) to round-off:
        # ∮_∂cell dψ = 0 exactly, a constant is not moved by any ψ
        Yb, _ = real_harmonics(cB, n_max)
        Tt = Tt.reshape(E, quad, K)
        Tt += ((Yb[g] - Yb[f] - (Tt * w_edge[:, :, None]).sum(1)) / om[:, None])[:, None, :]
        Tt = Tt.reshape(E * quad, K)
        flux_n = (Tn.reshape(E, quad, K) * w_edge[:, :, None]).sum(1) * s[:, None]  # ∮ ∂_n Y dl of cell i's share
        cell = np.zeros((V, K))
        np.add.at(cell, i, flux_n)
        np.add.at(cell, j, -flux_n)
        cell[:, 1:] *= -1.0 / (deg[1:] * (deg[1:] + 1.0))[None, :]
        tri = _triangle_area(x[i], cB[f], cB[g]) * s  # the rhombus halves tile the cells of B
        area = np.zeros(V)
        np.add.at(area, i, tri)
        np.add.at(area, j, _triangle_area(x[j], cB[g], cB[f]) * s)
        cell[:, 0] = area * Bv[0, 0]
        m_unit = np.asarray(mesh.mass, dtype=np.float64) / R ** 2
        Bc = cell / m_unit[:, None]
        self.cell_area_over_mass = (float((area / m_unit).min()), float((area / m_unit).max()))
        self.total_area = float(area.sum())
        self.cond = (float(np.linalg.cond(Bv)), float(np.linalg.cond(Bc)))
        reg = lambda name, v, dt=dtype: self.register_buffer(name, torch.as_tensor(v, dtype=dt), persistent=False)  # noqa: E731
        reg("B", Bv)
        reg("Bc", Bc)
        reg("P_pt", np.linalg.pinv(Bv))
        reg("P_cell", np.linalg.pinv(Bc))
        reg("Eq", Yq)
        reg("Tt", Tt)
        reg("Tn", Tn)  # ∂_n Y across B's edges (outward of the cell the edge runs counter-clockwise around)
        reg("w_edge", w_edge)
        reg("sign_over_mass_i", s / np.asarray(mesh.mass, dtype=np.float64)[i])
        reg("sign_over_mass_j", -s / np.asarray(mesh.mass, dtype=np.float64)[j])
        reg("mass", np.asarray(mesh.mass, dtype=np.float64))
        reg("inv_lap", np.concatenate([[0.0], -R ** 2 / (deg[1:] * (deg[1:] + 1.0))]))
        reg("edge_i", i, torch.long)
        reg("edge_j", j, torch.long)
        self.degree = deg
        self.radius = R
        self.n_edges, self.n_vertices, self.n_coeff = E, V, K

    # ------------------------------------------------------------------ mesh ↔ cover
    def hat(self, x: torch.Tensor, kind: str = "point") -> torch.Tensor:
        """Coefficients [..., K] of the cover function whose vertex values (``"point"``) or cell values (``"cell"``) fit x."""
        return x @ (self.P_cell if kind == "cell" else self.P_pt).T

    def reconstruct(self, x_hat: torch.Tensor, kind: str = "point") -> torch.Tensor:
        return x_hat @ (self.Bc if kind == "cell" else self.B).T

    def inverse_laplacian_hat(self, zeta_hat: torch.Tensor) -> torch.Tensor:
        """Coefficients of ψ with Δψ = ζ on the cover (exact: −a²/(n(n+1)); the mean is dropped)."""
        return zeta_hat * self.inv_lap

    def edge_differential(self, psi_hat: torch.Tensor) -> torch.Tensor:
        """dψ/ds at the quadrature points of B's edges [..., E·q]."""
        return psi_hat @ self.Tt.T

    # ------------------------------------------------------------------ the transport
    def cells(self, edge_integral: torch.Tensor) -> torch.Tensor:
        """Edge integrals [..., E] (along f → g, normal outward of the cell the edge runs counter-clockwise around) →
        cell values (1/M_i)∮_∂cell: every edge enters its two cells with opposite signs, so Σ_i M_i (…)_i = 0 exactly."""
        shp = edge_integral.shape[:-1]
        fl = edge_integral.reshape(-1, self.n_edges)
        out = fl.new_zeros(fl.shape[0], self.n_vertices)
        out.index_add_(1, self.edge_i, fl * self.sign_over_mass_i)
        out.index_add_(1, self.edge_j, fl * self.sign_over_mass_j)
        return out.reshape(*shp, self.n_vertices)

    def edge_integral(self, a_q: torch.Tensor, b_q: torch.Tensor) -> torch.Tensor:
        """∫ a b ds over every edge of B from values at its quadrature points [..., E·q]."""
        return ((a_q * b_q).unflatten(-1, (self.n_edges, self.quad)) * self.w_edge).sum(-1)

    def eta_terms(self, eta_hat: torch.Tensor, psi_hat: torch.Tensor, chi_hat: torch.Tensor):
        """The four terms of η k×u (u = k×∇ψ + ∇χ) on the same edges of B, as cell values:

            ζ: −∇·(η u)        M_i (…)_i = ∮ η dψ − ∮ η ∂_nχ dl       (= −J(ψ, η) − D(η, χ))
            δ: k·∇×(η u)       M_i (…)_i = ∮ η ∂_nψ dl + ∮ η dχ       (= D(η, ψ) + J(η, χ))

        since u·n dl = −dψ + ∂_nχ dl and u·t dl = ∂_nψ dl + dχ on a counter-clockwise edge. One value of η, one u on
        every quadrature point: the flux and the circulation of the same vector η u."""
        eq = eta_hat @ self.Eq.T
        ps, pn = psi_hat @ self.Tt.T, psi_hat @ self.Tn.T
        cs, cn = chi_hat @ self.Tt.T, chi_hat @ self.Tn.T
        dz = self.cells(self.edge_integral(eq, ps - cn))
        dd = self.cells(self.edge_integral(eq, pn + cs))
        return dz, dd

    def jacobian_hat(self, dpsi: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """J(ψ, x) as cell values [..., V] from ``dpsi = edge_differential(ψ̂)`` and the coefficients of x:
        M_i J_i = −∮_∂cell x dψ. Σ_i M_i J_i = 0 to round-off for any input."""
        xq = x_hat @ self.Eq.T
        flux = ((xq * dpsi).unflatten(-1, (self.n_edges, self.quad)) * self.w_edge).sum(-1)  # ∫_f→g x dψ per edge
        shp = flux.shape[:-1]
        fl = flux.reshape(-1, self.n_edges)
        out = fl.new_zeros(fl.shape[0], self.n_vertices)
        out.index_add_(1, self.edge_i, -fl * self.sign_over_mass_i)
        out.index_add_(1, self.edge_j, -fl * self.sign_over_mass_j)
        return out.reshape(*shp, self.n_vertices)

    def to_point(self, j_cell: torch.Tensor) -> torch.Tensor:
        """Cell values of a tendency → vertex values: the part inside the span is re-read at the vertices, the rest is
        kept; the lumped mean of the change (zero on the cover, a quadrature residue here) is removed."""
        d = (j_cell @ self.P_cell.T) @ (self.B - self.Bc).T
        d = d - (d * self.mass).sum(-1, keepdim=True) / self.mass.sum()
        return j_cell + d

    def stream(self, psi: torch.Tensor, zeta: torch.Tensor | None = None):
        """(ψ, dψ on B's edges, ψ's part outside the cover) for ``jacobian``; kept for the last ψ it was given.

        ``zeta``: the vorticity ψ was inverted from (cell values). With it the cover inverts the Laplacian itself,
        ψ̂ = −a² ζ̂ / (n(n+1)), and only the part of the mesh's ψ outside the cover comes from the mesh's inversion."""
        c = getattr(self, "_stream", None)
        if zeta is None and c is not None and c[0] is psi:
            return c
        psi_hat = self.hat(psi, "point")
        psi_r = psi - self.reconstruct(psi_hat, "point")
        if zeta is not None:
            psi_hat = self.inverse_laplacian_hat(self.hat(zeta, "cell"))
        self._stream = (psi, self.edge_differential(psi_hat), psi_r)
        return self._stream

    def jacobian(self, psi: torch.Tensor, x: torch.Tensor, kind: str, mesh_jacobian, plus=None) -> torch.Tensor:
        """J(ψ, x) at the vertices: the cover carries what it sees of both fields, the mesh's own Jacobian the rest,

            J = J_cover(ψ_c, x_c) + J_mesh(ψ, x_r) + J_mesh(ψ_r, x_c).

        ``plus``: coefficients of a field known on the cover that is added to x (the planetary vorticity f)."""
        psi, dpsi, psi_r = self.stream(psi)
        x_hat = self.hat(x, kind)
        x_r = x - self.reconstruct(x_hat, kind)
        if plus is not None:
            x_hat = x_hat + plus
        j = self.jacobian_hat(dpsi, x_hat)
        if kind == "point":
            j = self.to_point(j)
        # the mesh's Jacobian works on vertex values: it gets the cover function read at the vertices (for a "cell"
        # field these are not its cell values: a constant stays a constant and is not moved)
        return j + mesh_jacobian(psi, x_r) + mesh_jacobian(psi_r, self.reconstruct(x_hat, "point"))
