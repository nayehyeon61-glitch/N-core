"""Grid ↔ mesh maps of higher order (design.md §32): a spectral representation inside every flat face of the
icosahedral mesh and the grid's own spherical-harmonic representation, with the winds carried as the 2-forms ζ, δ.

* mesh → grid (``scalar_to_grid``): inside every face, in the coordinates of the face's own plane (central
  projection, the face's tangent space), the field is the P1 interpolant of its three vertices plus seven
  "bubble" polynomials that vanish at the vertices (λᵢλⱼ and the cubic ones), fitted by weighted least squares to
  the vertices around the face. The vertex values are kept exactly, the face holds a cubic.
* grid → mesh (``scalar_to_mesh``): the grid field is fitted by real spherical harmonics up to degree ``nmax``
  (weighted least squares, area weights) and the series is evaluated at the mesh vertices.
* winds: ``winds_to_mesh`` fits ψ, χ to (u, v) on the grid and gives ζ = ∇²ψ, δ = ∇²χ at the vertices (no vertex
  vectors, no mesh curl of an interpolated wind); ``vortdiv_to_grid`` takes ζ, δ of the mesh to the grid with the
  face polynomials, fits harmonics there and gives (u, v) from ψ, χ.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import sph_harm_y
from torch import nn

from ncore.manifold.mesh import SphereMesh


def real_sh(nmax: int, colat: np.ndarray, lon: np.ndarray):
    """Orthonormal real spherical harmonics Y [P, K] (K = (nmax+1)², order (n, m) with m = −n…n), their degrees,
    orders, and ∂/∂λ, ∂/∂φ (φ = latitude)."""
    cols, dlam, dphi, deg, ordr = [], [], [], [], []
    h = 1e-6
    for n in range(nmax + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            def y(th, ph):
                c = sph_harm_y(n, am, th, ph)
                if m > 0:
                    return np.sqrt(2) * (-1) ** am * c.real
                if m < 0:
                    return np.sqrt(2) * (-1) ** am * c.imag
                return c.real
            def ylam(th, ph):  # ∂/∂λ of the cos/sin pair
                c = sph_harm_y(n, am, th, ph)
                if m > 0:
                    return -np.sqrt(2) * (-1) ** am * am * c.imag
                if m < 0:
                    return np.sqrt(2) * (-1) ** am * am * c.real
                return np.zeros_like(th)
            cols.append(y(colat, lon))
            dlam.append(ylam(colat, lon))
            dphi.append(-(y(colat + h, lon) - y(colat - h, lon)) / (2 * h))  # φ = π/2 − colat
            deg.append(n), ordr.append(m)
    return (np.stack(cols, -1), np.stack(dlam, -1), np.stack(dphi, -1), np.array(deg), np.array(ordr))


def _rings(faces: np.ndarray, n_vertices: int, k: int):
    """Vertex neighbourhoods: the k-ring of every vertex (sets)."""
    nb = [set() for _ in range(n_vertices)]
    for f in faces:
        for a in f:
            nb[a].update(int(b) for b in f)
    ring = [set(s) for s in nb]
    for _ in range(k - 1):
        ring = [set().union(*(nb[b] for b in r)) for r in ring]
    return ring


def face_cubic_weights(mesh: SphereMesh, points: np.ndarray, rings: int = 2, ridge: float = 1e-6,
                       sparse: bool = False):
    """Rows: unit points [P, 3]; columns: mesh vertices. Each point is evaluated in the face its ray crosses, with
    the face's P1 interpolant plus seven bubbles fitted to the vertices around the face (in the face plane)."""
    xyz = mesh.xyz / mesh.radius
    F = mesh.faces
    ring = _rings(F, mesh.n_vertices, rings)
    p0, p1, p2 = xyz[F[:, 0]], xyz[F[:, 1]], xyz[F[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm *= np.sign(np.einsum("fi,fi->f", nrm, p0))[:, None]
    off = np.einsum("fi,fi->f", nrm, p0)                     # plane x·n = off

    def bary(f, q):  # barycentric coordinates (affine, valid outside the triangle) of plane points q [S, 3]
        a, b, c = p0[f], p1[f], p2[f]
        T = np.stack([b - a, c - a], 0)                       # [2, 3]
        G = T @ T.T
        st = np.linalg.solve(G, T @ (q - a).T).T              # [S, 2]
        return np.stack([1 - st[:, 0] - st[:, 1], st[:, 0], st[:, 1]], 1)

    def bubbles(L):  # [S, 3] → [S, 7]
        l0, l1, l2 = L[:, 0], L[:, 1], L[:, 2]
        return np.stack([l0 * l1, l1 * l2, l2 * l0, l0 * l1 * l2,
                         l0 * l1 * (l0 - l1), l1 * l2 * (l1 - l2), l2 * l0 * (l2 - l0)], 1)

    def project(f, q):  # central projection of unit vectors onto the face plane
        return q * (off[f] / (q @ nrm[f]))[:, None]

    # which face does each point's ray cross (largest q·n among faces whose barycentrics are all ≥ 0)
    rows, cols, vals = [], [], []
    cache = {}
    h = np.linalg.norm(p1 - p0, axis=1).mean()
    centroid = xyz[F].mean(1)
    for k, q in enumerate(points):
        cand = np.argsort(-(centroid @ q))[:8]
        fsel = None
        for f in cand:
            L = bary(f, project(f, q[None]))[0]
            if (L >= -1e-10).all():
                fsel = f
                break
        if fsel is None:
            raise RuntimeError(f"no face found for point {k}")
        if fsel not in cache:
            fv = F[fsel]
            st = np.array(sorted(set().union(*(ring[v] for v in fv)) - set(int(v) for v in fv)))
            qs = project(fsel, xyz[st])
            Ls = bary(fsel, qs)
            A = bubbles(Ls)                                   # [S, 7]
            d = np.linalg.norm(qs - p0[fsel] * 0 - xyz[fv].mean(0), axis=1)
            w = np.exp(-(d / (1.5 * h)) ** 2)
            AtW = A.T * w
            C = np.linalg.solve(AtW @ A + ridge * np.eye(7), AtW)   # [7, S]: coefficients from residuals
            cache[fsel] = (fv, st, Ls, C)
        fv, st, Ls, C = cache[fsel]
        L = bary(fsel, project(fsel, q[None]))[0]
        b = bubbles(L[None])[0] @ C                            # weights on the residuals at the stencil
        # residual r_s = f_s − Ls f_F  →  value = L·f_F + b·(f_S − Ls f_F)
        wF = L - b @ Ls
        rows += [k] * (3 + len(st))
        cols += list(fv) + list(st)
        vals += list(wF) + list(b)
    if sparse:  # a row holds the face's three vertices and its rings: tens of entries (large grids, design.md §63)
        import scipy.sparse as sp

        return sp.coo_matrix((np.array(vals), (np.array(rows), np.array(cols))),
                             shape=(len(points), mesh.n_vertices)).tocsr()
    W = np.zeros((len(points), mesh.n_vertices))
    np.add.at(W, (np.array(rows), np.array(cols)), np.array(vals))
    return W


def dual_rhombi(mesh: SphereMesh):
    """The rhombi of the triangulation A and its dual B (design.md §33): every A edge (i, j) crosses the B edge that
    joins the circumcentres of its two faces (f, g). Returns i, j, f, g [E], the unit crossing point m [E, 3] (the
    midpoint of the A edge), the B chord tB [E, 3] (c_f → c_g, metres), the unit tangent nu [E, 3] from i to j at m,
    and s [E] = +1 when f → g runs counter-clockwise around i (seen from outside)."""
    x = mesh.xyz / mesh.radius
    F = mesh.faces
    n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.sign((n * x[F[:, 0]]).sum(1))[:, None]  # B's vertices on the unit sphere = the outward face normals
    table: dict[tuple[int, int], list[int]] = {}
    for f, (a, b, c) in enumerate(F):
        for i, j in ((a, b), (b, c), (c, a)):
            table.setdefault((min(int(i), int(j)), max(int(i), int(j))), []).append(f)
    ek = np.array(list(table.keys()))
    fg = np.array(list(table.values()))
    i, j, f, g = ek[:, 0], ek[:, 1], fg[:, 0], fg[:, 1]
    m = x[i] + x[j]
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    tB = (n[g] - n[f]) * mesh.radius
    nu = x[j] - x[i]
    nu /= np.linalg.norm(nu, axis=1, keepdims=True)
    s = np.sign(np.einsum("ki,ki->k", np.cross(n[f] - x[i], n[g] - x[i]), x[i]))
    return i, j, f, g, m, tB, nu, s


class FaceSpectralRemap(nn.Module):
    """Higher-order grid ↔ mesh maps (design.md §32). Same scalar interface as ``LatLonRemap`` plus the
    vorticity–divergence path of the winds."""

    def __init__(self, mesh: SphereMesh, lat_deg: np.ndarray, lon_deg: np.ndarray, nmax: int = 30, rings: int = 2,
                 ridge_sh: float = 1e-8, dtype=torch.float32, stokes: bool = False, lean_above: int = 2**26):
        super().__init__()
        lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
        H, W = len(lat), len(lon)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        la, lo = la.ravel(), lo.ravel()
        a = float(mesh.radius)
        Yg, Yl, Yp, deg, _ = real_sh(nmax, np.pi / 2 - la, lo)
        Ym, _, _, _, _ = real_sh(nmax, np.pi / 2 - mesh.lat, mesh.lon)
        wts = np.cos(la)
        # Up to the sizes the core has run with, the maps are dense [V, HW] matrices and their numbers stay bit for
        # bit. Above that (the 1.5° grid on a finer mesh, design.md §63) the same maps in factors: grid → harmonic
        # coefficients [K, HW] and coefficients → mesh [V, K] applied one after the other, the cubic mesh → grid
        # weights sparse, and the wind fit solved from its normal equations block by block instead of through the
        # [2HW, 2K'] design matrix (which alone is 3.7 GB at degree 63)
        self.lean = H * W * mesh.n_vertices > lean_above
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype)  # noqa: E731
        if not self.lean:
            Gs = (Yg.T * wts) @ Yg
            Ps = np.linalg.solve(Gs + ridge_sh * np.eye(len(deg)), Yg.T * wts)            # [K, HW]
            lam = deg * (deg + 1) / a**2
            cosl = np.cos(la)[:, None]
            Upsi, Uchi = -Yp / a, Yl / (a * cosl)
            Vpsi, Vchi = Yl / (a * cosl), Yp / a
            nz = deg > 0
            A = np.block([[Upsi[:, nz], Uchi[:, nz]], [Vpsi[:, nz], Vchi[:, nz]]])        # [2HW, 2K']
            w2 = np.concatenate([wts, wts])
            Gv = (A.T * w2) @ A
            Pv = np.linalg.solve(Gv + ridge_sh * np.trace(Gv) / len(Gv) * np.eye(len(Gv)), A.T * w2)  # [2K', 2HW]
            Kn = int(nz.sum())
            to_mesh = Ym @ Ps                                                              # [V, HW]
            # winds (u, v) → ζ, δ at the vertices: ζ = −λ ψ
            Zm = -(Ym[:, nz] * lam[nz])                                                    # [V, K']
            pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
            to_grid = face_cubic_weights(mesh, pts, rings=rings)                           # [HW, V]
            # grid ζ, δ → (u, v): ψ = −ζ/λ (degree 0 dropped)
            Pz = Ps[nz] / (-lam[nz])[:, None]                                              # [K', HW] ζ → ψ coefficients
            self.H, self.W, self.Kn = H, W, Kn
            self.nmax, self.radius = nmax, a
            t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype)  # noqa: E731
            self.register_buffer("to_mesh_T", t(to_mesh.T), persistent=False)
            self.register_buffer("to_grid_T", t(to_grid.T), persistent=False)
            self.register_buffer("uv_to_coef_T", t(Pv.T), persistent=False)              # [2HW, 2K']
            self.register_buffer("coef_to_vort_T", t(Zm.T), persistent=False)            # [K', V]
            self.register_buffer("vort_to_coef_T", t(Pz.T), persistent=False)            # [HW, K']
            self.register_buffer("coef_to_u_T", t(np.concatenate([Upsi[:, nz], Uchi[:, nz]], 1).T), persistent=False)  # [2K', HW]
            self.register_buffer("coef_to_v_T", t(np.concatenate([Vpsi[:, nz], Vchi[:, nz]], 1).T), persistent=False)
        else:
            lam = deg * (deg + 1) / a**2
            nz = deg > 0
            Kn = int(nz.sum())
            Ps = np.linalg.solve((Yg.T * wts) @ Yg + ridge_sh * np.eye(len(deg)), Yg.T * wts)   # [K, HW]
            cosl = np.cos(la)[:, None]
            Upsi, Uchi = -Yp[:, nz] / a, Yl[:, nz] / (a * cosl)                                 # [HW, K']
            Vpsi, Vchi = Uchi, -Upsi
            Wu, Wv = Upsi * wts[:, None], Vpsi * wts[:, None]
            Gv = np.block([[Upsi.T @ Wu + Vpsi.T @ Wv, Wu.T @ Uchi + Wv.T @ Vchi],
                           [Uchi.T @ Wu + Vchi.T @ Wv, Uchi.T @ (Uchi * wts[:, None]) + Vchi.T @ (Vchi * wts[:, None])]])
            Gv = 0.5 * (Gv + Gv.T) + ridge_sh * np.trace(Gv) / len(Gv) * np.eye(len(Gv))
            Pv = np.empty((2 * Kn, 2 * H * W), np.float32)                                      # [2K', 2HW]
            Pv[:, : H * W] = np.linalg.solve(Gv, np.concatenate([Wu.T, (Uchi * wts[:, None]).T]))
            Pv[:, H * W:] = np.linalg.solve(Gv, np.concatenate([Wv.T, (Vchi * wts[:, None]).T]))
            del Wu, Wv, Gv
            pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
            tg = face_cubic_weights(mesh, pts, rings=rings, sparse=True).tocoo()                # [HW, V]
            self.H, self.W, self.Kn = H, W, Kn
            self.nmax, self.radius = nmax, a
            self.register_buffer("sh_fit_T", t(Ps.T), persistent=False)                         # [HW, K]
            self.register_buffer("sh_mesh_T", t(Ym.T), persistent=False)                        # [K, V]
            self.register_buffer("to_grid_S", torch.sparse_coo_tensor(
                np.stack([tg.row, tg.col]), torch.as_tensor(tg.data, dtype=dtype), tg.shape).coalesce(), persistent=False)
            self.register_buffer("uv_to_coef_T", torch.as_tensor(Pv.T.copy(), dtype=dtype), persistent=False)
            del Pv
            self.register_buffer("coef_to_vort_T", t(-(Ym[:, nz] * lam[nz]).T), persistent=False)
            self.register_buffer("vort_to_coef_T", t((Ps[nz] / (-lam[nz])[:, None]).T), persistent=False)
            self.register_buffer("coef_to_u_T", t(np.concatenate([Upsi, Uchi], 1).T), persistent=False)
            self.register_buffer("coef_to_v_T", t(np.concatenate([Vpsi, Vchi], 1).T), persistent=False)
        self.stokes = bool(stokes)
        if stokes:
            # the winds as a 1-form on the rhombi of the two staggered manifolds (design.md §33.7): circulation along
            # the B edge and flux across it, both from the harmonic winds at the crossing point of the two edges
            i, j, f, g, m, tB, nu, sgn = dual_rhombi(mesh)
            latm = np.clip(np.arcsin(np.clip(m[:, 2], -1, 1)), -np.pi / 2 + 1e-6, np.pi / 2 - 1e-6)  # a pole is a crossing point
            lonm = np.arctan2(m[:, 1], m[:, 0])
            Ye, Yel, Yep, _, _ = real_sh(nmax, np.pi / 2 - latm, lonm)
            ce = np.cos(latm)[:, None]
            east = np.stack([-np.sin(lonm), np.cos(lonm), 0 * lonm], -1)
            north = np.stack([-np.sin(latm) * np.cos(lonm), -np.sin(latm) * np.sin(lonm), np.cos(latm)], -1)
            Ue = np.concatenate([-Yep[:, nz] / a, Yel[:, nz] / (a * ce)], 1)          # [E, 2K'] eastward wind
            Vn = np.concatenate([Yel[:, nz] / (a * ce), Yep[:, nz] / a], 1)           # northward wind
            lB = np.linalg.norm(tB, axis=1)
            circ = Ue * (east * tB).sum(1)[:, None] + Vn * (north * tB).sum(1)[:, None]            # ∫ u·dl along f → g
            flux = (Ue * (east * nu).sum(1)[:, None] + Vn * (north * nu).sum(1)[:, None]) * lB[:, None]  # out of i, into j
            self.register_buffer("coef_to_circ_T", t((circ * sgn[:, None]).T), persistent=False)   # counter-clockwise around i
            self.register_buffer("coef_to_flux_T", t(flux.T), persistent=False)
            if self.lean:
                self.register_buffer("sh_cross_T", t(Ye.T), persistent=False)                       # [K, E]
            else:
                self.register_buffer("to_cross_T", t((Ye @ Ps).T), persistent=False)                # scalars at the crossing points
            self.register_buffer("edge_i", torch.as_tensor(i, dtype=torch.long), persistent=False)
            self.register_buffer("edge_j", torch.as_tensor(j, dtype=torch.long), persistent=False)
            self.register_buffer("mass", t(mesh.mass), persistent=False)

    def _grid(self, x: torch.Tensor) -> torch.Tensor:
        """Mesh [..., V] → grid points [..., HW] through the cubic face weights."""
        if not self.lean:
            return x @ self.to_grid_T
        m = self.to_grid_S
        return torch.sparse.mm(m, x.reshape(-1, x.shape[-1]).T.to(m.dtype)).T.reshape(*x.shape[:-1], m.shape[0]).to(x.dtype)

    def scalar_to_mesh(self, x: torch.Tensor) -> torch.Tensor:
        if self.lean:
            return (x.flatten(-2) @ self.sh_fit_T) @ self.sh_mesh_T
        return x.flatten(-2) @ self.to_mesh_T

    def scalar_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        return self._grid(x).unflatten(-1, (self.H, self.W))

    def winds_to_mesh(self, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Grid (u, v) [..., H, W] → ζ, δ [..., V] at the mesh vertices through ψ, χ harmonics."""
        c = torch.cat([u.flatten(-2), v.flatten(-2)], -1) @ self.uv_to_coef_T         # [..., 2K']
        cpsi, cchi = c[..., : self.Kn], c[..., self.Kn:]
        return cpsi @ self.coef_to_vort_T, cchi @ self.coef_to_vort_T

    def vortdiv_to_grid(self, zeta: torch.Tensor, div: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mesh ζ, δ [..., V] → grid (u, v) [..., H, W]: face polynomials to the grid, harmonics, ψ, χ, winds."""
        cz = self._grid(zeta) @ self.vort_to_coef_T
        cd = self._grid(div) @ self.vort_to_coef_T
        c = torch.cat([cz, cd], -1)
        return (c @ self.coef_to_u_T).unflatten(-1, (self.H, self.W)), (c @ self.coef_to_v_T).unflatten(-1, (self.H, self.W))


    # ------------------------------------------------------------------ winds on the rhombi of a C-grid (design.md §38)
    def add_dual_edges(self, dual, quad: int = 4, chunk: int = 4096) -> None:
        """Register the map grid (u, v) → u_e = (1/dc)∫ u·t ds along every A edge of ``dual`` (a
        ``ncore.manifold.trisk.DualMesh``, its edge order), from the grid's harmonics (n ≤ nmax) at ``quad``
        Gauss–Legendre points of the great-circle arc i1 → i2: the circulation of A's edges per length, so the
        vorticity of B's triangles (Stokes) is the harmonic vorticity's average over the triangle."""
        tq, wq = np.polynomial.legendre.leggauss(quad)
        tq, wq = 0.5 * (tq + 1), 0.5 * wq
        p, q = dual.x[dual.i1], dual.x[dual.i2]
        om = np.arccos(np.clip(np.einsum("ei,ei->e", p, q), -1, 1))[:, None, None]
        pts = (np.sin((1 - tq)[None, :, None] * om) * p[:, None] + np.sin(tq[None, :, None] * om) * q[:, None]) / np.sin(om)
        tan = np.cross(np.cross(p, q)[:, None, :], pts)
        tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
        pts, tan = pts.reshape(-1, 3), tan.reshape(-1, 3)
        a = self.radius
        rows = []
        for k in range(0, len(pts), chunk):
            r, t = pts[k:k + chunk], tan[k:k + chunk]
            lat = np.clip(np.arcsin(np.clip(r[:, 2], -1, 1)), -np.pi / 2 + 1e-6, np.pi / 2 - 1e-6)
            lon = np.arctan2(r[:, 1], r[:, 0])
            _, Yl, Yp, deg, _ = real_sh(self.nmax, np.pi / 2 - lat, lon)
            nz = deg > 0
            c = np.cos(lat)[:, None]
            east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
            north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
            te, tn = (east * t).sum(1)[:, None], (north * t).sum(1)[:, None]
            Ue = np.concatenate([-Yp[:, nz] / a, Yl[:, nz] / (a * c)], 1)
            Vn = np.concatenate([Yl[:, nz] / (a * c), Yp[:, nz] / a], 1)
            rows.append(Ue * te + Vn * tn)
        M = np.concatenate(rows).reshape(len(dual.i1), quad, -1)
        M = (M * wq[None, :, None]).sum(1)  # [E, 2K']
        self.register_buffer("coef_to_uedge_T", torch.as_tensor(np.ascontiguousarray(M.T), dtype=self.coef_to_vort_T.dtype),
                             persistent=False)

    def winds_to_dual_edges(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Grid (u, v) [..., H, W] → u_e [..., E] (``add_dual_edges``)."""
        c = torch.cat([u.flatten(-2), v.flatten(-2)], -1) @ self.uv_to_coef_T
        return c @ self.coef_to_uedge_T

    # ------------------------------------------------------------------ winds as a 1-form on the rhombi (Stokes)
    def scalar_to_crossings(self, x: torch.Tensor) -> torch.Tensor:
        """Grid scalar [..., H, W] → its harmonic value at the crossing points of the rhombi [..., E]."""
        if self.lean:
            return (x.flatten(-2) @ self.sh_fit_T) @ self.sh_cross_T
        return x.flatten(-2) @ self.to_cross_T

    def winds_to_edges(self, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Grid (u, v) [..., H, W] → the two components of the wind 1-form on every rhombus [..., E]: the
        circulation along the B edge (counter-clockwise around the A edge's first vertex) and the flux across it."""
        c = torch.cat([u.flatten(-2), v.flatten(-2)], -1) @ self.uv_to_coef_T
        return c @ self.coef_to_circ_T, c @ self.coef_to_flux_T

    def edges_to_vortdiv(self, circ: torch.Tensor, flux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stokes and Gauss on B's faces (the cells around A's vertices): ζ, δ [..., V] = Σ over the cell's edges / M.
        With M the lumped mass of the core, Mζ is exactly the circulation 2-form that the core's Poisson solve reads."""
        shp = circ.shape[:-1]
        cz = circ.reshape(-1, circ.shape[-1]).T
        fz = flux.reshape(-1, flux.shape[-1]).T
        z = cz.new_zeros(self.mass.shape[0], cz.shape[1])
        d = torch.zeros_like(z)
        z.index_add_(0, self.edge_i, cz)
        z.index_add_(0, self.edge_j, -cz)
        d.index_add_(0, self.edge_i, fz)
        d.index_add_(0, self.edge_j, -fz)
        m = self.mass.to(z.dtype)[:, None]
        return (z / m).T.reshape(*shp, -1), (d / m).T.reshape(*shp, -1)
