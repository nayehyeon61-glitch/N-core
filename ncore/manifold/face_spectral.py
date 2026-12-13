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


def face_cubic_weights(mesh: SphereMesh, points: np.ndarray, rings: int = 2, ridge: float = 1e-6):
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
    for k, q in enumerate(points):
        cand = np.argsort(-(xyz[F].mean(1) @ q))[:8]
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
    W = np.zeros((len(points), mesh.n_vertices))
    np.add.at(W, (np.array(rows), np.array(cols)), np.array(vals))
    return W


class FaceSpectralRemap(nn.Module):
    """Higher-order grid ↔ mesh maps (design.md §32). Same scalar interface as ``LatLonRemap`` plus the
    vorticity–divergence path of the winds."""

    def __init__(self, mesh: SphereMesh, lat_deg: np.ndarray, lon_deg: np.ndarray, nmax: int = 30, rings: int = 2,
                 ridge_sh: float = 1e-8, dtype=torch.float32):
        super().__init__()
        lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
        H, W = len(lat), len(lon)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        la, lo = la.ravel(), lo.ravel()
        a = float(mesh.radius)
        Yg, Yl, Yp, deg, _ = real_sh(nmax, np.pi / 2 - la, lo)
        Ym, _, _, _, _ = real_sh(nmax, np.pi / 2 - mesh.lat, mesh.lon)
        wts = np.cos(la)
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
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=dtype)  # noqa: E731
        self.register_buffer("to_mesh_T", t(to_mesh.T), persistent=False)
        self.register_buffer("to_grid_T", t(to_grid.T), persistent=False)
        self.register_buffer("uv_to_coef_T", t(Pv.T), persistent=False)              # [2HW, 2K']
        self.register_buffer("coef_to_vort_T", t(Zm.T), persistent=False)            # [K', V]
        self.register_buffer("vort_to_coef_T", t(Pz.T), persistent=False)            # [HW, K']
        self.register_buffer("coef_to_u_T", t(np.concatenate([Upsi[:, nz], Uchi[:, nz]], 1).T), persistent=False)  # [2K', HW]
        self.register_buffer("coef_to_v_T", t(np.concatenate([Vpsi[:, nz], Vchi[:, nz]], 1).T), persistent=False)

    def scalar_to_mesh(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(-2) @ self.to_mesh_T

    def scalar_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.to_grid_T).unflatten(-1, (self.H, self.W))

    def winds_to_mesh(self, u: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Grid (u, v) [..., H, W] → ζ, δ [..., V] at the mesh vertices through ψ, χ harmonics."""
        c = torch.cat([u.flatten(-2), v.flatten(-2)], -1) @ self.uv_to_coef_T         # [..., 2K']
        cpsi, cchi = c[..., : self.Kn], c[..., self.Kn:]
        return cpsi @ self.coef_to_vort_T, cchi @ self.coef_to_vort_T

    def vortdiv_to_grid(self, zeta: torch.Tensor, div: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mesh ζ, δ [..., V] → grid (u, v) [..., H, W]: face polynomials to the grid, harmonics, ψ, χ, winds."""
        cz = (zeta @ self.to_grid_T) @ self.vort_to_coef_T
        cd = (div @ self.to_grid_T) @ self.vort_to_coef_T
        c = torch.cat([cz, cd], -1)
        return (c @ self.coef_to_u_T).unflatten(-1, (self.H, self.W)), (c @ self.coef_to_v_T).unflatten(-1, (self.H, self.W))
