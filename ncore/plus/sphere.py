"""The 1.5° grid of the + version, its harmonics, and its way to the core's mesh and back (design.md §65.75).

Everything here is matrices of a few MB and FFTs: nothing grows with (cells)², so the same code serves mesh level 5 and 6.

* ``shift_rows``: the archive's 121 rows have two at the poles, which no network and no area weight knows what to do with. The
  meridians are great circles, so a shift by half a row along them is a phase of the FFT: 120 rows half a row from the poles,
  exact for all that the grid holds but its last wavenumber, and the way back gives the 121 rows again.
* ``Harmonics``: scalars and winds ⇄ coefficients c[m, n] = a − i b of P_nm(φ)(a cos mλ + b sin mλ), every harmonic with the mean
  square 1 over the sphere (``ncore.stochastic.downscale.legendre``). The winds go by the spin ±1 harmonics: with S± = dP/dφ ± m P/cos φ

      F_m[u] ± i F_m[v] = −(1/a) Σ_n S±_nm (ψ ∓ i χ)_nm,

  each family orthogonal over the sphere, so ζ = −n(n+1)/a² ψ and δ = −n(n+1)/a² χ come out of u, v without a derivative on the grid.
* ``GridMesh``: the grid's harmonics up to ``top`` on a grid twice (or three times) as fine, six-point Lagrange weights from there to
  A's cells and, as line averages, to A's edges (``FaceSpectralRemap`` evaluates the same series with dense matrices; at mesh level 6
  they would hold 17 GB); back by the cubic polynomials of the mesh's faces, the winds through ζ and δ."""

from __future__ import annotations

import math
import os

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from ncore.stochastic.downscale import EARTH, legendre


def rows_of(h: int) -> np.ndarray:
    """Latitudes (degrees, south → north) of ``h`` rows that lie half a row from the poles."""
    return -90 + 180 / h * (np.arange(h) + 0.5)


def _phase(f: torch.Tensor, by: float) -> torch.Tensor:
    """The ring f [..., R, C] moved by ``by`` points along its second-last dimension."""
    R = f.shape[-2]
    G = torch.fft.rfft(f, dim=-2)
    k = torch.arange(G.shape[-2], device=f.device, dtype=f.dtype)
    turn = torch.polar(torch.where(k < R // 2, 1.0, 0.0).to(f.dtype), 2 * math.pi * by / R * k)  # the last wavenumber has no phase of its own
    return torch.fft.irfft(G * turn[:, None], n=R, dim=-2)


def shift_rows(f: torch.Tensor, vector: bool = False) -> torch.Tensor:
    """Fields [..., h + 1, w] with rows at both poles → [..., h, w] half a row between them. ``vector``: a component of the wind, whose
    east and north turn round on the other side of a pole."""
    s, half = -1.0 if vector else 1.0, f.shape[-1] // 2
    near, far = f[..., :half], s * f[..., half:]
    pole = 0.5 * (near + far)
    ring = torch.cat([pole[..., :1, :], near[..., 1:-1, :], pole[..., -1:, :], far[..., 1:-1, :].flip(-2)], -2)
    out = _phase(ring, 0.5)
    h = f.shape[-2] - 1
    return torch.cat([out[..., :h, :], s * out[..., h:, :].flip(-2)], -1)


def unshift_rows(f: torch.Tensor, vector: bool = False) -> torch.Tensor:
    """The way back: [..., h, w] → [..., h + 1, w]."""
    s, h, half = -1.0 if vector else 1.0, f.shape[-2], f.shape[-1] // 2
    out = _phase(torch.cat([f[..., :half], s * f[..., half:].flip(-2)], -2), -0.5)
    far = torch.cat([out[..., :1, :], out[..., h + 1:, :].flip(-2), out[..., h: h + 1, :]], -2)
    return torch.cat([out[..., :h + 1, :], s * far], -1)


class Harmonics(nn.Module):
    """Fields and winds [..., h, w] on ``rows_of(h)`` and w longitudes from 0° ⇄ complex coefficients [..., m, n], m, n ≤ ``top``.
    ``analysis`` = False: only the way from the coefficients to the grid."""

    def __init__(self, h: int, w: int, top: int, analysis: bool = True, dtype=torch.float32):
        super().__init__()
        if top > h - 1 or top > w // 2 - 1:
            raise ValueError(f"{h} × {w} points do not hold the degree {top}")
        self.h, self.w, self.top = h, w, top
        lat = rows_of(h)
        phi = np.deg2rad(lat)
        P = legendre(top, lat)
        n, m = np.arange(top + 1.0)[None, :, None], np.arange(top + 1.0)[:, None, None]
        below = np.concatenate([np.zeros_like(P[:, :1]), P[:, :-1]], 1)
        slope = (np.sqrt(((2 * n + 1) * (n * n - m * m)).clip(0) / np.maximum(2 * n - 1, 1)) * below - n * np.sin(phi) * P) / np.cos(phi)
        turn = m * P / np.cos(phi)
        th, k = np.pi * (np.arange(h) + 0.5) / h, np.arange(0, h, 2)
        area = np.cos(np.outer(th, k)) @ (np.where(k == 0, 0.5, 1.0) * 2 / (1.0 - k * k))  # Fejér's weights
        area /= area.sum()
        put = lambda name, a: self.register_buffer(name, torch.as_tensor(np.where(np.abs(a) > 1e-20, a, 0.0), dtype=dtype), persistent=False)  # noqa: E731
        put("area", area)
        half = np.where(np.arange(top + 1) == 0, 1.0, 0.5)[:, None, None]  # a real Fourier sum counts every m but 0 twice
        for name, X, first in (("scalar", P, 0), ("plus", slope + turn, 1), ("minus", slope - turn, 1)):
            put(f"{name}_out", X * half)
            if not analysis:
                continue
            Q = np.zeros_like(X)
            for mm in range(top + 1):
                a = max(mm, first)
                p = X[mm, a:] * area
                G = p @ X[mm, a:].T
                Q[mm, a:] = np.linalg.solve(G + 1e-7 * np.diag(np.diag(G)), p)
            put(f"{name}_in", (Q / half).transpose(0, 2, 1))
        deg = np.arange(top + 1.0)
        put("degree", deg)
        put("to_potential", np.where(deg > 0, -(EARTH**2) / np.maximum(deg * (deg + 1), 1), 0.0))  # Δ⁻¹
        put("laplace", -deg * (deg + 1) / EARTH**2)

    # ------------------------------------------------------------------ the two halves of a transform
    def _rows(self, f: torch.Tensor, top: int) -> torch.Tensor:
        return torch.fft.rfft(f, norm="forward")[..., : top + 1]  # [..., h, m]

    def _fit(self, F: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        """Σ_h F[..., h, m] Q[m, h, n]."""
        lead, (h, m) = F.shape[:-2], F.shape[-2:]
        A = torch.view_as_real(F.reshape(-1, h, m)).permute(2, 0, 3, 1).reshape(m, -1, h)  # [m, 2 K, h]
        C = torch.bmm(A, Q[:m, :, :m]).view(m, -1, 2, m).permute(1, 0, 3, 2).contiguous()
        return torch.view_as_complex(C).view(*lead, m, m)

    def _sum(self, c: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Σ_n c[..., m, n] X[m, n, h] → [..., h, m]."""
        lead, m = c.shape[:-2], c.shape[-1]
        A = torch.view_as_real(c.reshape(-1, m, m)).permute(1, 0, 3, 2).reshape(m, -1, m)
        F = torch.bmm(A, X[:m, :m]).view(m, -1, 2, self.h).permute(1, 3, 0, 2).contiguous()
        return torch.view_as_complex(F).view(*lead, self.h, m)

    # ------------------------------------------------------------------ scalars
    def coef(self, f: torch.Tensor, top: int | None = None) -> torch.Tensor:
        top = self.top if top is None else top
        return self._fit(self._rows(f, top), self.scalar_in)

    def grid(self, c: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft(self._sum(c, self.scalar_out), n=self.w, norm="forward")

    def low(self, f: torch.Tensor, top: int) -> torch.Tensor:
        """The harmonics up to ``top`` of the fields."""
        return self.grid(self.coef(f, top))

    # ------------------------------------------------------------------ winds
    def vortdiv(self, u: torch.Tensor, v: torch.Tensor, top: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """The coefficients of ζ and δ (1/s) of the wind u, v (m/s)."""
        top = self.top if top is None else top
        U, V = self._rows(u, top), self._rows(v, top)
        a = self._fit(U + 1j * V, self.plus_in) * -EARTH  # ψ − iχ
        b = self._fit(U - 1j * V, self.minus_in) * -EARTH  # ψ + iχ
        lap = self.laplace[: top + 1]
        return 0.5 * (a + b) * lap, -0.5j * (b - a) * lap

    def wind(self, zeta: torch.Tensor, div: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """u, v (m/s) from the coefficients of ζ and δ."""
        inv = self.to_potential[: zeta.shape[-1]]
        psi, chi = zeta * inv, div * inv
        A = self._sum(psi - 1j * chi, self.plus_out) / -EARTH
        B = self._sum(psi + 1j * chi, self.minus_out) / -EARTH
        back = lambda F: torch.fft.irfft(F, n=self.w, norm="forward")  # noqa: E731
        return back(0.5 * (A + B)), back(-0.5j * (A - B))

    # ------------------------------------------------------------------ statistics of the degrees
    def power(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        """[..., n]: the part of every degree in the mean product of two fields over the sphere, from their coefficients."""
        return (a * (a if b is None else b).conj()).real.sum(-2)

    def draw(self, *lead: int, generator: torch.Generator | None = None, top: int | None = None) -> torch.Tensor:
        """Normal coefficients [*lead, m, n] of the variance 1 each (the sines of m = 0 are none)."""
        k = (self.top if top is None else top) + 1
        dev = self.degree.device
        c = torch.randn(*lead, k, k, 2, generator=generator, device=dev if generator is None else generator.device).to(dev)
        c[..., 0, :, 1] = 0
        c = torch.view_as_complex(c)
        n = self.degree[:k]
        return c * (n >= n[:, None])


# ---------------------------------------------------------------------- the way to the mesh and back
class SparseMap(nn.Module):
    """A sparse matrix applied to the last dimension; its three arrays move with the module, the CSR tensor is made where they are."""

    def __init__(self, M: sp.spmatrix, dtype=torch.float32):
        super().__init__()
        M = sp.csr_matrix(M)
        M.sum_duplicates()
        self.shape = M.shape
        self.register_buffer("crow", torch.as_tensor(M.indptr.astype(np.int64)), persistent=False)
        self.register_buffer("col", torch.as_tensor(M.indices.astype(np.int64)), persistent=False)
        self.register_buffer("val", torch.as_tensor(M.data, dtype=dtype), persistent=False)
        self._made = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._made is None or self._made.device != self.val.device or self._made.dtype != self.val.dtype:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
                self._made = torch.sparse_csr_tensor(self.crow, self.col, self.val, size=self.shape, check_invariants=False)
        y = self._made @ x.reshape(-1, self.shape[1]).T.contiguous()
        return y.T.reshape(*x.shape[:-1], self.shape[0]).contiguous()


def lagrange(points: np.ndarray, h: int, w: int, order: int = 6):
    """(rows [P · order²], columns, weights) of the ``order``-point Lagrange polynomials in latitude and longitude from the grid
    ``rows_of(h)`` × w to unit vectors [P, 3]. Beyond a pole the rows go on on the other side."""
    lat = np.degrees(np.arcsin(points[:, 2].clip(-1, 1)))
    lon = np.degrees(np.arctan2(points[:, 1], points[:, 0])) % 360
    r, c = (lat + 90) * h / 180 - 0.5, lon * w / 360
    i0, j0 = np.floor(r).astype(int) - order // 2 + 1, np.floor(c).astype(int) - order // 2 + 1
    k = np.arange(order)

    def weights(x):  # x: the place counted from the first point [P]
        out = np.ones((len(x), order))
        for a in range(order):
            for b in range(order):
                if a != b:
                    out[:, a] *= (x - b) / (a - b)
        return out

    wi, wj = weights(r - i0), weights(c - j0)
    i, j = i0[:, None] + k, j0[:, None] + k
    over = (i < 0) | (i >= h)
    i = np.where(i < 0, -1 - i, np.where(i >= h, 2 * h - 1 - i, i))
    col = i[:, :, None] * w + (j[:, None, :] + over[:, :, None] * (w // 2)) % w
    row = np.broadcast_to(np.arange(len(points))[:, None, None], col.shape)
    return row.ravel(), col.ravel(), (wi[:, :, None] * wj[:, None, :]).ravel()


def _unit(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


class GridMesh(nn.Module):
    """The maps of the core (the interface of ``FaceSpectralRemap``) for the grid of ``harmonics``: what goes in is the grid's
    harmonics up to ``top`` ≤ the mesh's own resolution (63 on level 5, 119 on level 6); ``cache``: a directory for the weights of
    the faces' polynomials (minutes on level 6)."""

    def __init__(self, mesh, dual, harmonics: Harmonics, top: int, quad: int = 4, cache: str | None = None):
        super().__init__()
        h, w = harmonics.h, harmonics.w
        self.h, self.w, self.top, self.sh = h, w, int(top), harmonics
        times = 2 if top <= 0.6 * h else 3
        self.finer = Harmonics(times * h, times * w, self.top, analysis=False)
        H, W = self.finer.h, self.finer.w
        x = mesh.xyz / mesh.radius
        a, b, v = lagrange(x, H, W)
        self.to_cells = SparseMap(sp.coo_matrix((v, (a, b)), shape=(len(x), H * W)))
        # the wind along the edges: u, v → the three components in space (smooth over the poles) at the Gauss points of the arc
        t, g = np.polynomial.legendre.leggauss(quad)
        t, g = 0.5 * (t + 1), 0.5 * g
        p, q = dual.x[dual.i1], dual.x[dual.i2]
        om = np.arccos(np.clip((p * q).sum(1), -1, 1))[:, None, None]
        pts = (np.sin((1 - t)[None, :, None] * om) * p[:, None] + np.sin(t[None, :, None] * om) * q[:, None]) / np.sin(om)
        tan = np.cross(np.cross(p, q)[:, None, :], pts)
        tan = (tan / np.linalg.norm(tan, axis=-1, keepdims=True) * g[None, :, None]).reshape(-1, 3)
        a, b, v = lagrange(pts.reshape(-1, 3), H, W)
        lat, lon = np.meshgrid(np.deg2rad(rows_of(H)), 2 * np.pi * np.arange(W) / W, indexing="ij")
        lat, lon = lat.ravel(), lon.ravel()
        east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
        north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
        along = lambda e: v * (tan[a] * e[b]).sum(1)  # noqa: E731
        E = len(dual.i1)
        self.to_edges = SparseMap(sp.coo_matrix((np.concatenate([along(east), along(north)]), (np.tile(a // quad, 2), np.concatenate([b, b + H * W]))),
                                                shape=(E, 2 * H * W)))
        self.to_grid = SparseMap(self._faces(mesh, cache))

    def _faces(self, mesh, cache):
        from ncore.manifold.face_spectral import face_cubic_weights

        file = None if cache is None else os.path.join(cache, f"faces_{mesh.n_vertices}_{self.h}x{self.w}.npz")
        if file is not None and os.path.exists(file):
            return sp.load_npz(file)
        lat, lon = np.meshgrid(rows_of(self.h), 360 / self.w * np.arange(self.w), indexing="ij")
        M = face_cubic_weights(mesh, _unit(lat.ravel(), lon.ravel()), sparse=True).tocsr()
        if file is not None:
            os.makedirs(cache, exist_ok=True)
            sp.save_npz(file + f".{os.getpid()}.npz", M)
            os.replace(file + f".{os.getpid()}.npz", file)
        return M

    def scalar_to_mesh(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_cells(self.finer.grid(self.sh.coef(x, self.top)).flatten(-2))

    def winds_to_dual_edges(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """The wind's average along every A edge, in the direction of its two cells."""
        return self.to_edges(torch.cat([f.flatten(-2) for f in self.finer.wind(*self.sh.vortdiv(u, v, self.top))], -1))

    def scalar_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_grid(x).unflatten(-1, (self.h, self.w))

    def vortdiv_to_grid(self, zeta: torch.Tensor, div: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.sh.coef(torch.stack([self.scalar_to_grid(zeta), self.scalar_to_grid(div)]), self.top)
        return self.sh.wind(c[0], c[1])
