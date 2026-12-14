"""The computational manifold: a piecewise-flat (Regge) approximation of the sphere S²_a.

The atmosphere's horizontal domain is the 2-sphere of radius ``a`` with its round metric
``g = a²(dφ² + cos²φ dλ²)``. Instead of expanding fields in spherical harmonics (dinosaur), we
approximate the *manifold itself* by a simplicial complex whose metric is given by edge lengths
(Regge calculus). Every operator in :mod:`ncore.manifold.operators` is then built from this
discrete metric, so the solver works with the geometry directly.

The complex is a subdivided icosahedron: a Delaunay triangulation with all angles acute, so the
circumcentric dual is well defined and the cotangent Hodge star is positive (a discrete
Riemannian metric, not a degenerate one). Unlike the lat-lon grid it has no pole singularity,
so the time step is not limited by converging meridians.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_RADIUS = 6.371e6  # m


def _icosahedron() -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5**0.5) / 2.0
    v = np.array(
        [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
         [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=np.float64)
    f = np.array(
        [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
         [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
         [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
         [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    return v / np.linalg.norm(v, axis=1, keepdims=True), f


def _subdivide(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = list(v)
    cache: dict[tuple[int, int], int] = {}

    def mid(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in cache:
            p = verts[i] + verts[j]
            verts.append(p / np.linalg.norm(p))
            cache[key] = len(verts) - 1
        return cache[key]

    out = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return np.array(verts), np.array(out, dtype=np.int64)


@dataclass
class SphereMesh:
    """Geometry of the simplicial sphere. Arrays are numpy float64; ``ops`` converts to torch.

    Attributes:
      xyz:   [V, 3] vertex positions on the sphere of radius ``radius`` (embedding, used only for the
             rotation axis (Coriolis), lat/lon, and tangent frames for u/v input/output).
      faces: [F, 3] vertex indices, counter-clockwise seen from outside (outward orientation).
      area:  [F] face areas (the Regge metric's volume form), rescaled so Σ area = 4πa².
      cot:   [F, 3] cotangent of the interior angle at each local vertex (metric-only quantity).
      mass:  [V] lumped mass (barycentric dual area): ``M_i = Σ_{T∋i} |T|/3``.
      grad_basis: [F, 3, 3] ∇φ_a on each face (embedded vector), for vector input/output only.
    """

    radius: float
    xyz: np.ndarray
    faces: np.ndarray
    area: np.ndarray
    cot: np.ndarray
    mass: np.ndarray
    grad_basis: np.ndarray
    lat: np.ndarray
    lon: np.ndarray

    @property
    def n_vertices(self) -> int:
        return self.xyz.shape[0]

    @property
    def edges(self) -> np.ndarray:
        e = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        return np.unique(np.sort(e, axis=1), axis=0)

    @classmethod
    def icosahedral(cls, level: int = 4, radius: float = EARTH_RADIUS, rotation=None) -> SphereMesh:
        """``rotation`` (a 3×3 rotation matrix) turns the whole mesh rigidly; the intrinsic (Regge) geometry is
        unchanged, only its placement relative to the Earth's axis (see ``ncore.manifold.symmetry``)."""
        v, f = _icosahedron()
        if rotation is not None:
            v = v @ np.asarray(rotation, dtype=np.float64).T
        for _ in range(level):
            v, f = _subdivide(v, f)
        # orient every face outward
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        flip = np.einsum("fi,fi->f", np.cross(p1 - p0, p2 - p0), p0 + p1 + p2) < 0
        f[flip] = f[flip][:, [0, 2, 1]]
        return cls.from_simplicial(v, f, radius)

    @classmethod
    def from_simplicial(cls, unit_xyz: np.ndarray, faces: np.ndarray, radius: float) -> SphereMesh:
        x = unit_xyz * radius
        p = x[faces]  # [F, 3, 3]
        # Regge metric: squared edge lengths opposite each local vertex
        e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], axis=1)  # e_a opposite a, CCW
        l2 = np.einsum("fai,fai->fa", e, e)
        # Heron (intrinsic) area from edge lengths
        l = np.sqrt(l2)
        s = l.sum(1) / 2
        area = np.sqrt(np.maximum(s * (s - l[:, 0]) * (s - l[:, 1]) * (s - l[:, 2]), 0))
        # cot of angle at vertex a: (l_b² + l_c² − l_a²) / (4|T|) — law of cosines, metric only
        cot = (l2.sum(1, keepdims=True) - 2 * l2) / (4 * area[:, None])
        # embedded gradient basis ∇φ_a = n × e_a / (2|T|)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        grad_basis = np.cross(n[:, None, :], e) / (2 * area[:, None, None])
        # rescale the polyhedron to the true surface area 4πa² (cot and stiffness are scale invariant in 2D)
        scale2 = 4 * np.pi * radius**2 / area.sum()
        area = area * scale2
        grad_basis = grad_basis / np.sqrt(scale2)
        mass = np.zeros(len(x))
        np.add.at(mass, faces.ravel(), np.repeat(area / 3, 3))
        lat = np.arcsin(np.clip(unit_xyz[:, 2], -1, 1))
        lon = np.arctan2(unit_xyz[:, 1], unit_xyz[:, 0]) % (2 * np.pi)
        return cls(radius, x, faces, area, cot, mass, grad_basis, lat, lon)

    def tangent_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit east and north vectors at each vertex (undefined exactly at a pole: any frame is used)."""
        lat, lon = self.lat, self.lon
        east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=1)
        north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=1)
        return east, north
