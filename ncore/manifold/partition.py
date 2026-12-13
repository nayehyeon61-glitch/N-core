"""Non-uniform partitions of the sphere with a prescribed vertex density (design.md §29).

The icosahedral mesh spends its vertices evenly. The manifold and its metric stay the round sphere whatever the
partition is: a partition only chooses *where* the Regge complex samples it. Because the exterior derivative and
the wedge product of :mod:`ncore.manifold.operators` are metric-free and the Hodge star is built from the edge
lengths alone, any triangulation of the sphere can carry the core unchanged.

Two families with a target vertex density ρ(x) (vertices per unit area, area mean 1):

* ``cvt_partition``: a centroidal Voronoi tessellation (Lloyd's iteration with a density, as the SCVT meshes of
  MPAS) and its Delaunay triangulation. The connectivity changes (valence 5/7 defects appear), the cells stay
  close to equilateral.
* ``warp_partition``: the icosahedral connectivity is kept and the vertices are moved (r-adaptivity) by a spring
  relaxation towards edge lengths ∝ ρ^(-1/2). An isotropic change of cell size at fixed regular connectivity is a
  conformal map of the sphere, and those are only the Möbius maps, so this family is necessarily anisotropic for
  a general density.

``SmoothDensity`` holds ρ as the exponential of a low-degree real spherical-harmonic series, so that it can be
evaluated at any point and stays positive.
"""

from __future__ import annotations

import numpy as np

from ncore.manifold.mesh import SphereMesh, _icosahedron, _subdivide


def real_sph_harm(xyz: np.ndarray, lmax: int) -> np.ndarray:
    """Real orthonormal spherical harmonics at unit vectors ``xyz`` [N, 3] → [N, (lmax + 1)²] (l, then m = −l…l)."""
    from scipy.special import sph_harm_y

    theta = np.arccos(np.clip(xyz[:, 2], -1, 1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    cols = []
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            y = sph_harm_y(l, abs(m), theta, phi)
            cols.append(y.real if m == 0 else np.sqrt(2) * (y.imag if m < 0 else y.real))
    return np.stack(cols, 1)


class SmoothDensity:
    """ρ(x) = exp(Σ c_lm Y_lm(x)) / area mean: a positive, smooth vertex density on the unit sphere."""

    def __init__(self, coef: np.ndarray, lmax: int, zonal: bool = False):
        self.coef, self.lmax, self.zonal = np.asarray(coef, dtype=np.float64), int(lmax), bool(zonal)
        q = fibonacci_sphere(20000)
        self._norm = float(np.exp(self._series(q)).mean())

    def _series(self, xyz: np.ndarray) -> np.ndarray:
        return real_sph_harm(xyz, self.lmax) @ self.coef

    def __call__(self, xyz: np.ndarray) -> np.ndarray:
        return np.exp(self._series(np.asarray(xyz, dtype=np.float64))) / self._norm

    @classmethod
    def fit(cls, xyz: np.ndarray, values: np.ndarray, weights: np.ndarray, power: float = 1.0 / 3.0, lmax: int = 6,
            zonal: bool = False, contrast: float | None = None) -> "SmoothDensity":
        """Least-squares fit of ``power · log(values)`` (values > 0 at unit vectors ``xyz``, area weights).

        ``power`` = 1/3 is the density that minimises ∫ h⁴ a² dA of a second-order scheme at a fixed vertex count
        when ``values`` is the local squared amplitude a² (h ∝ a^(-1/3), ρ ∝ h⁻²). ``zonal`` keeps m = 0 only;
        ``contrast`` caps max ρ / min ρ of the fitted series by scaling its non-constant part."""
        Y = real_sph_harm(xyz, lmax)
        if zonal:
            keep = np.array([m == 0 for l in range(lmax + 1) for m in range(-l, l + 1)])
            Y = Y * keep
        g = power * np.log(np.maximum(values, 1e-12 * values.max()))
        sw = np.sqrt(weights / weights.sum())
        coef = np.linalg.lstsq(Y * sw[:, None], g * sw, rcond=None)[0]
        if contrast is not None:
            s = Y @ coef
            s = s - np.average(s, weights=weights)
            span = s.max() - s.min()
            if span > np.log(contrast):
                coef = coef * (np.log(contrast) / span)
        return cls(coef, lmax, zonal)

    @classmethod
    def uniform(cls) -> "SmoothDensity":
        return cls(np.zeros(1), 0)


class TabulatedDensity:
    """Nearest-neighbour table of a density on ``samples`` nearly equal-area points (the relaxations below call the
    density thousands of times; the harmonic series is too slow for that)."""

    def __init__(self, density, samples: int = 200_000):
        from scipy.spatial import cKDTree

        self.points = fibonacci_sphere(samples)
        self.values = np.asarray(density(self.points), dtype=np.float64)
        self._tree = cKDTree(self.points)

    def __call__(self, xyz: np.ndarray) -> np.ndarray:
        return self.values[self._tree.query(np.asarray(xyz, dtype=np.float64))[1]]


def fibonacci_sphere(n: int) -> np.ndarray:
    """``n`` nearly equal-area points on the unit sphere."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    ph = np.pi * (1 + 5**0.5) * k
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)


def icosahedral_points(level: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Unit vertices and outward-oriented faces of the subdivided icosahedron."""
    v, f = _icosahedron()
    for _ in range(level):
        v, f = _subdivide(v, f)
    return v, orient(v, f)


def inverted_faces(xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """[F] bool: faces whose normal (in their own vertex order) points into the sphere."""
    p0, p1, p2 = xyz[faces[:, 0]], xyz[faces[:, 1]], xyz[faces[:, 2]]
    return np.einsum("fi,fi->f", np.cross(p1 - p0, p2 - p0), p0 + p1 + p2) <= 0


def consistent_orientation(faces: np.ndarray) -> bool:
    """True when every edge is run through once in each direction: a closed, consistently oriented surface.

    This is what makes the sum over faces of ∫ da∧db vanish exactly (global circulation, ∫ J dA = 0)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = e[:, 0].astype(np.int64) * (int(faces.max()) + 1) + e[:, 1]
    rev = e[:, 1].astype(np.int64) * (int(faces.max()) + 1) + e[:, 0]
    return len(np.unique(key)) == len(key) and np.array_equal(np.sort(key), np.sort(rev))


def orient(xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Outward vertex order face by face: only for faces that are geometrically valid (a convex hull)."""
    f = faces.copy()
    p0, p1, p2 = xyz[f[:, 0]], xyz[f[:, 1]], xyz[f[:, 2]]
    flip = np.einsum("fi,fi->f", np.cross(p1 - p0, p2 - p0), p0 + p1 + p2) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    return f


def delaunay_sphere(xyz: np.ndarray) -> np.ndarray:
    """Delaunay triangulation of points on the unit sphere = the faces of their convex hull, oriented outward."""
    from scipy.spatial import ConvexHull

    faces = ConvexHull(xyz).simplices.astype(np.int64)
    if len(np.unique(faces)) != len(xyz) or len(faces) != 2 * len(xyz) - 4:
        raise ValueError("degenerate point set: the hull does not use every point once (χ ≠ 2)")
    return orient(xyz, faces)


def cvt_partition(density, start: np.ndarray | None = None, level: int = 4, iters: int = 200, samples: int = 200_000,
                  tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Centroidal Voronoi generators of density ``density`` and their Delaunay faces.

    Lloyd's iteration with the weight w has the stationary generator density ∝ w^(d/(d+2)) = w^(1/2) on a surface
    (Gersho), so the weight is ρ². Lloyd moves generators over long distances very slowly, so the iteration starts
    from points that already follow the density: ``start`` or, by default, the vertices of ``warp_partition``. It
    then only has to make the cells isotropic; the Delaunay triangulation changes the connectivity where needed."""
    from scipy.spatial import cKDTree

    tab = density if isinstance(density, TabulatedDensity) else TabulatedDensity(density, samples)
    x = warp_partition(tab, level=level)[0] if start is None else np.array(start, dtype=np.float64)
    q, w = tab.points, tab.values**2
    for _ in range(iters):
        idx = cKDTree(x).query(q)[1]
        c = np.stack([np.bincount(idx, weights=q[:, k] * w, minlength=len(x)) for k in range(3)], 1)
        empty = np.linalg.norm(c, axis=1) == 0
        c[empty] = x[empty]
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        move = float(np.abs(c - x).max())
        x = c
        if move < tol:
            break
    return x, delaunay_sphere(x)


def warp_partition(density, level: int = 4, iters: int = 4000, step: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """The icosahedral connectivity with its vertices moved towards edge lengths ∝ ρ^(-1/2) (spring relaxation)."""
    tab = density if isinstance(density, TabulatedDensity) else TabulatedDensity(density)
    x, faces = icosahedral_points(level)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    i, j = e[:, 0], e[:, 1]
    deg = np.bincount(e.ravel(), minlength=len(x))[:, None]
    for _ in range(iters):
        d = x[j] - x[i]
        ln = np.linalg.norm(d, axis=1)
        m = x[i] + x[j]
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        rest = tab(m) ** -0.5
        rest *= ln.sum() / rest.sum()
        f = ((ln - rest) / ln)[:, None] * d
        g = np.stack([np.bincount(i, weights=f[:, k], minlength=len(x)) - np.bincount(j, weights=f[:, k], minlength=len(x))
                      for k in range(3)], 1)
        x = x + step * g / deg * 2
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    folded = int(inverted_faces(x, faces).sum())
    if folded:  # re-orienting such faces one by one would hide the fold and break Σ_faces ∫ da∧db = 0
        raise ValueError(f"the density is too steep for {len(x)} vertices with fixed connectivity: {folded} faces folded "
                         "over (lower the contrast, or use cvt_partition, which re-connects the vertices)")
    return x, faces


def quality(mesh: SphereMesh, density=None) -> dict:
    """Shape and size statistics of a partition (lengths in km)."""
    f = mesh.faces
    e = mesh.edges
    ln = np.linalg.norm(mesh.xyz[e[:, 0]] - mesh.xyz[e[:, 1]], axis=1) / 1e3
    p = mesh.xyz[f]
    ang = []
    for a in range(3):
        u, v = p[:, (a + 1) % 3] - p[:, a], p[:, (a + 2) % 3] - p[:, a]
        ang.append(np.degrees(np.arccos(np.einsum("fi,fi->f", u, v) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1))))
    ang = np.stack(ang, 1)
    val = np.bincount(e.ravel(), minlength=mesh.n_vertices)
    # cotangent edge weights (Delaunay ⇔ every weight ≥ 0)
    K = np.zeros((mesh.n_vertices, mesh.n_vertices))
    for a, (b, c) in enumerate(((1, 2), (2, 0), (0, 1))):
        np.add.at(K, (f[:, b], f[:, c]), 0.5 * mesh.cot[:, a])
        np.add.at(K, (f[:, c], f[:, b]), 0.5 * mesh.cot[:, a])
    wts = K[e[:, 0], e[:, 1]]
    out = {
        "vertices": int(mesh.n_vertices), "faces": int(len(f)),
        "edge_km": [round(float(ln.min()), 1), round(float(ln.mean()), 1), round(float(ln.max()), 1)],
        "dual_area_max_over_min": round(float(mesh.mass.max() / mesh.mass.min()), 3),
        "angle_deg_min_max": [round(float(ang.min()), 1), round(float(ang.max()), 1)],
        "obtuse_faces": int((ang.max(1) > 90).sum()),
        "valence": {int(k): int((val == k).sum()) for k in np.unique(val)},
        "negative_edge_weights": int((wts < -1e-12).sum()),
        "consistent_orientation": bool(consistent_orientation(np.asarray(mesh.faces))),
    }
    if density is not None:
        rho = density(mesh.xyz / mesh.radius)
        prod = mesh.mass * rho
        out["equidistribution_cv"] = round(float(prod.std() / prod.mean()), 3)
        lr, la = np.log(rho), np.log(mesh.mass)
        out["log_area_vs_log_density_slope"] = round(float(np.polyfit(lr, la, 1)[0]), 3) if lr.std() > 1e-9 else None
    return out


def save_partition(path: str, xyz: np.ndarray, faces: np.ndarray, **meta):
    np.savez(path, xyz=xyz, faces=faces, **meta)


def load_partition(path: str, radius: float | None = None) -> SphereMesh:
    from ncore.manifold.mesh import EARTH_RADIUS

    z = np.load(path)
    if not consistent_orientation(z["faces"]) or inverted_faces(z["xyz"], z["faces"]).any():
        raise ValueError(f"{path}: not a consistently outward-oriented triangulation of the sphere")
    return SphereMesh.from_simplicial(z["xyz"].astype(np.float64), z["faces"].astype(np.int64), radius or EARTH_RADIUS)
