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

A scalar density fixes only the *size* of a cell. A metric tensor M(x) = ρ(x) Â(x) (Â symmetric, positive, tangent,
det Â = 1) also fixes its *shape*: the partition is uniform when every edge has the same length in M, so edges are
shorter along the direction in which Â is large (design.md §30).

* ``embedding_metric``: the metric a virtual further dimension gives. Lifting the sphere to (x, α₁φ₁(x), α₂φ₂(x), …)
  with fields φ_k (terrain height, a temperature, …) induces g = P + Σ α_k² ∇φ_k ⊗ ∇φ_k (P the tangent projector):
  distances grow across the gradients of φ_k, and the area element √det g is the density.
* ``ShapeField``: Â as a table, from vertex tensors (an embedding metric, or the structure tensor ⟨∇D ⊗ ∇D⟩ of an
  error field D).
* ``metric_partition``: a spring relaxation towards equal edge lengths in M, with edge flips where the connectivity
  has to change.
* ``delaunay_flips``: Lawson's edge flips, on the sphere (restores a positive cotangent Hodge star after vertices
  were moved) or in a metric Â (Delaunay in that metric: the dual of the anisotropic Voronoi diagram).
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

    @classmethod
    def from_values(cls, points: np.ndarray, values: np.ndarray) -> "TabulatedDensity":
        """A table given directly: ``values`` > 0 at unit vectors ``points`` (nearly equal-area); area mean set to 1."""
        from scipy.spatial import cKDTree

        self = cls.__new__(cls)
        self.points = np.asarray(points, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64) / float(np.mean(values))
        self._tree = cKDTree(self.points)
        return self

    def __call__(self, xyz: np.ndarray) -> np.ndarray:
        return self.values[self._tree.query(np.asarray(xyz, dtype=np.float64))[1]]


def tangent_frame(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal tangent vectors at unit vectors ``xyz`` [N, 3] (any frame: no pole is special)."""
    q = np.asarray(xyz, dtype=np.float64)
    axis = np.eye(3)[np.abs(q).argmin(1)]
    e1 = axis - (axis * q).sum(1, keepdims=True) * q
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(q, e1)


def vertex_gradients(xyz: np.ndarray, faces: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Tangent gradient [V, 3] (per radian, unit sphere) of a vertex field: area-weighted mean of the face gradients."""
    m = SphereMesh.from_simplicial(np.asarray(xyz, dtype=np.float64), np.asarray(faces), 1.0)
    gf = np.einsum("fa,fai->fi", np.asarray(phi, dtype=np.float64)[m.faces], m.grad_basis) * m.area[:, None]
    g = np.zeros((m.n_vertices, 3))
    np.add.at(g, m.faces.ravel(), np.repeat(gf, 3, axis=0))
    g /= (3 * m.mass)[:, None]
    q = m.xyz
    return g - (g * q).sum(1, keepdims=True) * q


def embedding_metric(xyz: np.ndarray, faces: np.ndarray, fields, alphas) -> np.ndarray:
    """g = P + Σ_k α_k² ∇φ_k ⊗ ∇φ_k [V, 3, 3]: the metric induced on the sphere by the lift x ↦ (x, α_k φ_k(x)).

    The virtual coordinates z_k = α_k φ_k make two points far apart when φ_k differs between them, so a partition
    that is uniform on the lifted surface is fine across the gradients of φ_k (and only there: the eigenvalue of g
    along a contour of φ stays 1). √det g = √(1 + Σ α²|∇φ|² + …) is the vertex density of that partition."""
    q = np.asarray(xyz, dtype=np.float64)
    g = np.eye(3)[None] - q[:, :, None] * q[:, None, :]
    for phi, al in zip(fields, alphas):
        d = al * vertex_gradients(q, faces, phi)
        g = g + d[:, :, None] * d[:, None, :]
    return g


def _unit_shape(G: np.ndarray, q: np.ndarray, cap: float | None):
    """Tangent part of symmetric tensors ``G`` [N, 3, 3] at unit vectors ``q`` → (Â with det 1 and length ratio ≤
    cap, √det of the uncapped tensor, the capped length ratio)."""
    e1, e2 = tangent_frame(q)
    a = np.einsum("ni,nij,nj->n", e1, G, e1)
    b = np.einsum("ni,nij,nj->n", e1, G, e2)
    c = np.einsum("ni,nij,nj->n", e2, G, e2)
    tr, det = a + c, a * c - b * b
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1 = np.maximum(tr / 2 + disc, 1e-300)
    l2 = np.maximum(tr / 2 - disc, 1e-12 * l1)
    l2c = l2 if cap is None else np.maximum(l2, l1 / cap**2)
    th = 0.5 * np.arctan2(2 * b, a - c)
    v1 = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    v2 = -np.sin(th)[:, None] * e1 + np.cos(th)[:, None] * e2
    s = np.sqrt(l1 * l2c)
    A = (l1 / s)[:, None, None] * v1[:, :, None] * v1[:, None, :] + (l2c / s)[:, None, None] * v2[:, :, None] * v2[:, None, :]
    return A, np.sqrt(l1 * l2), np.sqrt(l1 / l2c)


class ShapeField:
    """Â(x): unit-determinant tangent tensors on the unit sphere, the direction part of a metric M = ρ Â.

    An edge with unit direction d has the metric length ℓ √(ρ dᵀ Â d): the partition is finer along the eigenvector
    of the larger eigenvalue. ``ratio`` is the ratio of the two edge lengths that Â asks for (1 = isotropic)."""

    def __init__(self, points: np.ndarray, tensors: np.ndarray, ratio: np.ndarray, area: np.ndarray | None = None):
        from scipy.spatial import cKDTree

        self.points, self.tensors, self.ratio = points, tensors, ratio
        self.area = area               # √det of the tensors the field was made from (the density of an embedding)
        self._tree = cKDTree(points)

    def __call__(self, xyz: np.ndarray) -> np.ndarray:
        return self.tensors[self._tree.query(np.asarray(xyz, dtype=np.float64))[1]]

    def ratio_at(self, xyz: np.ndarray) -> np.ndarray:
        return self.ratio[self._tree.query(np.asarray(xyz, dtype=np.float64))[1]]

    @classmethod
    def fit(cls, xyz: np.ndarray, G: np.ndarray, weights: np.ndarray, lmax: int = 8, cap: float | None = 1.5,
            samples: int = 200_000, by_trace: bool = False) -> "ShapeField":
        """From tensors ``G`` [V, 3, 3] at unit vectors ``xyz``: each Cartesian component is smoothed by a harmonic
        series of degree ≤ ``lmax`` (a tangent tensor field is smooth in these components, not in east/north ones),
        evaluated on ``samples`` points, projected on the tangent plane and scaled to det 1.

        ``cap`` bounds the length ratio; an equilateral triangle stretched by less than √3 has no obtuse angle
        whatever its orientation, so 1.5 keeps the cotangent Hodge star of the round metric positive.
        ``by_trace`` divides each tensor by its trace first (for a structure tensor, whose size belongs to ρ)."""
        G = np.asarray(G, dtype=np.float64)
        if by_trace:
            G = G / np.maximum(np.trace(G, axis1=1, axis2=2), 1e-300)[:, None, None]
        Y = real_sph_harm(np.asarray(xyz, dtype=np.float64), lmax)
        sw = np.sqrt(weights / weights.sum())
        comp = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        coef = np.linalg.lstsq(Y * sw[:, None], np.stack([G[:, i, j] for i, j in comp], 1) * sw[:, None], rcond=None)[0]
        q = fibonacci_sphere(samples)
        vals = np.concatenate([real_sph_harm(q[i:i + 20000], lmax) @ coef for i in range(0, samples, 20000)])
        Gs = np.zeros((samples, 3, 3))
        for k, (i, j) in enumerate(comp):
            Gs[:, i, j] = Gs[:, j, i] = vals[:, k]
        A, area, ratio = _unit_shape(Gs, q, cap)
        return cls(q, A, ratio, area)

    @classmethod
    def isotropic(cls, samples: int = 20_000) -> "ShapeField":
        q = fibonacci_sphere(samples)
        return cls(q, np.eye(3)[None] - q[:, :, None] * q[:, None, :], np.ones(samples), np.ones(samples))

    def density(self) -> TabulatedDensity:
        """The vertex density of the partition that is uniform in the (uncapped) tensors the field was fitted to."""
        return TabulatedDensity.from_values(self.points, self.area)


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


def metric_partition(density, shape: ShapeField, start: np.ndarray, faces: np.ndarray, iters: int = 3000,
                     step: float = 0.15, flips: str = "metric", flip_every: int = 20, margin: float = 0.02,
                     push: float = 1.1, settle: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a partition that is uniform in the metric M = ρ Â: every edge the same length in M.

    Locally the M-uniform triangulation is the regular one stretched by Â^(-1/2), so it has the *same* connectivity
    and the vertices only have to move: a spring relaxation as in ``warp_partition`` with the rest length of an
    edge of unit direction d set to (ρ dᵀ Â d)^(-1/2). (Lloyd's iteration cannot do this from a regular start: a
    regular lattice is centroidal in every constant metric, so it stays where it is.)

    Globally this is not enough. Stretching every cell east–west along a whole latitude circle needs fewer cells
    around it, and in general M is not isometric to the round sphere: the connectivity has to change, by pairs of
    5- and 7-valent vertices (dislocations) that remove or add a row. With ``flips`` = "metric" the first part of
    the iteration lets the vertices slip (bars that only push, Persson & Strang, rest lengths times ``push``) and
    flips edges every ``flip_every`` steps until the triangulation is Delaunay in Â (``margin`` keeps an edge from
    flipping back and forth); the last ``settle`` share of the steps is the spring relaxation at the connectivity
    reached. "none" keeps the connectivity of ``faces`` throughout: only the part of M that it can hold appears."""
    if flips not in ("metric", "none"):
        raise ValueError(f"flips must be 'metric' or 'none', not {flips!r}")
    tab = density if isinstance(density, TabulatedDensity) else TabulatedDensity(density)
    x, faces = np.array(start, dtype=np.float64), np.array(faces, dtype=np.int64)

    def edges_of(fc):
        e = np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        return e[:, 0], e[:, 1], np.bincount(e.ravel(), minlength=len(x))[:, None]

    i, j, deg = edges_of(faces)
    for it in range(iters):
        d = x[j] - x[i]
        ln = np.linalg.norm(d, axis=1)
        m = x[i] + x[j]
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        dh = d / ln[:, None]
        rest = (tab(m) * np.einsum("ni,nij,nj->n", dh, shape(m), dh)) ** -0.5
        rest *= ln.sum() / rest.sum()
        slip = flips == "metric" and it < (1 - settle) * iters
        if slip:                   # bars that only push: the vertices can slip past each other
            f = (np.minimum(ln - push * rest, 0) / ln)[:, None] * d
        else:
            f = ((ln - rest) / ln)[:, None] * d
        g = np.stack([np.bincount(i, weights=f[:, k], minlength=len(x)) - np.bincount(j, weights=f[:, k], minlength=len(x))
                      for k in range(3)], 1)
        x = x + step * g / deg * 2
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        if slip and (it + 1) % flip_every == 0:
            faces, n = delaunay_flips(x, faces, shape, eps=margin)
            if n:
                i, j, deg = edges_of(faces)
    folded = int(inverted_faces(x, faces).sum())
    if folded:
        raise ValueError(f"the metric is too steep for {len(x)} vertices: {folded} faces folded over")
    return x, faces


def edge_table(faces: np.ndarray):
    """For every edge once: its end points a < b, the vertices c (face (a, b, c)) and d (face (b, a, d)) opposite to
    it, and the two faces."""
    n = int(faces.max()) + 1
    ha, hb, hc = faces.ravel(), faces[:, [1, 2, 0]].ravel(), faces[:, [2, 0, 1]].ravel()
    hf = np.repeat(np.arange(len(faces)), 3)
    key = ha.astype(np.int64) * n + hb
    order = np.argsort(key)
    twin = order[np.searchsorted(key[order], hb.astype(np.int64) * n + ha)]
    sel = ha < hb
    return ha[sel], hb[sel], hc[sel], hc[twin[sel]], hf[sel], hf[twin[sel]]


def edge_weights(xyz: np.ndarray, faces: np.ndarray, shape: ShapeField | None = None):
    """cot(angle at c) + cot(angle at d) of every edge (a, b): ≥ 0 for all edges ⇔ the triangulation is Delaunay.

    Without ``shape`` these are (twice) the cotangent weights of the Hodge star; with it the angles are measured in
    Â at the midpoint of the edge."""
    a, b, c, d, f1, f2 = edge_table(faces)
    x = xyz
    if shape is None:
        dot = lambda u, v: np.einsum("ni,ni->n", u, v)
    else:
        m = x[a] + x[b]
        A = shape(m / np.linalg.norm(m, axis=1, keepdims=True))
        dot = lambda u, v: np.einsum("ni,nij,nj->n", u, A, v)

    def cot(o):
        u, v = x[a] - x[o], x[b] - x[o]
        uv = dot(u, v)
        return uv / np.sqrt(np.maximum(dot(u, u) * dot(v, v) - uv * uv, 1e-300))

    return cot(c) + cot(d), (a, b, c, d, f1, f2)


def delaunay_flips(xyz: np.ndarray, faces: np.ndarray, shape: ShapeField | None = None, max_passes: int = 200,
                   eps: float = 1e-9) -> tuple[np.ndarray, int]:
    """Lawson's algorithm: flip every edge whose two opposite angles sum to more than π, until none is left.

    Any two triangulations of the same points are connected by edge flips, and each flip of such an edge raises the
    smallest angle of the pair, so this ends at the Delaunay triangulation (of the round sphere, or of the metric Â
    when ``shape`` is given). The vertices stay where they are: only the connectivity, i.e. which 1-forms and which
    dual cells exist, changes. ``faces`` must be a valid triangulation (no face folded over): a flip re-connects, it
    cannot unfold. Returns the faces (outward) and the number of flips."""
    faces = np.array(faces, dtype=np.int64)
    n, total = len(xyz), 0
    for _ in range(max_passes):
        wgt, (a, b, c, d, f1, f2) = edge_weights(xyz, faces, shape)
        bad = np.nonzero(wgt < -eps)[0]
        if not len(bad):
            break
        bad = bad[np.argsort(wgt[bad])]
        val = np.bincount(faces.ravel(), minlength=n)
        have = set((a.astype(np.int64) * n + b).tolist())
        used, done = set(), 0
        for e in bad:
            ia, ib, ic, id_, fa, fb = int(a[e]), int(b[e]), int(c[e]), int(d[e]), int(f1[e]), int(f2[e])
            if fa in used or fb in used or val[ia] <= 3 or val[ib] <= 3:
                continue
            if min(ic, id_) * n + max(ic, id_) in have:
                continue
            new = np.array([[ia, id_, ic], [id_, ib, ic]])
            if inverted_faces(xyz, new).any():      # the two triangles do not form a convex quadrilateral
                continue
            faces[fa], faces[fb] = new
            used.update((fa, fb))
            val[[ia, ib]] -= 1
            val[[ic, id_]] += 1
            have.discard(ia * n + ib)
            have.add(min(ic, id_) * n + max(ic, id_))
            done += 1
        total += done
        if not done:
            break
    return faces, total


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


def quality(mesh: SphereMesh, density=None, shape: ShapeField | None = None) -> dict:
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
    if shape is not None:
        # an M-uniform partition has every edge of the same length in M = ρ Â: spread of that length with and
        # without the direction part, and how far the edges follow the direction Â asks for
        u = mesh.xyz / mesh.radius
        m = u[e[:, 0]] + u[e[:, 1]]
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        dvec = u[e[:, 1]] - u[e[:, 0]]
        rho = density(m) if density is not None else np.ones(len(e))
        iso = np.sqrt(rho * np.einsum("ni,ni->n", dvec, dvec))
        met = np.sqrt(rho * np.einsum("ni,nij,nj->n", dvec, shape(m), dvec))
        out["metric_edge_cv"] = {"isotropic": round(float(iso.std() / iso.mean()), 4), "metric": round(float(met.std() / met.mean()), 4)}
        out["shape_ratio_mean_max"] = [round(float(shape.ratio.mean()), 3), round(float(shape.ratio.max()), 3)]
        out["metric_negative_edge_weights"] = int((edge_weights(u, np.asarray(f), shape)[0] < -1e-9).sum())
    return out


def save_partition(path: str, xyz: np.ndarray, faces: np.ndarray, **meta):
    np.savez(path, xyz=xyz, faces=faces, **meta)


def load_partition(path: str, radius: float | None = None) -> SphereMesh:
    from ncore.manifold.mesh import EARTH_RADIUS

    z = np.load(path)
    if not consistent_orientation(z["faces"]) or inverted_faces(z["xyz"], z["faces"]).any():
        raise ValueError(f"{path}: not a consistently outward-oriented triangulation of the sphere")
    return SphereMesh.from_simplicial(z["xyz"].astype(np.float64), z["faces"].astype(np.int64), radius or EARTH_RADIUS)


def centred_partition(level: int = 4, iters: int = 400, start: np.ndarray | None = None,
                      tol: float = 1e-14) -> tuple[np.ndarray, np.ndarray, dict]:
    """The icosahedral connectivity with the vertices moved so that every edge of the triangulation A and the edge of
    the circumcentric dual B that crosses it bisect each other (Heikes & Randall 1995; design.md §46).

    On the bisected icosahedron the A edge crosses its B edge at the A edge's midpoint (B is the perpendicular
    bisector), but not at the B edge's midpoint: the offset is up to 9.7 % of the B edge at every level, and the TRiSK
    divergence, kinetic energy and Coriolis reconstruction lose consistency there (§44.1; Peixoto 2016). Minimises
    Σ_e |m_A − m_B|² / |c₁ − c₂|² (m_A, m_B the midpoints of the A edge and of its B edge c₁c₂) over the vertex
    positions with L-BFGS; the 12 vertices of the icosahedron stay fixed (they are fixed points of its symmetry group,
    which the objective shares, so the optimum keeps the mesh's symmetry up to round-off)."""
    import torch

    if start is None:
        v, f = icosahedral_points(level)
    else:
        v, f = np.asarray(start, dtype=np.float64), icosahedral_points(level)[1]
    a, b, c, d, f1, f2 = edge_table(f)
    F = torch.as_tensor(f, dtype=torch.long)
    A_, B_ = torch.as_tensor(a), torch.as_tensor(b)
    F1, F2 = torch.as_tensor(f1), torch.as_tensor(f2)
    y = torch.tensor(v, dtype=torch.float64, requires_grad=True)
    free = torch.ones(len(v), 1, dtype=torch.float64)
    free[:12] = 0.0  # _icosahedron's 12 vertices come first in the subdivision

    def parts(yv):
        x = yv / yv.norm(dim=1, keepdim=True)
        p0, p1, p2 = x[F[:, 0]], x[F[:, 1]], x[F[:, 2]]
        n = torch.linalg.cross(p1 - p0, p2 - p0, dim=1)
        cc = n / n.norm(dim=1, keepdim=True)
        mA = x[A_] + x[B_]
        mA = mA / mA.norm(dim=1, keepdim=True)
        mB = cc[F1] + cc[F2]
        mB = mB / mB.norm(dim=1, keepdim=True)
        dv2 = ((cc[F1] - cc[F2]) ** 2).sum(1)
        return x, ((mA - mB) ** 2).sum(1) / dv2

    def offset_stats(yv):
        with torch.no_grad():
            r = parts(yv)[1].sqrt()
        return float(r.mean()), float(r.max())

    before = offset_stats(y)
    opt = torch.optim.LBFGS([y], lr=1.0, max_iter=iters, tolerance_change=tol, tolerance_grad=1e-12,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = parts(y)[1].mean()
        loss.backward()
        y.grad.mul_(free)
        return loss

    opt.step(closure)
    after = offset_stats(y)
    x = (y / y.norm(dim=1, keepdim=True)).detach().numpy()
    faces = orient(x, f)
    if not consistent_orientation(faces) or inverted_faces(x, faces).any():
        raise ValueError("the optimised mesh folded")
    info = {"offset_over_dv_mean_before": before[0], "offset_over_dv_max_before": before[1],
            "offset_over_dv_mean": after[0], "offset_over_dv_max": after[1],
            "moved_max_over_dc": float(np.linalg.norm(x - v, axis=1).max() / np.mean(np.linalg.norm(v[a] - v[b], axis=1)))}
    return x, faces, info
