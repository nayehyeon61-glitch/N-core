"""The measure of discrete 1-forms on A's triangulation (level 4): lumped DEC star (dv/dc) vs the Whitney Gram matrix
M1 (∫ W_a·W_b over each flat triangle), on the circulations c_e = ∫_e u·dl of gradient (∇Y) and rotational (r̂ × ∇Y)
fields, per degree n, relative to the exact ∫|u|² dA = n(n+1)/a² ∫Y² dA. Also the 0-form measure (area_cell lumped vs
the P1 Gram) on Y itself."""
import sys, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.trisk import DualMesh
mesh = SphereMesh.icosahedral(4); d = DualMesh(mesh); a = d.radius
X = d.x * a; F = np.asarray(mesh.faces); V, E = len(X), d.n_edges
eid = {(min(i, j), max(i, j)): k for k, (i, j) in enumerate(zip(d.i1, d.i2))}
rows, cols, vals = [], [], []
r0, c0, v0 = [], [], []
for f in F:
    P = X[f]; e1, e2 = P[1] - P[0], P[2] - P[0]
    nrm = np.cross(e1, e2); A = 0.5 * np.linalg.norm(nrm); nh = nrm / (2 * A)
    # barycentric gradients: ∇λ_k = (n̂ × (P_{k+2} − P_{k+1})) / (2A)
    g = np.array([np.cross(nh, P[(k + 2) % 3] - P[(k + 1) % 3]) / (2 * A) for k in range(3)])
    Mll = A / 12 * (np.ones((3, 3)) + np.eye(3))       # ∫ λ_i λ_k
    for i in range(3):
        for j in range(3):
            r0.append(f[i]); c0.append(f[j]); v0.append(Mll[i, j])
    loc = []
    for (i, j) in ((0, 1), (1, 2), (2, 0)):
        gi, gj = f[i], f[j]
        k = eid[(min(gi, gj), max(gi, gj))]; s = 1.0 if (d.i1[k], d.i2[k]) == (gi, gj) else -1.0
        loc.append((i, j, k, s))
    for (i, j, k, s) in loc:
        for (p, q, l, t) in loc:
            # ∫ (λ_i∇λ_j − λ_j∇λ_i)·(λ_p∇λ_q − λ_q∇λ_p)
            v = (Mll[i, p] * g[j] @ g[q] - Mll[i, q] * g[j] @ g[p] - Mll[j, p] * g[i] @ g[q] + Mll[j, q] * g[i] @ g[p])
            rows.append(k); cols.append(l); vals.append(s * t * v)
M1 = sp.csr_matrix((vals, (rows, cols)), shape=(E, E))
M0 = sp.csr_matrix((v0, (r0, c0)), shape=(V, V))
xa = d.x; lat = np.arcsin(np.clip(xa[:, 2], -1, 1)); lon = np.arctan2(xa[:, 1], xa[:, 0])
# Gauss–Legendre points along each A edge (great-circle arc) for the rotational circulations
gl, gw = np.polynomial.legendre.leggauss(4)
def Yf(n, m, p):
    p = p / np.linalg.norm(p, axis=-1, keepdims=True)
    return sph_harm_y(n, m, np.arccos(np.clip(p[..., 2], -1, 1)), np.arctan2(p[..., 1], p[..., 0])).real
out = {}
for n in (1, 2, 4, 8, 12, 16, 20, 24, 30):
    m = n // 2
    Y = Yf(n, m, xa)
    cg = Y[d.i2] - Y[d.i1]
    # rotational: u = r̂ × ∇Y; circulation ∫ u·dl along the arc = ∫ (r̂ × ∇Y)·t ds
    cr = np.zeros(E)
    p1, p2 = xa[d.i1], xa[d.i2]
    ang = np.arccos(np.clip((p1 * p2).sum(1), -1, 1))
    for xg, wg in zip(gl, gw):
        s = 0.5 * (xg + 1)
        pt = (np.sin((1 - s) * ang)[:, None] * p1 + np.sin(s * ang)[:, None] * p2) / np.sin(ang)[:, None]
        tg = (-np.cos((1 - s) * ang)[:, None] * p1 + np.cos(s * ang)[:, None] * p2) / np.sin(ang)[:, None]  # d pt/d(s·ang)
        h = 1e-6
        # tangent gradient of Y at pt by central differences along t and r̂ × t
        e_t = tg / np.linalg.norm(tg, axis=1, keepdims=True); e_b = np.cross(pt, e_t)
        dYb = (Yf(n, m, pt + h * e_b) - Yf(n, m, pt - h * e_b)) / (2 * h) / a
        # (r̂ × ∇Y)·t = −∇Y·(r̂ × t) = −∂_b Y
        cr += 0.5 * wg * (-dYb) * ang * a
    exact = n * (n + 1) / a**2 * (a**2 * (1.0 if m == 0 else 0.5))   # ∫|∇Y|² dA, ∫(Re Y)² dA = a²/2 (m > 0)
    lump = lambda c: float((d.dv / d.dc * c * c).sum())
    whit = lambda c: float(c @ (M1 @ c))
    out[n] = {"grad_lumped": round(lump(cg) / exact, 5), "grad_whitney": round(whit(cg) / exact, 5),
              "rot_lumped": round(lump(cr) / exact, 5), "rot_whitney": round(whit(cr) / exact, 5),
              "Y_lumped": round(float((d.area_cell * Y * Y).sum() / (a**2 * (1.0 if m == 0 else 0.5))), 5), "Y_P1": round(float((Y @ (M0 @ Y)) / (a**2 * (1.0 if m == 0 else 0.5))), 5)}
    print(n, out[n], flush=True)
json.dump(out, open("docs/results/hodge/measure.json", "w"), indent=1)
