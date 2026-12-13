"""감자's staggered second structure (a node on every edge, between the two faces): per-face interpolation with
vertex + edge-midpoint values (quadratic in the face plane) against vertices only (P1, stencil cubic) and against
the same nodes used as a finer P1 mesh (level 5). Fields: real spherical harmonics, error at the 5.625° grid points."""
import sys, json, numpy as np, torch
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.remap import LatLonRemap
from ncore.manifold.face_spectral import face_cubic_weights, real_sh
LAT = np.linspace(-90 + 2.8125, 90 - 2.8125, 32); LON = np.arange(64) * 5.625
la, lo = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij"); la, lo = la.ravel(), lo.ravel()
pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1); wg = np.cos(la)
NMAX = 24
def sh(xyz):
    lat = np.arcsin(np.clip(xyz[:, 2], -1, 1)); lon = np.arctan2(xyz[:, 1], xyz[:, 0])
    Y, _, _, deg, _ = real_sh(NMAX, np.pi / 2 - lat, lon); return Y, deg
m4 = SphereMesh.icosahedral(4); m5 = SphereMesh.icosahedral(5)
x4 = m4.xyz / m4.radius; x5 = m5.xyz / m5.radius; F = m4.faces
Yg, deg = sh(pts); Y4, _ = sh(x4); Y5, _ = sh(x5)
W_p1 = LatLonRemap(m4, LAT, LON, dtype=torch.float64).to_grid_T.T.numpy()
W_p1_5 = LatLonRemap(m5, LAT, LON, dtype=torch.float64).to_grid_T.T.numpy()
W_cub = face_cubic_weights(m4, pts, rings=2)
# quadratic per face from the two staggered structures: vertices (first) + edge midpoints (second)
p0, p1, p2 = x4[F[:, 0]], x4[F[:, 1]], x4[F[:, 2]]
nrm = np.cross(p1 - p0, p2 - p0); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); nrm *= np.sign((nrm * p0).sum(1))[:, None]
off = (nrm * p0).sum(1); cen = x4[F].mean(1)
def locate(q):
    for f in np.argsort(-(cen @ q))[:8]:
        r = q * (off[f] / (q @ nrm[f])); T = np.stack([p1[f] - p0[f], p2[f] - p0[f]], 0)
        st = np.linalg.solve(T @ T.T, T @ (r - p0[f])); L = np.array([1 - st.sum(), st[0], st[1]])
        if (L >= -1e-10).all(): return f, L
    raise RuntimeError
edge_id = {}; mids = []
def mid(i, j):
    k = (min(i, j), max(i, j))
    if k not in edge_id:
        v = x4[i] + x4[j]; edge_id[k] = len(mids); mids.append(v / np.linalg.norm(v))
    return edge_id[k]
rows = []
for q in pts:
    f, L = locate(q); a, b, c = (int(v) for v in F[f])
    rows.append((a, b, c, mid(a, b), mid(b, c), mid(c, a), L))
xm = np.array(mids); Ym, _ = sh(xm)
V, E = len(x4), len(xm)
W_q = np.zeros((len(pts), V + E))
for k, (a, b, c, ab, bc, ca, L) in enumerate(rows):
    W_q[k, [a, b, c]] += L * (2 * L - 1)
    W_q[k, V + ab] += 4 * L[0] * L[1]; W_q[k, V + bc] += 4 * L[1] * L[2]; W_q[k, V + ca] += 4 * L[2] * L[0]
Y4m = np.concatenate([Y4, Ym], 0)
res = {"nodes": {"level4_vertices": V, "edges_second_structure": E, "level5_vertices": len(x5)}, "by_degree": {}}
def err(Wm, Yn, n):
    s = deg == n; d = Wm @ Yn[:, s] - Yg[:, s]
    return float(np.sqrt((wg[:, None] * d**2).sum() / (wg[:, None] * Yg[:, s]**2).sum()))
for n in (4, 8, 12, 16, 20, 24):
    res["by_degree"][n] = {"p1_level4": err(W_p1, Y4, n), "cubic_stencil_level4": err(W_cub, Y4, n),
                           "two_structures_quadratic": err(W_q, Y4m, n), "p1_level5_same_nodes": err(W_p1_5, Y5, n)}
    r = res["by_degree"][n]
    print(f"n{n:2d}  P1(L4) {r['p1_level4']:.4f}  cubic-stencil(L4) {r['cubic_stencil_level4']:.4f}  two-structures P2 {r['two_structures_quadratic']:.4f}  P1(L5, same nodes) {r['p1_level5_same_nodes']:.4f}")
print(res["nodes"], "max |weight row sum − 1|", float(np.abs(W_q.sum(1) - 1).max()))
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "staggered_interp.json", "w"), indent=1)
