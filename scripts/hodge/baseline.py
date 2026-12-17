"""Baseline: errors of the dual mesh's Laplacians on spherical harmonics, per degree (level 4)."""
import sys, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.trisk import DualMesh

mesh = SphereMesh.icosahedral(4)
d = DualMesh(mesh)
a = d.radius
def ylm(x, N):
    lat = np.arcsin(np.clip(x[:, 2], -1, 1)); lon = np.arctan2(x[:, 1], x[:, 0])
    out, deg = [], []
    for n in range(1, N + 1):
        for m in range(0, n + 1):
            y = sph_harm_y(n, m, np.pi / 2 - lat, lon)
            out.append(y.real); deg.append(n)
            if m > 0:
                out.append(y.imag); deg.append(n)
    return np.array(out).T, np.array(deg)
N = 30
YA, deg = ylm(d.x, N)          # on A's cells (vertices of the triangulation)
YB, degB = ylm(d.cB, N)        # on B's cells (triangle circumcentres)
LA = (d.DIV @ d.GRAD)
LB = -(d.CURL @ d.SKEW)        # rotational Laplacian on B's vertices: −CURL SKEW ψ = Δψ
lam = -deg * (deg + 1) / a**2
def err(L, Y, w):
    r = L @ Y - Y * lam[None]
    num = (w[:, None] * r**2).sum(0); den = (w[:, None] * (Y * lam[None]) ** 2).sum(0)
    return np.sqrt(num / den)
eA, eB = err(LA, YA, d.area_cell), err(LB, YB, d.area_tri)
# integral structure: quadrature exactness ∫ Y = 0 (n ≥ 1) with the cell areas, relative to ∫|Y|
qA = np.abs((d.area_cell[:, None] * YA).sum(0)) / (d.area_cell[:, None] * np.abs(YA)).sum(0)
qB = np.abs((d.area_tri[:, None] * YB).sum(0)) / (d.area_tri[:, None] * np.abs(YB)).sum(0)
# Dirichlet energy (variational): Σ dc dv (GRAD Y)² / 2 vs n(n+1)/a² Σ A Y²
G = d.GRAD @ YA
ray = ((d.dc * d.dv)[:, None] * G**2).sum(0) / 2 / ((d.area_cell[:, None] * YA**2).sum(0))
rayr = ray / (deg * (deg + 1) / a**2) * 2  # → 1 if exact (area_edge = dc dv / 2, Σ_e area_edge |∇Y|² over the sphere twice?)
out = {}
for n in (1, 2, 4, 8, 12, 16, 20, 24, 30):
    s = deg == n
    out[n] = {"lapA_rel": round(float(eA[s].mean()), 4), "lapA_max": round(float(eA[s].max()), 4),
              "lapB_rel": round(float(eB[s].mean()), 4), "quadA": float(qA[s].max()), "quadB": float(qB[s].max()),
              "dirichlet_ratio": round(float(rayr[s].mean()), 5)}
    print(n, out[n], flush=True)
json.dump(out, open("docs/results/hodge/baseline.json", "w"), indent=1)
