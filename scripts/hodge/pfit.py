"""Fit the Hodge polynomial p(L_r) that makes the sandwiched Coriolis P∘Q⊥∘P give the sphere's Rossby dispersion.

L_r = −SKEW∘CURL (rotational vector Laplacian on the rhombi, self-adjoint in area_edge, zero on gradients).
Per degree n (m = n//2 + 1 ≤ n): g_L(n) = Rayleigh(−CURL SKEW, Y_n)/(n(n+1)/a²), g_β(n) = β-term gain (instantaneous, linear).
Target p(λ_n)² g_β = g_L  →  p(λ_n) = sqrt(g_L/g_β). p(x) = 1 + Σ_k c_k x^k, x = λ/λ_max ∈ [0, 1]; constraints
1 ≤ p ≤ pmax on [0, 1]. Writes docs/results/hodge/pfit.json (coefficients in x, λ_max)."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.dynamics.dual_sw import TriskSW, OMEGA
level = int(sys.argv[1]) if len(sys.argv) > 1 else 4
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
pmax = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
nfit = int(sys.argv[4]) if len(sys.argv) > 4 else 30
m = TriskSW(SphereMesh.icosahedral(level)); d = m.d; a = d.radius
Lr = (d.SKEW @ d.CURL).tocsr()          # PSD: −SKEW CURL is the NSD rotational part of LAP
s = np.sqrt(d.area_edge)
Ls = sp.diags(s) @ Lr @ sp.diags(1 / s)
lmax = float(spl.eigsh(0.5 * (Ls + Ls.T), k=1, which="LA", tol=1e-6)[0][0])
lat = np.arcsin(np.clip(d.cB[:, 2] / np.linalg.norm(d.cB, axis=1), -1, 1)); lon = np.arctan2(d.cB[:, 1], d.cB[:, 0])
w = d.area_tri; H0 = 1e7
rows = []
for n in range(1, 41):
    mm = min(n, n // 2 + 1)
    Y = sph_harm_y(n, mm, np.pi / 2 - lat, lon)
    psi = Y.real; u = d.SKEW @ psi
    du = m.tendency([np.full(d.n_cells, H0), u])[1]
    zt, z = d.CURL @ du, d.CURL @ u
    gl = ((w * z * np.conj(Y)).sum() / (w * psi * np.conj(Y)).sum() / (-n * (n + 1) / a**2)).real
    ex_t = -(2 * OMEGA / a**2) * (-mm * Y.imag)
    gb = ((w * zt * np.conj(Y)).sum() / (w * ex_t * np.conj(Y)).sum()).real
    lam = abs(gl) * n * (n + 1) / a**2
    rows.append((n, lam / lmax, gl, gb))
rows = np.array(rows)
n_, x_, gl_, gb_ = rows.T
tgt = np.sqrt(gl_ / gb_)  # both negative in this sign convention
sel = n_ <= nfit
xs = np.linspace(0, 1, 201)
def p(c, x): return 1 + sum(ck * x ** (k + 1) for k, ck in enumerate(c))
def loss(c):
    r = (p(c, x_[sel]) - tgt[sel]) / tgt[sel]
    pv = p(c, xs)
    pen = (np.clip(1 - pv, 0, None) ** 2).sum() + (np.clip(pv - pmax, 0, None) ** 2).sum()
    return float((r**2).sum() + 1e3 * pen)
best = minimize(loss, np.zeros(K), method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-14})
c = best.x
pv = p(c, x_)
print("lambda_max", lmax, "x(n=30)", float(x_[n_ == 30][0]), "coeffs", np.round(c, 4), "p on [0,1] min/max", p(c, xs).min(), p(c, xs).max())
for i in range(0, 40, 3):
    print(int(n_[i]), "x %.3f gL %.4f gB %.4f target %.4f p %.4f -> omega ratio %.4f (was %.4f)" % (x_[i], gl_[i], gb_[i], tgt[i], pv[i], pv[i]**2 * gb_[i] / gl_[i], gb_[i] / gl_[i]))
json.dump({"level": level, "lambda_max": lmax, "coeffs": [float(v) for v in c], "pmax": pmax, "nfit": nfit,
           "table": rows.tolist()}, open(f"docs/results/hodge/pfit_l{level}_K{K}.json", "w"), indent=1)
