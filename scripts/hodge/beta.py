"""Split the Rossby frequency error: ω_mesh/ω_true = (β-term gain)/(Laplacian gain), instantaneous, linear, per (n, m)."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.dynamics.dual_sw import TriskSW, OMEGA
m = TriskSW(SphereMesh.icosahedral(4)); d = m.d; a = d.radius
lat = np.arcsin(np.clip(d.cB[:, 2] / np.linalg.norm(d.cB, axis=1), -1, 1)); lon = np.arctan2(d.cB[:, 1], d.cB[:, 0])
H0 = 1e7; w = d.area_tri
for n, mm in [(2, 1), (6, 3), (8, 4), (12, 6), (16, 8), (20, 10), (24, 12), (30, 15)]:
    Y = sph_harm_y(n, mm, np.pi / 2 - lat, lon)
    psi = Y.real; u = d.SKEW @ psi
    y = [np.full(d.n_cells, H0), u]
    du = m.tendency(y)[1]
    zt = d.CURL @ du                      # vorticity tendency (GRAD terms drop: CURL GRAD = 0)
    z = d.CURL @ u
    # exact: ζ = −n(n+1)/a² ψ ; ζ_t = −(2Ω/a²) ∂ψ/∂λ (= −β v), ∂/∂λ of Re Y = Re(i m Y) = −m Im Y
    lap = (w * z * np.conj(Y)).sum() / (w * psi * np.conj(Y)).sum() / (-n * (n + 1) / a**2)
    ex_t = -(2 * OMEGA / a**2) * (-mm * Y.imag)
    beta = (w * zt * np.conj(Y)).sum() / (w * ex_t * np.conj(Y)).sum()
    print(n, mm, "lap gain", np.round(lap, 4), "beta gain", np.round(beta, 4), "omega ratio", np.round(beta / lap, 4), flush=True)
