"""Nonlinear shallow-water checks of the Hodge polynomials: Williamson TC2 (5 d) and TC6 Rossby–Haurwitz wave 4 (days)."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from inst import HodgeSW
from ncore.manifold.mesh import SphereMesh
from ncore.dynamics.dual_sw import rk4, OMEGA, G
coef = json.loads(sys.argv[1]); coefB = json.loads(sys.argv[2]); days = float(sys.argv[3]) if len(sys.argv) > 3 else 10
level = int(__import__("os").environ.get("LEVEL", "4"))
m = HodgeSW(SphereMesh.icosahedral(level), coef, coefB); d = m.d; a = d.radius
tau_h = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
if tau_h:
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    LAP = (d.GRAD @ d.DIV - d.SKEW @ d.CURL).tocsr(); s_ = np.sqrt(d.area_edge); Ls = sp.diags(s_) @ LAP @ sp.diags(1 / s_)
    lw = float(spl.eigsh(-0.5 * (Ls + Ls.T), k=1, which='LA', tol=1e-6)[0][0]); m.nuh = 1.0 / (tau_h * 3600 * lw**2)
xA = d.x / np.linalg.norm(d.x, axis=1)[:, None]; latA = np.arcsin(np.clip(xA[:, 2], -1, 1)); lonA = np.arctan2(xA[:, 1], xA[:, 0])
latB = np.arcsin(np.clip(d.cB[:, 2] / np.linalg.norm(d.cB, axis=1), -1, 1)); lonB = np.arctan2(d.cB[:, 1], d.cB[:, 0])
out = {}
# TC2
u0 = 2 * np.pi * a / (12 * 86400); h0 = 2.94e4 / G
h = h0 - (a * OMEGA * u0 + u0**2 / 2) * np.sin(latA) ** 2 / G
y = [h.copy(), d.SKEW @ (a * u0 * np.sin(latB))]
dt = 600.0 / 2 ** (level - 4)
for k in range(int(5 * 86400 / dt)): y = rk4(m.tendency, y, dt)
out["tc2_l2"] = float(np.sqrt((d.area_cell * (y[0] - h) ** 2).sum() / (d.area_cell * h**2).sum()))
# TC6
w = K = 7.848e-6; R = 4; h0 = 8000.0
c = np.cos(latA)
A = w / 2 * (2 * OMEGA + w) * c**2 + 0.25 * K**2 * c ** (2 * R) * ((R + 1) * c**2 + (2 * R**2 - R - 2) - 2 * R**2 / c**2)
B = 2 * (OMEGA + w) * K / ((R + 1) * (R + 2)) * c**R * ((R**2 + 2 * R + 2) - (R + 1) ** 2 * c**2)
C = 0.25 * K**2 * c ** (2 * R) * ((R + 1) * c**2 - (R + 2))
h = h0 + a**2 / G * (A + B * np.cos(R * lonA) + C * np.cos(2 * R * lonA))
cb = np.cos(latB)
psi_std = -a**2 * w * np.sin(latB) + a**2 * K * cb**R * np.sin(latB) * np.cos(R * lonB)
y = [h, d.SKEW @ (-psi_std)]
E0, Z0, M0 = m.energy(y), m.potential_enstrophy(y), m.mass(y)
nu = (R * (3 + R) * w - 2 * OMEGA) / ((1 + R) * (2 + R))
band = (np.abs(latA) > np.radians(20)) & (np.abs(latA) < np.radians(60))
def phase(hh):
    z = (d.area_cell * band * (hh - hh[band].mean()) * np.exp(-1j * R * lonA)).sum()
    return np.angle(z)
p0 = phase(y[0]); traj = []
for k in range(1, int(days * 86400 / dt) + 1):
    y = rk4(m.tendency, y, dt)
    if not np.isfinite(y[1]).all(): out["tc6_blowup_day"] = k * dt / 86400; break
    if k % int(86400 / dt) == 0:
        traj.append(phase(y[0]))
ph = np.unwrap(np.array([p0] + traj)) / R
out["tc6_days"] = len(traj)
out["tc6_phase_speed_ratio"] = float(-np.polyfit(np.arange(len(ph)) * 86400.0, ph, 1)[0] / nu) if len(traj) > 2 else None
out["tc6_dE"] = m.energy(y) / E0 - 1; out["tc6_dZ"] = m.potential_enstrophy(y) / Z0 - 1; out["tc6_dM"] = m.mass(y) / M0 - 1
print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}), flush=True)
