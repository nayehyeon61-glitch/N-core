"""Shallow-water tests of the Hodge-polynomial sandwich P∘Q⊥∘P, P = p(SKEW CURL/λ_max) (rotational part only).

(1) Rossby dispersion, time-integrated, 2 days (linear, H 1e7 m) for degrees 4..24.
(2) Advection: solid-body super-rotation u0 = 40 m/s + Y_n^m perturbation (linear BVE, H 1e7 m): exact
    ω = m[u0/a − 2(Ω + u0/a)/(n(n+1))] (Rossby–Haurwitz in a rotating background).
(3) Williamson TC6 (Rossby–Haurwitz wave 4, nonlinear, H ≈ 8 km), 10 days: energy, potential enstrophy, mass drift;
    phase speed of wave 4 vs the reference ≈ the analytic ν (Williamson et al. 1992).
(4) TC2 (steady geostrophic zonal flow, 5 days): l2 height error."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.dynamics.dual_sw import TriskSW, rk4, OMEGA, G

coef = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [1.366, 5.052, -9.361, 2.943]
which = sys.argv[2] if len(sys.argv) > 2 else "1234"

class HodgeSW(TriskSW):
    def __init__(self, mesh, coef, lmax, **kw):
        super().__init__(mesh, **kw)
        self.coef = list(coef); self.lmax = lmax
        self.Lr = (self.d.SKEW @ self.d.CURL).tocsr() / lmax
    def P(self, x):
        if not self.coef: return x
        out = self.coef[-1] * x                      # Horner: x + Σ c_k L^k x
        for c in reversed(self.coef[:-1]):
            out = c * x + self.Lr @ out
        return x + self.Lr @ out
    def tendency(self, y):
        h, u = y
        d = self.d
        he = d.CELL_TO_EDGE @ h
        F = he * u
        dh = -(d.DIV @ F)
        hv = d.CELL_TO_VERTEX @ h
        q = (d.CURL @ u + self.f_v) / hv
        qe = d.VERTEX_TO_EDGE @ q
        Fp = self.P(F)
        cor = self.P(0.5 * (qe * (self.Wt @ Fp) + self.Wt @ (qe * Fp)))
        K = d.KE @ (u * u)
        du = cor - d.GRAD @ (K + G * (h + self.b))
        return [dh, du]

mesh = SphereMesh.icosahedral(4)
lmax = 1.2076298532947846e-10
res = {}
models = {"trisk": HodgeSW(mesh, [], lmax), "hodge": HodgeSW(mesh, coef, lmax)}
d = models["trisk"].d; a = d.radius
latB = np.arcsin(np.clip(d.cB[:, 2] / np.linalg.norm(d.cB, axis=1), -1, 1)); lonB = np.arctan2(d.cB[:, 1], d.cB[:, 0])
xA = d.x / np.linalg.norm(d.x, axis=1)[:, None]
latA = np.arcsin(np.clip(xA[:, 2], -1, 1)); lonA = np.arctan2(xA[:, 1], xA[:, 0])
# edge unit normals/tangent: u_e = GRAD-direction component; build from a streamfunction with SKEW for nondivergent flows
def phase_run(model, psi_bg, n, mm, H0=1e7, dt=30.0, days=2.0, every=240):
    Y = sph_harm_y(n, mm, np.pi / 2 - latB, lonB)
    u = d.SKEW @ (psi_bg + 1e3 * Y.real)
    ubg = d.SKEW @ psi_bg
    # balanced-ish background height for the zonal flow: g h = −(a Ω u0 + u0²/2) sin²φ (TC2) on A
    y = [np.full(d.n_cells, H0) + model.hbg, u]
    w = d.area_tri; ts, ph = [], []
    nst = int(days * 86400 / dt)
    zbg = d.CURL @ ubg
    for k in range(nst + 1):
        if k % every == 0:
            z = d.CURL @ y[1] - zbg
            ts.append(k * dt); ph.append(np.angle((w * z * np.conj(Y)).sum()))
        if k < nst: y = rk4(model.tendency, y, dt)
    return -np.polyfit(np.array(ts), np.unwrap(np.array(ph)), 1)[0]

if "1" in which:
    for name, mdl in models.items():
        mdl.hbg = 0.0
        for n in (4, 8, 12, 16, 20, 24):
            mm = n // 2
            om = phase_run(mdl, np.zeros(len(latB)), n, mm)
            res[f"rossby_{name}_{n}"] = round(float(om / (-2 * OMEGA * mm / (n * (n + 1)))), 4)
        print("rossby", name, {k: v for k, v in res.items() if k.startswith(f"rossby_{name}")}, flush=True)
if "2" in which:
    u0 = 40.0
    for name, mdl in models.items():
        mdl.hbg = -(a * OMEGA * u0 + u0**2 / 2) * np.sin(latA) ** 2 / G
        psi_bg = -a * u0 * np.sin(latB)                       # u = −(1/a)∂ψ/∂φ = u0 cos φ
        for n in (4, 8, 12, 16, 20):
            mm = n // 2
            ex = mm * (u0 / a - 2 * (OMEGA + u0 / a) / (n * (n + 1)))
            om = phase_run(mdl, psi_bg, n, mm, dt=20.0, every=360)
            res[f"adv_{name}_{n}"] = round(float(om / ex), 4)
        print("advect", name, {k: v for k, v in res.items() if k.startswith(f"adv_{name}")}, flush=True)
json.dump(res, open("docs/results/hodge/swtest_%s.json" % which, "w"), indent=1)
