"""Instantaneous linear frequency σ_mesh/σ_sphere per degree for (a) Rossby at rest and (b) Rossby–Haurwitz in a 40 m/s
solid-body westerly, with the Hodge sandwich P (flux) and an optional PV sharpening P_B (q at B's vertices)."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.dynamics.dual_sw import TriskSW, OMEGA, G
LMAX = 1.2076298532947846e-10

class HodgeSW(TriskSW):
    def __init__(self, mesh, coef=(), coefB=(), lmax=LMAX, pv4=True, **kw):
        super().__init__(mesh, **kw)
        self.pv4 = pv4
        self.nuh = 0.0
        self.Lrot = (-(self.d.SKEW @ self.d.CURL)).tocsr(); self.Ldiv = (self.d.GRAD @ self.d.DIV).tocsr()
        self.dv2_6 = self.d.dv**2 / 6
        self.coef, self.coefB = list(coef), list(coefB)
        self.Lr = (self.d.SKEW @ self.d.CURL).tocsr() / lmax
        self.LB = (self.d.CURL @ self.d.SKEW).tocsr() / lmax
    @staticmethod
    def poly(L, coef, x):
        if not coef: return x
        out = coef[-1] * x
        for c in reversed(coef[:-1]):
            out = c * x + L @ out
        return x + L @ out
    def tendency(self, y):
        h, u = y
        d = self.d
        F = (d.CELL_TO_EDGE @ h) * u
        dh = -(d.DIV @ F)
        q = (d.CURL @ u + self.f_v) / (d.CELL_TO_VERTEX @ h)
        qs = self.poly(self.LB, self.coefB, q)
        qe = d.VERTEX_TO_EDGE @ qs
        if self.pv4:
            qe = qe + self.dv2_6 * (d.VERTEX_TO_EDGE @ (d.CURL @ (d.SKEW @ qs)))
        Fp = self.poly(self.Lr, self.coef, F)
        cor = self.poly(self.Lr, self.coef, 0.5 * (qe * (self.Wt @ Fp) + self.Wt @ (qe * Fp)))
        du = cor - d.GRAD @ (d.KE @ (u * u) + G * (h + self.b))
        if self.nuh:
            du = du - self.nuh * (0.5 * (self.Lrot @ (self.Lrot @ u)) + self.Ldiv @ (self.Ldiv @ u))
        return [dh, du]

def gains(model, ns=range(2, 31, 2), u0=40.0, H0=1e7):
    d = model.d; a = d.radius
    latB = np.arcsin(np.clip(d.cB[:, 2] / np.linalg.norm(d.cB, axis=1), -1, 1)); lonB = np.arctan2(d.cB[:, 1], d.cB[:, 0])
    xA = d.x / np.linalg.norm(d.x, axis=1)[:, None]; latA = np.arcsin(np.clip(xA[:, 2], -1, 1))
    w = d.area_tri; out = {}
    for case, U in (("rossby", 0.0), ("advect", u0)):
        psi_bg = a * U * np.sin(latB)                      # ζ = −Δψ in this SKEW convention → u = U cos φ
        h_bg = H0 - (a * OMEGA * U + U**2 / 2) * np.sin(latA) ** 2 / G
        ybg = [h_bg, d.SKEW @ psi_bg]
        tb = model.tendency(ybg)[1]
        for n in ns:
            mm = n // 2
            Y = sph_harm_y(n, mm, np.pi / 2 - latB, lonB)
            eps = 1e2
            up = d.SKEW @ (eps * Y.real)
            tp = model.tendency([h_bg, ybg[1] + up])[1] - tb
            zt, z = d.CURL @ tp, d.CURL @ up
            # ζ' = Re(A Y e^{−iσt}): ζ'_t = Re(−iσ A Y …) → σ = i⟨ζ'_t, Y⟩/⟨ζ', Y⟩
            sig = (1j * (w * zt * np.conj(Y)).sum() / (w * z * np.conj(Y)).sum()).real
            om0 = U / a
            ex = mm * (om0 - 2 * (OMEGA + om0) / (n * (n + 1)))
            out[(case, n)] = sig / ex
    return out

if __name__ == "__main__":
    coef = json.loads(sys.argv[1]) if len(sys.argv) > 1 else []
    coefB = json.loads(sys.argv[2]) if len(sys.argv) > 2 else []
    m = HodgeSW(SphereMesh.icosahedral(4), coef, coefB)
    g = gains(m)
    for case in ("rossby", "advect"):
        print(case, " ".join("%d:%.3f" % (n, v) for (c, n), v in g.items() if c == case), flush=True)
