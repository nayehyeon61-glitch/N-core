"""Rossby-wave dispersion of the TRiSK dual mesh (level 4) vs the sphere: ω = −2Ωm/(n(n+1)) (non-divergent limit).

Linear: tiny amplitude, mean depth 1e7 m (Lamb parameter ≈ 0), no viscosity. ψ = Re Y_n^m on B's vertices, u = SKEW ψ,
h' = 0. Phase of ⟨CURL u, Y_n^m⟩ (area_tri) sampled every 2 h over 2 days → ω_mesh. Also the 'Laplacian only' prediction
ω_lap = −2Ωm/(a² × Rayleigh quotient of −CURL SKEW on Y_n^m), to see whether the error is the Hodge or the β/W term."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.dynamics.dual_sw import TriskSW, rk4, OMEGA

level = int(sys.argv[1]) if len(sys.argv) > 1 else 4
modes = [(2, 1), (4, 2), (6, 3), (8, 4), (10, 5), (12, 6), (16, 8), (20, 10), (6, 6), (12, 12), (12, 2), (20, 4)]
H0, dt, days, every = 1e7, 30.0, 2.0, 240
m = TriskSW(SphereMesh.icosahedral(level))
d = m.d
a = d.radius
lat = np.arcsin(np.clip(d.cB[:, 2] / np.linalg.norm(d.cB, axis=1), -1, 1)); lon = np.arctan2(d.cB[:, 1], d.cB[:, 0])
out = {}
for n, mm in modes:
    Y = sph_harm_y(n, mm, np.pi / 2 - lat, lon)
    psi = 1e3 * Y.real                       # tiny: ζ ~ 1e3 n²/a² ≈ 1e-8 1/s
    u = d.SKEW @ psi
    y = [np.full(d.n_cells, H0), u]
    w = d.area_tri
    ts, ph = [], []
    nst = int(days * 86400 / dt)
    for k in range(nst + 1):
        if k % every == 0:
            z = d.CURL @ y[1]
            c = (w * z * np.conj(Y)).sum()
            ts.append(k * dt); ph.append(np.angle(c))
        if k < nst:
            y = rk4(m.tendency, y, dt)
    ph = np.unwrap(np.array(ph)); ts = np.array(ts)
    om = -np.polyfit(ts, ph, 1)[0]
    om_true = -2 * OMEGA * mm / (n * (n + 1))
    z0 = d.CURL @ (d.SKEW @ Y.real)
    rq = -(w * z0 * Y.real).sum() / (w * Y.real**2).sum() * a**2      # ≈ n(n+1)·(1+err)
    om_lap = -2 * OMEGA * mm / rq
    out[f"{n},{mm}"] = {"omega_ratio": round(float(om / om_true), 4), "lap_only_ratio": round(float(om_lap / om_true), 4),
                        "rayleigh_over_nn1": round(float(rq / (n * (n + 1))), 4)}
    print(n, mm, out[f"{n},{mm}"], flush=True)
json.dump(out, open(f"docs/results/hodge/rossby_l{level}.json", "w"), indent=1)
