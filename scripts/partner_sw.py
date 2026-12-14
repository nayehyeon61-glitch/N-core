"""Complex partners of the two manifolds (design.md §39): one-layer test against the ∇⁴ sink.

The 500 hPa analysis (as in scripts/dual_sw.py era5) runs 10 days on level 4 with TRiSK and one of

    own        ∇⁴ with ν = 1/(τ λ_max²), τ = 3 h (the §37 run)
    markov     partners A*, B* with γ = 1/(10 min), Ω = 0, κ² = νγ: should reproduce ``own``
    memory     γ = 1/(6 h), Ω = 0: what the ∇⁴ took comes back after hours (memory2, memory24: 2 h, 24 h)
    complex    γ = 1/(6 h), Ω = |f|: the partner's phase turns at the local inertial frequency
    complexs   as complex with κ² = ν(γ² + Ω²)/γ (the same damping of steady motions as ∇⁴)
    quaternion as complex with the A* ↔ B* j-rotation f W through the conjugate
    weak       control for complex: no memory (as markov), with complex's damping of steady motions νγ²/(γ² + f²)

and saves the vorticity (harmonics n ≤ 40) every day, the energy of the wind and height, of the partners and the true
loss (2γ Σ A H |c|², time-integrated), against the level-6 references of §37 (docs/results/dualsw/{jan,jul}).

    python scripts/partner_sw.py OUTDIR DATE VARIANT [VARIANT …]
    python scripts/partner_sw.py OUTDIR compare RUN.json … REF_L6.json …
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.dynamics.dual_sw import TriskPartnerSW, TriskSW, rk4  # noqa: E402
from ncore.manifold.mesh import SphereMesh  # noqa: E402
from scripts.dual_sw import DT, A, Projector, analysis_coefficients, compare, gauss_on_arcs, scalar_at, wind_at  # noqa: E402

HOUR = 3600.0
VARIANTS = {
    "own": None,
    "markov": dict(gamma=1 / 600.0, omega=0.0),
    "memory": dict(gamma=1 / (6 * HOUR), omega=0.0),
    "memory2": dict(gamma=1 / (2 * HOUR), omega=0.0),
    "memory24": dict(gamma=1 / (24 * HOUR), omega=0.0),
    "complex": dict(gamma=1 / (6 * HOUR), omega="f"),
    "complexs": dict(gamma=1 / (6 * HOUR), omega="f", match="steady"),
    "quaternion": dict(gamma=1 / (6 * HOUR), omega="f", quaternion=True),
    # control for complex: memory-less (as markov) with the steady damping of complex, ν γ₆²/(γ₆² + f²) per edge
    "weak": dict(gamma=1 / 600.0, omega=0.0),
}


def run(date, variant, level=4, days=10, tau_h=3.0):
    coef = analysis_coefficients(date)
    mesh = SphereMesh.icosahedral(level, radius=A)
    dt, spd = DT[level], int(round(86400 / DT[level]))
    t0 = time.time()
    kw = VARIANTS[variant]
    m = TriskSW(mesh) if kw is None else TriskPartnerSW(mesh, **kw)
    d = m.d
    pts, w = gauss_on_arcs(d.x[d.i1], d.x[d.i2])
    vel = wind_at(coef, pts.reshape(-1, 3)).reshape(pts.shape)
    tan = np.cross(np.cross(d.x[d.i1], d.x[d.i2])[:, None, :], pts)
    tan /= np.linalg.norm(tan, axis=-1, keepdims=True)
    h0, u0 = scalar_at(coef, d.x), (np.einsum("eni,eni->en", vel, tan) * w).sum(1)
    lam = m.lambda_max()
    nu = 1.0 / (tau_h * HOUR * lam ** 2)
    if kw is None:
        m.nu4 = nu
        y = [h0, u0]
    else:
        m.H = float(np.mean(h0))
        m.set_nu(nu)
        if variant == "weak":
            g6 = 1 / (6 * HOUR)
            m.kappa = m.kappa * np.sqrt(g6 * g6 / (g6 * g6 + m.f_e ** 2))
        y = m.initial(h0, u0)
    pz = Projector(d.cB, d.area_tri)
    part = (lambda y: m.partner_energy(y)) if kw is not None else (lambda y: (0.0, 0.0))  # noqa: E731
    rows = {"zeta": [pz(d.CURL @ y[1]).tolist()], "energy": [m.energy(y)], "partner": [part(y)], "lost": [0.0],
            "enstrophy": [m.potential_enstrophy(y)], "mass": [m.mass(y)]}
    lost = 0.0
    for k in range(days):
        for _ in range(spd):
            if kw is not None:
                e0 = sum(m.partner_energy(y))
            y = rk4(m.tendency, y, dt)
            if kw is not None:
                lost += dt * m.gamma * (e0 + sum(m.partner_energy(y)))  # trapezoid of 2γE*
        rows["zeta"].append(pz(d.CURL @ y[1]).tolist())
        rows["partner"].append(part(y))
        rows["lost"].append(lost)
        for key, f in (("energy", m.energy), ("enstrophy", m.potential_enstrophy), ("mass", m.mass)):
            rows[key].append(f(y))
        tot = rows["energy"][-1] + sum(rows["partner"][-1]) + lost
        print(f"  {variant} {date} day {k + 1}: wind+height {rows['energy'][-1] / rows['energy'][0] - 1:+.2e} "
              f"partners {sum(rows['partner'][-1]) / rows['energy'][0]:.2e} lost {lost / rows['energy'][0]:.2e} "
              f"closure {tot / rows['energy'][0] - 1:+.1e}  {time.time() - t0:.0f} s", flush=True)
    rows.update(date=date, level=level, variant=variant, kw={k: v for k, v in (kw or {}).items()}, nu=nu, lambda_max=lam,
                dt=dt, seconds=time.time() - t0, deg=pz.deg.tolist())
    return rows


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if sys.argv[2] == "compare":
        runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sys.argv[3:] if "_L6" not in f}
        refs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sys.argv[3:] if "_L6" in f}
        json.dump(compare(runs, refs), open(os.path.join(out, "compare.json"), "w"))
        return
    date = sys.argv[2]
    for v in sys.argv[3:]:
        json.dump(run(date, v), open(os.path.join(out, f"{v}.json"), "w"))


if __name__ == "__main__":
    main()
