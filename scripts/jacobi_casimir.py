"""What the Jacobi identity buys (design.md §20.5): barotropic vorticity dynamics ζ̇ = J(ζ + f, Δ⁻¹ζ) from ERA5
500 hPa vorticity, integrated (inviscid) by

  zeitlin   the su(N) quantisation (exact Lie–Poisson: Jacobi to round-off) with the isospectral midpoint rule,
  dec_mid   the core's DEC bracket (almost-Poisson) with the implicit midpoint rule (energy, enstrophy exact),
  dec_rk4   the DEC bracket with RK4,

and the drift of the energy and of the Casimirs C_k = ∫ ωᵏ dA (ω = ζ + f, k = 2..6) is recorded. With the Jacobi
identity every C_k is an invariant of the discrete flow; without it only the quadratic ones (energy, enstrophy) can
be kept, by the bracket's antisymmetry and cyclicity plus a quadratic-invariant-preserving integrator.

    python -I scripts/jacobi_casimir.py --data data/era5_5p625_daily --out docs/results/structure/jacobi_casimir.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.manifold import ManifoldOperators, SphereMesh  # noqa: E402
from ncore.manifold.zeitlin import MeshQuantizer, ZeitlinSphere  # noqa: E402

OMEGA = 7.292e-5


def era5_vorticity(data: str, date: str, level_hpa: int = 500) -> tuple[np.ndarray, SphereMesh]:
    from ncore.forecast import Forecaster

    fc = Forecaster(data, {"core": 'core:{"conservation":["mass"]}'})
    m = fc.models["core"]
    x0, _ = fc.initial_state([date])
    with torch.no_grad():
        s = m.encode({v: x0[v] for v in ("u", "v", "t", "z", "q", "sp")})
    k = int(np.argmin(np.abs(m.core.sigma.numpy() - level_hpa / 1000)))
    return s.zeta[0, k].double().numpy(), m.mesh


def casimirs_mesh(ops, omega: torch.Tensor, kmax: int) -> list[float]:
    """Mean of (ω/2Ω)ᵏ over the sphere, k = 1..kmax (dimensionless, comparable with the su(N) values)."""
    w = omega / (2 * OMEGA)
    return [float(ops.mean(w**k)) for k in range(1, kmax + 1)]


def dec_run(ops, zeta0: torch.Tensor, f: torch.Tensor, h: float, n: int, every: int, scheme: str, kmax: int):
    """ζ on the unit sphere (time in s): ζ̇ = J₁(ζ + f, Δ₁⁻¹ζ), J₁ = a²J, Δ₁ = a²Δ."""
    a2 = ops.mesh.radius**2

    def F(z):  # J₁(η, Δ₁⁻¹ζ) = J_a(η, Δ_a⁻¹ζ): the core's −J(ψ, η)
        return ops.jacobian(z + f, ops.inverse_laplacian(z))

    def energy(z):  # −½∫₁ ψ₁ ζ dA₁ with ψ₁ = Δ_a⁻¹ζ / a², dA₁ = dA / a²
        return float(-0.5 * ops.integrate(ops.inverse_laplacian(z) * z) / a2**2)

    z = zeta0.clone()
    rows = []
    for i in range(n + 1):
        if i % every == 0:
            rows.append({"t_days": i * h / 86400, "energy": energy(z), "casimirs": casimirs_mesh(ops, z + f, kmax)})
        if i == n:
            break
        if scheme == "rk4":
            k1 = F(z)
            k2 = F(z + 0.5 * h * k1)
            k3 = F(z + 0.5 * h * k2)
            k4 = F(z + h * k3)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:  # implicit midpoint, fixed point to round-off
            z1 = z + h * F(z)
            for _ in range(50):
                new = z + h * F(0.5 * (z + z1))
                done = float((new - z1).abs().max()) <= 1e-14 * float(z.abs().max())
                z1 = new
                if done:
                    break
            z = z1
    return rows


def zeitlin_run(zs, W0, h, n, every, kmax):
    W = W0.clone()
    rows = []
    for i in range(n + 1):
        if i % every == 0:
            c = zs.casimirs((W + zs.F_cor) / (2 * OMEGA), kmax)
            rows.append({"t_days": i * h / 86400, "energy": zs.energy(W), "casimirs": [x / (4 * np.pi) for x in c]})
        if i == n:
            break
        W = zs.step_isospectral(W, h)
    return rows


def drift(rows):
    """Relative drift of the energy and of C_k = mean (ω/2Ω)ᵏ, k ≥ 2; C1 (≈ 0: ζ and f have zero mean) absolute."""
    e0, c0 = rows[0]["energy"], rows[0]["casimirs"]
    return [{"t_days": r["t_days"], "energy": r["energy"] / e0 - 1,
             **{f"C{k + 1}": (c - c0[k]) if k == 0 else (c / c0[k] - 1) for k, c in enumerate(r["casimirs"])}}
            for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--date", default="2018-01-15")
    ap.add_argument("--N", type=int, default=33, help="su(N): degrees l ≤ N − 1")
    ap.add_argument("--days", type=float, default=30)
    ap.add_argument("--dt", type=float, default=1800.0)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--out", default="docs/results/structure/jacobi_casimir.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    zeta, mesh = era5_vorticity(a.data, a.date)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    t0 = time.time()
    zs = ZeitlinSphere(a.N, OMEGA)
    q = MeshQuantizer(zs, mesh.lat, mesh.lon, mesh.mass)
    print(f"su({a.N}) built in {time.time() - t0:.0f}s", flush=True)
    # same band-limited initial state for every model: ERA5 ζ500 projected on l ≤ N − 1
    W0 = q.to_matrix(torch.as_tensor(zeta))
    z0 = q.to_mesh(W0)
    f = 2 * OMEGA * ops.unit_xyz[:, 2]
    n = int(round(a.days * 86400 / a.dt))
    every = max(1, int(round(86400 / a.dt)))
    res = {"config": vars(a), "jacobi_defect": {}}
    # Jacobi defect of the two brackets on smooth fields (l ≤ 3), relative
    xyz = ops.unit_xyz
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    fa, fb, fc = x * y + z, y * z - x * x, x * x * z - y
    J = lambda p, r: ops.jacobian(p, r) * mesh.radius**2  # noqa: E731
    jd = J(fa, J(fb, fc)) + J(fb, J(fc, fa)) + J(fc, J(fa, fb))
    res["jacobi_defect"]["dec"] = float(jd.pow(2).mean().sqrt() / J(fa, J(fb, fc)).pow(2).mean().sqrt())
    A, B, C = q.to_matrix(fa), q.to_matrix(fb), q.to_matrix(fc)
    br = zs.bracket
    jz = br(A, br(B, C)) + br(B, br(C, A)) + br(C, br(A, B))
    res["jacobi_defect"]["zeitlin"] = float(jz.abs().max() / br(A, br(B, C)).abs().max())
    print("Jacobi defect", res["jacobi_defect"], flush=True)
    for name, fn in (("zeitlin", lambda: zeitlin_run(zs, W0, a.dt, n, every, a.kmax)),
                     ("dec_mid", lambda: dec_run(ops, z0, f, a.dt, n, every, "midpoint", a.kmax)),
                     ("dec_rk4", lambda: dec_run(ops, z0, f, a.dt, n, every, "rk4", a.kmax))):
        t0 = time.time()
        rows = fn()
        res[name] = {"rows": rows, "drift": drift(rows), "seconds": time.time() - t0}
        last = res[name]["drift"][-1]
        print(f"{name:8s} {time.time() - t0:5.0f}s  day {last['t_days']:.0f}: " +
              " ".join(f"{k}={v:+.2e}" for k, v in last.items() if k != "t_days"), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
