"""Lie-group diagnostics of the Riemannian core (design.md §13).

    python -I scripts/lie_diagnostics.py --data data/era5_5p625_daily --out runs/lie_diagnostics.json

A. The Jacobian as a discrete Lie-Poisson bracket (Arnold; Kolev, "Lie groups and mechanics", §2-3):
   antisymmetry, ∫J = 0, the cyclic identity ∫c J(a,b) = ∫a J(b,c) (which gives exact conservation of energy and
   enstrophy by the advection), and how far the Jacobi identity is off (no finite truncation keeps it exactly,
   except Zeitlin's su(N)). The rotation generators L_k = a² J(x_k, ·) (Hamiltonian vector fields of the
   coordinate functions) must close into so(3): [L_x, L_y] = L_z, and their Casimir Σ L_k² = a² Δ (Zee IV.2).
B. Symmetry group of the mesh: the 60 rotations of the icosahedral group I ⊂ SO(3) permute the vertices exactly
   (Zee I.2). The operators must commute with them; the Coriolis term breaks SO(3) to the SO(2) about the axis,
   so the core keeps only I ∩ SO(2) (C2 for the default orientation, C5 with a vertex at the pole).
C. Noether charges of the core over 10 days from ERA5 states (Zee III.3): mass (gauge), total energy (time
   translation), axial angular momentum (SO(2) about the axis; changed only by mountain torque), and the
   Casimirs of the absolute vorticity per level (relabelling symmetry, coadjoint orbits): enstrophy ∫(ζ+f)².
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.dynamics.primitive import CP_DRY, GRAVITY, OMEGA  # noqa: E402
from ncore.manifold import EARTH_RADIUS, ManifoldOperators, SphereMesh  # noqa: E402
from ncore.manifold.symmetry import icosahedral_rotations, vertex_permutation  # noqa: E402


def operator_checks(level: int) -> dict:
    mesh = SphereMesh.icosahedral(level)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    a_r = mesh.radius
    xyz = ops.unit_xyz
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    g = torch.Generator().manual_seed(0)

    def field():  # a random polynomial of degree ≤ 4 in x, y, z: spherical harmonics up to l = 4
        c = torch.randn(15, generator=g, dtype=torch.float64)
        mons = [x, y, z, x * y, y * z, z * x, x * x - y * y, 3 * z * z - 1, x**3, y**3, z**3, x * y * z,
                x * x * z, y * y * x, z**4]
        return sum(ci * m for ci, m in zip(c, mons))

    a, b, c = field(), field(), field()
    J, I = ops.jacobian, ops.integrate
    nrm = lambda v: float(torch.sqrt(I(v * v)))  # noqa: E731
    jab = J(a, b)
    out = {
        "antisymmetry": nrm(jab + J(b, a)) / nrm(jab),
        "mean": abs(float(I(jab))) / (nrm(jab) * float(ops.mass.sum()) ** 0.5),
        "cyclic": abs(float(I(c * jab) - I(a * J(b, c)))) / abs(float(I(c * jab))),
        "enstrophy_energy": abs(float(I(b * jab))) / (nrm(b) * nrm(jab)),
        "jacobi": nrm(J(a, J(b, c)) + J(b, J(c, a)) + J(c, J(a, b))) / nrm(J(a, J(b, c))),
    }
    L = [lambda f, k=k: a_r**2 * J(xyz[:, k], f) for k in range(3)]
    f = field()
    comm = L[0](L[1](f)) - L[1](L[0](f))
    sign = float(torch.sign(I(comm * L[2](f))))
    out["so3_commutator"] = nrm(comm - sign * L[2](f)) / nrm(L[2](f))
    out["so3_sign"] = sign
    cas = sum(Lk(Lk(f)) for Lk in L)
    out["casimir_vs_laplacian"] = nrm(cas - a_r**2 * ops.laplacian(f)) / nrm(a_r**2 * ops.laplacian(f))
    return out


def symmetry_checks(level: int) -> dict:
    mesh = SphereMesh.icosahedral(level)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    xyz = mesh.xyz / mesh.radius
    rots = icosahedral_rotations()
    g = torch.Generator().manual_seed(1)
    f, h = torch.randn(len(xyz), generator=g, dtype=torch.float64), torch.randn(len(xyz), generator=g,
                                                                                 dtype=torch.float64)
    err_lap, err_jac, axis = 0.0, 0.0, []
    for R in rots:
        p = vertex_permutation(xyz, R)  # vertex i goes to vertex p[i]
        Pf = torch.empty_like(f)
        Pf[p] = f
        Ph = torch.empty_like(h)
        Ph[p] = h
        lap_r = torch.empty_like(f)
        lap_r[p] = ops.laplacian(f)
        jac_r = torch.empty_like(f)
        jac_r[p] = ops.jacobian(f, h)
        err_lap = max(err_lap, float((ops.laplacian(Pf) - lap_r).abs().max() / ops.laplacian(f).abs().max()))
        err_jac = max(err_jac, float((ops.jacobian(Pf, Ph) - jac_r).abs().max() / ops.jacobian(f, h).abs().max()))
        if np.allclose(R @ np.array([0, 0, 1.0]), [0, 0, 1.0], atol=1e-9):
            axis.append(R)
    return {"n_rotations": len(rots), "laplacian_equivariance": err_lap, "jacobian_equivariance": err_jac,
            "rotations_fixing_axis": len(axis)}


def noether_charges(data: str, n_ics: int, days: int, level: int, nu_zero: bool, fixers=(),
                    orientation: str = "default") -> dict:
    from ncore.data.era5 import ERA5Pairs
    from ncore.model.riemann_gcm import RiemannianGCM

    ds = ERA5Pairs(data, [2018], horizon=days, extra=("sp",))
    t_ref = np.load(os.path.join(data, "2015", "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
    m = RiemannianGCM(ds.levels, ds.lat, ds.lon, mesh_level=level, step_hours=24.0, n_substeps=16, t_ref=t_ref,
                      vertical="sigma", orography=ds.orog, initialization="nnmi", vertical_scheme="sb81",
                      conservation=tuple(fixers), mesh_orientation=orientation).eval()
    core, ops = m.core, m.ops
    if nu_zero:
        core.nu = 0.0
    a_r = EARTH_RADIUS
    coslat = torch.sqrt(1 - ops.unit_xyz[:, 2] ** 2)
    ds_ = core.dsigma[:, None]

    def charges(s):
        ps = torch.exp(s.lnps)  # [B, V]
        dm = ps[:, None] * ds_ / GRAVITY  # column mass per level [B, L, V]
        psi, chi = core.streamfunctions(s)
        u, v = ops.velocity_en(psi, chi)
        mass = ops.integrate(ps / GRAVITY)
        aam = ops.integrate((dm * (u * coslat * a_r + OMEGA * a_r**2 * coslat**2)).sum(1))
        ke = 0.5 * (u**2 + v**2)
        energy = ops.integrate((dm * (ke + CP_DRY * s.temp)).sum(1) + core.orography * ps / GRAVITY)
        ens = ops.integrate((s.zeta + core.f) ** 2)  # [B, L]: Casimir C2 of each level
        # mountain torque −∫ pₛ ∂Φₛ/∂λ / g dA: the only source of axial angular momentum in the adiabatic core
        # J(sin φ, Φₛ) = −(1/a²) ∂Φₛ/∂λ, so the torque −(1/g)∫pₛ ∂Φₛ/∂λ dA = (a²/g)∫pₛ J(sin φ, Φₛ) dA
        torque = ops.integrate(ps * ops.jacobian(ops.unit_xyz[:, 2].expand_as(ps), core.orography.expand_as(ps))
                               * a_r**2 / GRAVITY)
        return {"mass": mass, "aam": aam, "energy": energy, "enstrophy": ens.sum(-1), "torque": torque}

    ics = np.linspace(0, len(ds) - 1, n_ics).astype(int)
    b = [ds[int(i)] for i in ics]
    x = {v: torch.stack([s[v][0] for s in b]) for v in ("u", "v", "t", "z", "q", "sp")}
    rec = []
    with torch.no_grad():
        s = m.balance(m.encode(x))
        c0 = charges(s)
        torque_int = torch.zeros_like(c0["aam"])
        prev = c0
        for k in range(1, days + 1):
            # integrate in 16 sub-steps per day, accumulating the mountain torque (trapezoid per sub-step)
            for _ in range(16):
                t0 = charges(s)["torque"]
                s = core.integrate(s, 86400.0 / 16, 1)
                torque_int = torque_int + 0.5 * (t0 + charges(s)["torque"]) * 86400.0 / 16
            c = charges(s)
            rec.append({
                "day": k,
                "mass_rel": float(((c["mass"] - c0["mass"]) / c0["mass"]).abs().mean()),
                "energy_rel": float(((c["energy"] - c0["energy"]) / c0["energy"]).mean()),
                "aam_rel": float(((c["aam"] - c0["aam"]) / c0["aam"]).mean()),
                "aam_minus_torque_rel": float(((c["aam"] - c0["aam"] - torque_int) / c0["aam"]).mean()),
                "enstrophy_rel": float(((c["enstrophy"] - c0["enstrophy"]) / c0["enstrophy"]).mean()),
                "finite": bool(torch.isfinite(c["energy"]).all()),
            })
            print(rec[-1], flush=True)
            prev = c
    del prev
    return {"n_ics": n_ics, "nu_zero": nu_zero, "fixers": list(fixers), "orientation": orientation, "days": rec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--n-ics", type=int, default=4)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--out", default="runs/lie_diagnostics.json")
    ap.add_argument("--skip-noether", action="store_true")
    ap.add_argument("--fixers", nargs="*", default=None, choices=["mass", "energy"],
                    help="only run the diffusive Noether check with these fixers (key noether_<fixers>)")
    ap.add_argument("--mesh-orientation", default="default", choices=["default", "pole_vertex"])
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    if a.fixers is not None:  # add one Noether run to an existing result file
        res = json.load(open(a.out)) if os.path.exists(a.out) else {}
        key = "noether_" + ("+".join(a.fixers) or "none") + ("_c5" if a.mesh_orientation == "pole_vertex" else "")
        res[key] = noether_charges(a.data, a.n_ics, a.days, a.level, nu_zero=False, fixers=a.fixers,
                                   orientation=a.mesh_orientation)
        json.dump(res, open(a.out, "w"), indent=1)
        return
    res = {"operators": operator_checks(a.level), "symmetry": symmetry_checks(a.level)}
    print(json.dumps(res, indent=1), flush=True)
    if not a.skip_noether:
        res["noether_diffusive"] = noether_charges(a.data, a.n_ics, a.days, a.level, nu_zero=False)
        res["noether_ideal_2days"] = noether_charges(a.data, a.n_ics, 2, a.level, nu_zero=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
