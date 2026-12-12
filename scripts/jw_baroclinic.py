"""Jablonowski & Williamson (2006) baroclinic-instability test on the σ core (independent dynamics benchmark).

The initial state is an analytic, balanced, baroclinically unstable mid-latitude jet with uniform pₛ = 1000 hPa
(η = σ), over a surface geopotential that keeps it in balance. Two cases (JW06 §3–4):

  steady   no perturbation: the state is a steady solution of the primitive equations, so any change measures
           the scheme's error; on icosahedral meshes the grid's own wavenumber-5 symmetry is the classic trigger
  wave     a Gaussian zonal-wind bump (1 m/s at 20°E, 40°N, radius a/10) that grows into a baroclinic wave,
           non-linear around day 8–9

    python -I scripts/jw_baroclinic.py --days 12 --out docs/results/jw2006
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.dynamics.primitive import OMEGA, R_DRY  # noqa: E402
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState  # noqa: E402
from ncore.manifold import EARTH_RADIUS, ManifoldOperators, SphereMesh  # noqa: E402
from ncore.manifold.symmetry import polar_rotation  # noqa: E402

ETA0, ETAT, U0, T0, GAMMA, DT = 0.252, 0.2, 35.0, 288.0, 0.005, 4.8e5
G = 9.80616


def jw_state(ops, mesh, sigma, perturb: bool):
    lat = torch.as_tensor(mesh.lat, dtype=torch.float64)
    lon = torch.as_tensor(mesh.lon, dtype=torch.float64)
    eta = torch.as_tensor(np.asarray(sigma), dtype=torch.float64)[:, None]
    ev = (eta - ETA0) * math.pi / 2
    a, om = EARTH_RADIUS, OMEGA
    s, c = torch.sin(lat), torch.cos(lat)
    u = U0 * torch.cos(ev) ** 1.5 * torch.sin(2 * lat) ** 2
    if perturb:
        lc, pc, rr = math.pi / 9, 2 * math.pi / 9, a / 10
        r = a * torch.arccos((math.sin(pc) * s + math.cos(pc) * c * torch.cos(lon - lc)).clamp(-1, 1))
        u = u + 1.0 * torch.exp(-(r / rr) ** 2)
    tbar = T0 * eta ** (R_DRY * GAMMA / G) + DT * (ETAT - eta).clamp_min(0) ** 5
    a1 = -2 * s**6 * (c**2 + 1 / 3) + 10 / 63
    a2 = 8 / 5 * c**3 * (s**2 + 2 / 3) - math.pi / 4
    temp = tbar + 0.75 * (eta * math.pi * U0 / R_DRY) * torch.sin(ev) * torch.cos(ev) ** 0.5 * (
        a1 * 2 * U0 * torch.cos(ev) ** 1.5 + a2 * a * om)
    evs = (1 - ETA0) * math.pi / 2
    phis = U0 * math.cos(evs) ** 1.5 * (a1 * U0 * math.cos(evs) ** 1.5 + a2 * a * om)
    east = torch.stack([-torch.sin(lon), torch.cos(lon), torch.zeros_like(lon)], -1)  # [V, 3]
    uxyz = (u[..., None] * east).to(torch.float32)[None]  # [1, L, V, 3]
    zeta, div = ops.vort_div(uxyz)
    L, V = temp.shape
    st = SigmaState(zeta, div, temp.to(torch.float32)[None], torch.zeros(1, L, V),
                    torch.full((1, V), math.log(1e5)))
    return st, phis.to(torch.float32), u.to(torch.float32)


def eastward_wind(core, ops, mesh, s):
    psi, chi = core.streamfunctions(s)
    uxyz = ops.velocity_xyz(psi, chi)[0]
    lon = torch.as_tensor(mesh.lon, dtype=uxyz.dtype)
    east = torch.stack([-torch.sin(lon), torch.cos(lon), torch.zeros_like(lon)], -1)
    return (uxyz * east).sum(-1)  # [L, V]


def run(case, level, orientation, days, substeps, tau_h, mass_fixer=False, structure=False, scheme="imex"):
    rot = polar_rotation() if orientation == "pole_vertex" else None
    mesh = SphereMesh.icosahedral(level, rotation=rot)
    ops = ManifoldOperators(mesh)
    probe = SigmaPrimitiveEquations(ops, torch.zeros(len(mesh.lat)))
    s, phis, u0 = jw_state(ops, mesh, probe.sigma.numpy(), case == "wave")
    core = SigmaPrimitiveEquations(ops, phis, hyperdiffusion_tau_s=tau_h * 3600)
    core.mass_fixer = mass_fixer  # Noether fixer: global dry mass is a Casimir of the continuous bracket
    # structure-preserving discretisation (design.md §20): coboundary operators, mass-flux continuity, exact δ mean
    ops.coboundary_form = core.flux_continuity = core.exact_harmonic = structure
    area = ops.mass.double() / ops.mass.double().sum()
    nh = torch.as_tensor(mesh.lat) > 0
    k850 = int(np.argmin(np.abs(core.sigma.numpy() - 0.85)))
    out = {"day": [0], "ps_min_hpa": [float(torch.exp(s.lnps).min()) / 100], "u_l2": [0.0], "zeta850_max": [],
           "ps_mean_hpa": [float((torch.exp(s.lnps)[0].double() * area).sum()) / 100]}
    snaps = {}
    t0 = time.time()
    with torch.no_grad():
        for d in range(1, days + 1):
            s = core.integrate(s, 86400.0, substeps, scheme=scheme)
            ps = torch.exp(s.lnps)[0]
            u = eastward_wind(core, ops, mesh, s)
            out["day"].append(d)
            out["ps_min_hpa"].append(float(ps[nh].min()) / 100)
            out["u_l2"].append(float(torch.sqrt((((u - u0[:, :]) ** 2).mean(0) * area).sum())))
            out["zeta850_max"].append(float(s.zeta[0, k850].abs().max()))
            out["ps_mean_hpa"].append(float((ps.double() * area).sum()) / 100)
            if d in (7, 8, 9, 10):
                snaps[d] = ps.numpy() / 100
            if not torch.isfinite(ps).all():
                break
    out["seconds"] = time.time() - t0
    return out, snaps, mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--substeps", type=int, default=16)
    ap.add_argument("--tau-h", type=float, default=3.0)
    ap.add_argument("--out", default="docs/results/jw2006")
    ap.add_argument("--mass-fixer", action="store_true")
    ap.add_argument("--structure", action="store_true", help="structure-preserving discretisation (design.md §20)")
    ap.add_argument("--scheme", default="imex", choices=["imex", "midpoint"])
    a = ap.parse_args()
    tag = ("_mf" if a.mass_fixer else "") + ("_sp" if a.structure else "") + ("_mid" if a.scheme == "midpoint" else "")
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for case, orient in (("wave", "default"), ("steady", "default"), ("steady", "pole_vertex")):
        r, snaps, mesh = run(case, a.level, orient, a.days, a.substeps, a.tau_h, a.mass_fixer, a.structure, a.scheme)
        res[f"{case}_{orient}"] = r
        print(case, orient, "ps_min", [round(x, 1) for x in r["ps_min_hpa"]], "u_l2", [round(x, 3) for x in r["u_l2"]],
              "ps_mean", [round(x, 1) for x in r["ps_mean_hpa"]],
              f"{r['seconds']:.0f}s", flush=True)
        if case == "wave":
            np.savez(os.path.join(a.out, f"jw_wave_L{a.level}{tag}_ps.npz"), lat=mesh.lat, lon=mesh.lon,
                     **{f"day{d}": v for d, v in snaps.items()})
    json.dump(res, open(os.path.join(a.out, f"jw_L{a.level}{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
