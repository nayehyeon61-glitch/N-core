"""Weak points of the two-manifold (TRiSK) core not measured before (design.md §44).

    python -I scripts/dual_consistency.py operators --out docs/results/weak/operators.json
        truncation error of the C-grid operators on the bisected icosahedral mesh, levels 2–6, for smooth analytic
        fields (harmonic polynomials, l = 2–4): does each operator converge, and where is its largest error?
    python -I scripts/dual_consistency.py vertex-operators --out docs/results/weak/operators_vertex.json
        the same for the vertex core (cotangent Laplacian, Arakawa Jacobian, weak ∇·(a∇b), kinetic energy, wind)

    python -I scripts/dual_consistency.py jw --days 30 --out docs/results/weak/jw_steady.json
        Jablonowski & Williamson (2006) steady state (balanced baroclinic jet, uniform pₛ) on the two cores of the
        forecast worlds (cored = rhombus wind, corer = vertex core): how far and in which pattern they leave it
    python -I scripts/dual_consistency.py rest --days 10 --out docs/results/weak/rest.json
        a stratified atmosphere at rest, T = T(p) of the US standard atmosphere, over the worlds' real orography:
        every wind that appears is the σ coordinate's pressure-gradient (and along-σ diffusion) error

Point values at the crossing of the A and B edges (= the A edge's midpoint for the circumcentric dual) are the
reference, as in Peixoto (2016, JCP 310:127) and Thuburn et al. (2009)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.manifold import EARTH_RADIUS, SphereMesh  # noqa: E402
from ncore.manifold.trisk import DualMesh  # noqa: E402

A = EARTH_RADIUS
U = 20.0  # m/s scale of the analytic wind


# harmonic homogeneous polynomials: on the sphere ∇²f = −l(l+1) f / a²
def psi_f(x):  # l = 3 and l = 4
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return (X**2 - Y**2) * Z + 0.5 * X * Y * (6 * Z**2 - X**2 - Y**2)


def psi_g(x):  # Euclidean gradient
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    gx = 2 * X * Z + 0.5 * Y * (6 * Z**2 - 3 * X**2 - Y**2)
    gy = -2 * Y * Z + 0.5 * X * (6 * Z**2 - X**2 - 3 * Y**2)
    gz = X**2 - Y**2 + 6 * X * Y * Z
    return np.stack([gx, gy, gz], -1)


def psi_lap(x):
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return -12 * (X**2 - Y**2) * Z - 20 * 0.5 * X * Y * (6 * Z**2 - X**2 - Y**2)


def chi_f(x):  # l = 2 and l = 3
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return X * Z + Y * (4 * Z**2 - X**2 - Y**2)


def chi_g(x):
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([Z - 2 * X * Y, 4 * Z**2 - X**2 - 3 * Y**2, X + 8 * Y * Z], -1)


def chi_lap(x):
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return -6 * X * Z - 12 * Y * (4 * Z**2 - X**2 - Y**2)


def tangent(x, g):
    return g - np.einsum("...i,...i->...", g, x)[..., None] * x


def wind(x):
    """v = k × ∇ψ + ∇χ on the sphere of radius a, |v| ~ U; vorticity ζ = ∇²ψ, divergence δ = ∇²χ (scaled alike)."""
    gp, gc = tangent(x, psi_g(x)), tangent(x, chi_g(x))
    v = U * (np.cross(x, gp) + gc)
    return v, U * psi_lap(x) / A, U * chi_lap(x) / A


def rel(err, ref):
    return float(np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(ref**2))), float(np.abs(err).max() / np.abs(ref).max())


MESH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results", "mesh")


def make_mesh(level, kind="icosahedral"):
    """The bisected icosahedron, or (``kind="centred"``) the same connectivity with the A and B edges bisecting each
    other (``ncore.manifold.partition.centred_partition``, design.md §46), cached in docs/results/mesh/."""
    if kind == "icosahedral":
        return SphereMesh.icosahedral(level)
    from ncore.manifold.partition import centred_partition, load_partition, save_partition
    path = os.path.join(MESH_DIR, f"centred_L{level}.npz")
    if not os.path.exists(path):
        os.makedirs(MESH_DIR, exist_ok=True)
        x, f, info = centred_partition(level, iters=2000)
        save_partition(path, x, f, **{k: np.float64(v) for k, v in info.items()})
    return load_partition(path)


def operators(levels, kind="icosahedral"):
    out = {}
    for lev in levels:
        t0 = time.time()
        mesh = make_mesh(lev, kind)
        d = DualMesh(mesh)
        x, cB, mid, n_e, t_e = d.x, d.cB, d.mid, d.n_e, d.t_e
        v_m, _, _ = wind(mid)
        u = np.einsum("ei,ei->e", v_m, n_e)  # the TRiSK unknown: normal velocity across the B edge (along A's)
        v_c, zeta_c, div_c = wind(x)
        v_v, zeta_v, _ = wind(cB)
        r = {}
        r["DIV"] = rel(d.DIV @ u - div_c, div_c)
        r["CURL"] = rel(d.CURL @ u - zeta_v, zeta_v)
        chi_c = U * A * chi_f(x)
        g_ref = U * np.einsum("ei,ei->e", tangent(mid, chi_g(mid)), n_e)
        r["GRAD"] = rel(d.GRAD @ chi_c - g_ref, g_ref)
        psi_v = U * A * psi_f(cB)
        # SKEW ψ = (ψ_v2 − ψ_v1)/dv: the derivative along t_e at the B edge's own midpoint (not the crossing point)
        mB = cB[d.v1] + cB[d.v2]
        mB /= np.linalg.norm(mB, axis=1, keepdims=True)
        s_ref_cross = U * np.einsum("ei,ei->e", tangent(mid, psi_g(mid)), t_e)
        s_ref_mid = U * np.einsum("ei,ei->e", tangent(mB, psi_g(mB)), t_e)
        r["SKEW_at_crossing"] = rel(d.SKEW @ psi_v - s_ref_cross, s_ref_cross)
        r["SKEW_at_B_midpoint"] = rel(d.SKEW @ psi_v - s_ref_mid, s_ref_mid)
        w_ref = np.einsum("ei,ei->e", v_m, t_e)
        Wu = d.W @ u
        sgn = np.sign(np.dot(Wu, w_ref))
        r["W_sign"] = float(sgn)
        r["W"] = rel(sgn * Wu - w_ref, w_ref)
        ke_ref = 0.5 * np.einsum("vi,vi->v", v_c, v_c)
        r["KE"] = rel(d.KE @ (u**2) - ke_ref, ke_ref)
        # Perot's cell wind u_i = (1/A_i) Σ_e n_ei dv_e u_e (x_e − x_i)
        rec = np.zeros_like(v_c)
        for (i_, s_) in ((d.i1, 1.0), (d.i2, -1.0)):
            np.add.at(rec, i_, (s_ * d.dv * u)[:, None] * (mid - x[i_]) * A)
        rec /= d.area_cell[:, None]
        rec = tangent(x, rec)
        r["PEROT"] = rel(np.linalg.norm(rec - v_c, axis=1), np.linalg.norm(v_c, axis=1))
        LA = d.DIV @ (d.GRAD @ chi_c)
        r["LAP_A"] = rel(LA - div_c, div_c)
        # vector Laplacian of the rotational part on B: CURL(SKEW ψ) vs ∇²ψ at B's vertices
        lb_ref = U * psi_lap(cB) / A
        r["LAP_B"] = rel(-(d.CURL @ (d.SKEW @ psi_v)) - lb_ref, lb_ref)  # CURL∘SKEW = −∇² (positive semi-definite)
        # mesh quality: offset of the crossing point from the B edge's midpoint, relative to dv
        off = np.arccos(np.clip(np.einsum("ei,ei->e", mid, mB), -1, 1)) * A / d.dv
        # where the largest W / KE / CURL errors sit: distance (in A edges) from the 12 pentagons
        val = np.bincount(np.concatenate([d.i1, d.i2]), minlength=d.n_cells)
        pent = x[val == 5]
        dist_e = np.arccos(np.clip(mid @ pent.T, -1, 1)).min(1) * A / d.dc.mean()
        dist_c = np.arccos(np.clip(x @ pent.T, -1, 1)).min(1) * A / d.dc.mean()
        dist_v = np.arccos(np.clip(cB @ pent.T, -1, 1)).min(1) * A / d.dc.mean()
        errW = np.abs(sgn * Wu - w_ref)
        errK = np.abs(d.KE @ (u**2) - ke_ref)
        errC = np.abs(d.CURL @ u - zeta_v)
        errD = np.abs(d.DIV @ u - div_c)

        def near(err, dist):
            bins = [(0, 1.5), (1.5, 4), (4, 1e9)]
            return {f"{a_}-{b_}": float(np.sqrt(np.mean(err[m_] ** 2))) if (m_ := (dist >= a_) & (dist < b_)).any() else None
                    for a_, b_ in bins}

        r["near_pentagon_rms"] = {"W": near(errW, dist_e), "KE": near(errK, dist_c), "CURL": near(errC, dist_v),
                                  "DIV": near(errD, dist_c)}
        r["mesh"] = {"cells": int(d.n_cells), "dc_km": float(d.dc.mean() / 1e3),
                     "dc_ratio": float(d.dc.max() / d.dc.min()), "dv_ratio": float(d.dv.max() / d.dv.min()),
                     "crossing_offset_over_dv_mean": float(off.mean()), "crossing_offset_over_dv_max": float(off.max())}
        r["seconds"] = time.time() - t0
        out[lev] = r
        print(lev, {k: v for k, v in r.items() if k not in ("near_pentagon_rms",)}, flush=True)
    # observed orders between consecutive levels (h halves)
    keys = ["DIV", "CURL", "GRAD", "SKEW_at_crossing", "SKEW_at_B_midpoint", "W", "KE", "PEROT", "LAP_A", "LAP_B"]
    order = {}
    for k in keys:
        order[k] = {f"{a_}-{b_}": [round(float(np.log2(out[a_][k][j] / out[b_][k][j])), 2) for j in (0, 1)]
                    for a_, b_ in zip(levels[:-1], levels[1:])}
    return {"levels": out, "order_l2_linf": order}


def vertex_operators(levels, correction=1 / (4 * np.sqrt(3)), kind="icosahedral"):
    """The same measurement for the vertex core (``corer``): every variable at A's vertices, cotangent (Hodge-star)
    stiffness, Arakawa Jacobian ⋆(da∧db), weak-form ∇·(a∇b), face-to-vertex kinetic energy and wind, weak-form (ζ, δ)
    of the input wind; ``correction``: the same-vertex Jacobian correction J(ψ, x) → J(ψ, x + cKx) of §33.6."""
    import torch

    from ncore.dynamics.primitive import OMEGA
    from ncore.manifold.operators import ManifoldOperators

    out = {}
    for lev in levels:
        t0 = time.time()
        mesh = make_mesh(lev, kind)
        ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False, dense=False)
        x = mesh.xyz / mesh.radius
        T = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
        psi, chi = U * A * psi_f(x), U * A * chi_f(x)
        v, zeta, div = wind(x)
        gp, gc = U * tangent(x, psi_g(x)), U * tangent(x, chi_g(x))
        f = 2 * OMEGA * x[:, 2]
        gf = 2 * OMEGA / A * tangent(x, np.broadcast_to([0.0, 0.0, 1.0], x.shape))
        r = {}
        r["LAP_psi"] = rel(ops.laplacian(T(psi)).numpy() - zeta, zeta)
        r["LAP_chi"] = rel(ops.laplacian(T(chi)).numpy() - div, div)
        jac_ref = np.einsum("vi,vi->v", x, np.cross(gp, gc))
        jac = ops.jacobian(T(psi), T(chi)).numpy()
        r["J_sign"] = float(np.sign(np.dot(jac, jac_ref)))
        r["J"] = rel(r["J_sign"] * jac - jac_ref, jac_ref)
        jf_ref = np.einsum("vi,vi->v", x, np.cross(gp, gf))  # J(ψ, f): the Coriolis term of the vorticity equation
        jf = r["J_sign"] * ops.jacobian(T(psi), T(f)).numpy()
        r["J_psi_f"] = rel(jf - jf_ref, jf_ref)
        fc = f + correction * ops.stiffness(T(f)).numpy()
        r["J_psi_f_corrected"] = rel(r["J_sign"] * ops.jacobian(T(psi), T(fc)).numpy() - jf_ref, jf_ref)
        dfx_ref = f * div + np.einsum("vi,vi->v", gf, gc)  # ∇·(f∇χ)
        r["DIVFLUX_f_chi"] = rel(ops.div_flux(T(f), T(chi)).numpy() - dfx_ref, dfx_ref)
        ke_ref = 0.5 * np.einsum("vi,vi->v", v, v)
        r["KE"] = rel(ops.kinetic_energy(T(psi), T(chi)).numpy() - ke_ref, ke_ref)
        vel = ops.velocity_xyz(T(psi), T(chi)).numpy()
        r["WIND"] = rel(np.linalg.norm(vel - v, axis=1), np.linalg.norm(v, axis=1))
        z_in, d_in = ops.vort_div(T(v))
        r["VORT_input"] = rel(z_in.numpy() - zeta, zeta)
        r["DIV_input"] = rel(d_in.numpy() - div, div)
        val = np.bincount(mesh.faces.ravel(), minlength=len(x))
        pent = x[val == 5]
        dc = np.mean(np.linalg.norm(x[mesh.faces[:, 0]] - x[mesh.faces[:, 1]], axis=1))
        dist = np.arccos(np.clip(x @ pent.T, -1, 1)).min(1) / dc

        def near(err):
            bins = [(0, 1.5), (1.5, 4), (4, 1e9)]
            return {f"{a_}-{b_}": float(np.sqrt(np.mean(err[m_] ** 2))) if (m_ := (dist >= a_) & (dist < b_)).any() else None
                    for a_, b_ in bins}

        r["near_pentagon_rms"] = {"LAP_chi": near(ops.laplacian(T(chi)).numpy() - div),
                                  "KE": near(ops.kinetic_energy(T(psi), T(chi)).numpy() - ke_ref),
                                  "J_psi_f": near(jf - jf_ref)}
        r["vertices"] = len(x)
        r["seconds"] = time.time() - t0
        out[lev] = r
        print(lev, {k: v_ for k, v_ in r.items() if k != "near_pentagon_rms"}, flush=True)
    keys = ["LAP_psi", "LAP_chi", "J", "J_psi_f", "J_psi_f_corrected", "DIVFLUX_f_chi", "KE", "WIND", "VORT_input",
            "DIV_input"]
    order = {k: {f"{a_}-{b_}": [round(float(np.log2(out[a_][k][j] / out[b_][k][j])), 2) for j in (0, 1)]
                 for a_, b_ in zip(levels[:-1], levels[1:])} for k in keys}
    return {"levels": out, "order_l2_linf": order}


# ----------------------------------------------------------------------------- the two cores of the forecast worlds
# wind ∇⁴ coefficient (m⁴/s) of the two cores on the icosahedral mesh, kept on the centred mesh: ν = 1/(τ λ²) with
# λ of the mesh would otherwise move with the partition (λ_wind −3.4 %, vertex λ_max −0.7 % on centred_L4)
NU_ICO = {"cored": 6.349047e15, "corer": 8.813003e16}


def column_specs():
    """The two-manifold core with the continuous columns of §47 on both meshes (``cored_cols``, ``cored_c_cols``)."""
    from ncore.forecast import core_d
    path = os.path.join(MESH_DIR, "centred_L4.npz")
    make_mesh(4, "centred")
    base = core_d()
    dv = {**base["dual_variables"], "continuous_columns": "median"}
    tau = 3.0 * 6.800233e15 / NU_ICO["cored"]
    return {"cored_cols": "core:" + json.dumps({**base, "dual_variables": dv}),
            "cored_c_cols": "core:" + json.dumps({**base, "dual_variables": dv, "partition": path,
                                                  "partition_nu": "grid", "hyperdiffusion_tau_h": tau})}


def hybrid_specs(mesh="icosahedral", eta_top=0.2, exponent=1.2, columns=(False, True, "lin")):
    """The two-manifold core on hybrid σ–p layers (design.md §48), without and with the continuous columns of §47:
    ``cored_h``, ``cored_h_cols`` (``cored_c_h``, ``cored_c_h_cols`` on the centred mesh of §46); "lin": ``cored_h_lin``,
    the columns for Lin's contour-integral pressure-gradient force alone (the T ∇⁴ with CAM's correction)."""
    from ncore.forecast import core_d
    base = core_d()
    extra, pre = {}, "cored_"
    if mesh == "centred":
        path = os.path.join(MESH_DIR, "centred_L4.npz")
        make_mesh(4, "centred")
        extra = {"partition": path, "partition_nu": "grid", "hyperdiffusion_tau_h": 3.0 * 6.800233e15 / NU_ICO["cored"]}
        pre = "cored_c_"
    hyb = {"eta_top": float(eta_top), "exponent": float(exponent)}
    out = {}
    for cols in columns:
        dv = {**base["dual_variables"], "hybrid": hyb, **({"continuous_columns": "median"} if cols else {})}
        if cols == "lin":
            dv.update(columns_pgf_form="lin", columns_diffusion=False)
        sfx = {False: "", True: "_cols", "lin": "_lin"}[cols]
        out[pre + "h" + sfx] = "core:" + json.dumps({**base, "dual_variables": dv, **extra})
    return out


def core_specs(mesh="icosahedral", reference=False):
    """World specs of the two pure cores on the icosahedral mesh (the world names) or on the centred mesh of §46;
    ``reference``: with the standard-atmosphere reference state of §46 (names get "_ref")."""
    from ncore.forecast import core_d, core_r
    if mesh == "icosahedral":
        if not reference:
            return {"cored": "cored", "corer": "corer"}
        return {"cored_ref": "core:" + json.dumps({**core_d(), "reference_state": "standard"}),
                "corer_ref": "core:" + json.dumps({**core_r(), "reference_state": "standard"})}
    path = os.path.join(MESH_DIR, "centred_L4.npz")
    make_mesh(4, "centred")
    # τ scaled so that the wind ν equals the icosahedral one (measured: dual ν 6.80e15 → 6.35e15 with τ × 1.0711,
    # vertex 8.94e16 → 8.81e16 with τ × 1.0150)
    tau = {"cored": 3.0 * 6.800233e15 / NU_ICO["cored"], "corer": 3.0 * 8.944793e16 / NU_ICO["corer"]}
    ref = {"reference_state": "standard"} if reference else {}
    sfx = "_ref" if reference else ""
    return {"cored_c" + sfx: "core:" + json.dumps({**core_d(), "partition": path, "partition_nu": "grid",
                                                   "hyperdiffusion_tau_h": tau["cored"], **ref}),
            "corer_c" + sfx: "core:" + json.dumps({**core_r(), "partition": path, "partition_nu": "grid",
                                                   "hyperdiffusion_tau_h": tau["corer"], **ref})}


def build_cores(names=("cored", "corer")):
    """``names``: world names, or a dict name → world spec (``"core:{JSON}"``)."""
    from ncore.forecast import Forecaster
    specs = dict(names) if isinstance(names, dict) else {n: n for n in names}
    fc = Forecaster("data/era5_5p625_daily", specs)
    return {n: fc.models[n].core for n in specs}


def east_north(xyz):
    x = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    lon = np.arctan2(x[:, 1], x[:, 0])
    lat = np.arcsin(x[:, 2])
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    return lat, lon, east, north


def zonal_amplitudes(field, lat, lon, area, band=(35.0, 55.0), mmax=12):
    """Area-weighted zonal Fourier amplitudes of ``field`` [V] over a latitude band (both hemispheres' bands
    separately would be cleaner; the steady state is symmetric, so the northern band is enough)."""
    m_ = (np.degrees(lat) >= band[0]) & (np.degrees(lat) <= band[1])
    w = area[m_] / area[m_].sum()
    f = field[m_] - (w * field[m_]).sum()
    return [float(2 * np.abs((w * f * np.exp(-1j * k * lon[m_])).sum())) for k in range(1, mmax + 1)]


JW = dict(eta0=0.252, etat=0.2, u0=35.0, t0=288.0, gamma=0.005, dt=4.8e5, g=9.80616)


def jw_fields(lat, eta):
    """JW06 zonal wind u(φ, η), temperature T(φ, η) and surface geopotential Φₛ(φ); η = σ (pₛ = 1000 hPa)."""
    from ncore.dynamics.primitive import OMEGA, R_DRY
    a, om, U0 = A, OMEGA, JW["u0"]
    s, c = np.sin(lat), np.cos(lat)
    ev = (eta - JW["eta0"]) * np.pi / 2
    u = U0 * np.cos(ev) ** 1.5 * np.sin(2 * lat) ** 2
    tbar = JW["t0"] * eta ** (R_DRY * JW["gamma"] / JW["g"]) + JW["dt"] * np.clip(JW["etat"] - eta, 0, None) ** 5
    a1 = -2 * s**6 * (c**2 + 1 / 3) + 10 / 63
    a2 = 8 / 5 * c**3 * (s**2 + 2 / 3) - np.pi / 4
    temp = tbar + 0.75 * (eta * np.pi * U0 / R_DRY) * np.sin(ev) * np.cos(ev) ** 0.5 * (
        a1 * 2 * U0 * np.cos(ev) ** 1.5 + a2 * a * om)
    evs = (1 - JW["eta0"]) * np.pi / 2
    phis = U0 * np.cos(evs) ** 1.5 * (a1 * U0 * np.cos(evs) ** 1.5 + a2 * a * om)
    return u, temp, phis


def edge_line_average(d, sigma, ufun):
    """u_e = the A edge's line average of the eastward wind ufun(lat, σ, lon) projected on the edge (Gauss, 4 points)."""
    gx, gw = np.polynomial.legendre.leggauss(4)
    x1, x2 = d.x[d.i1], d.x[d.i2]
    ang = np.arccos(np.clip(np.einsum("ei,ei->e", x1, x2), -1, 1))
    out = 0.0
    for t, w in zip(0.5 * (gx + 1), 0.5 * gw):
        p = (np.sin((1 - t) * ang)[:, None] * x1 + np.sin(t * ang)[:, None] * x2) / np.sin(ang)[:, None]
        tang = (-np.cos((1 - t) * ang)[:, None] * x1 + np.cos(t * ang)[:, None] * x2) * ang[:, None] / np.sin(ang)[:, None]
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        lat, lon, east, _ = east_north(p)
        out = out + w * ufun(lat[None], sigma[:, None], lon[None]) * np.einsum("ei,ei->e", east, tang)[None]
    return out  # [L, E]


def vertex_strength_wind_nu(core):
    """The dual core's wind ∇⁴ at the vertex core's strength (λ of A's vertex scale, 14× larger ν), scalars unchanged."""
    tau = 1.0 / (core.nu * core.lambda_wind**2) if core.nu_scalar_ratio else None
    lam_s2 = core.lambda_wind**2 / core.nu_scalar_ratio  # λ_s² of the scalars' ν
    core.nu = 1.0 / (tau * core.ops.lambda_max**2)
    core.nu_scalar_ratio = core.ops.lambda_max**2 / lam_s2


def jw_steady(days, substeps=16, names=("cored", "corer"), dual_wind_nu="own", perturb=False):
    """``perturb``: JW06's Gaussian bump of the zonal wind (1 m/s at 20°E, 40°N, radius a/10): the baroclinic wave."""
    import torch
    from ncore.dynamics.sigma import SigmaState
    from ncore.dynamics.sigma_dual import SigmaDualState
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    cores = build_cores(names)
    res = {}
    for name, core in cores.items():
        dual = hasattr(core, "dual")
        if dual and dual_wind_nu == "vertex":
            vertex_strength_wind_nu(core)
        if hasattr(core, "reset_partner"):
            core.reset_partner()
        mesh = core.ops.mesh
        xyz = np.asarray(mesh.xyz, dtype=np.float64)
        lat, lon, east, north = east_north(xyz)
        sig = core.sigma.double().numpy()
        u0, t0, phis = jw_fields(lat[None], sig[:, None])
        core.orography.copy_(torch.as_tensor(phis[0], dtype=core.orography.dtype))
        V, L = len(lat), len(sig)
        temp = torch.as_tensor(t0, dtype=torch.float32)[None]
        lnps = torch.full((1, V), float(np.log(1e5)))
        q = torch.zeros(1, L, V)
        def bump(la, lo):
            if not perturb:
                return np.zeros_like(la)
            lc, pc = np.pi / 9, 2 * np.pi / 9
            r = np.arccos(np.clip(np.sin(pc) * np.sin(la) + np.cos(pc) * np.cos(la) * np.cos(lo - lc), -1, 1))
            return np.exp(-(r * 10) ** 2)

        if dual:
            ue = edge_line_average(core.dual, sig, lambda la, et, lo: jw_fields(la, et)[0] + bump(la, lo))
            s = SigmaDualState(torch.as_tensor(ue, dtype=torch.float32)[None], temp, q, lnps)
        else:
            uxyz = torch.as_tensor((u0 + bump(lat, lon)[None])[..., None] * east[None], dtype=torch.float32)[None]
            zeta, div = core.ops.vort_div(uxyz)
            s = SigmaState(zeta, div, temp, q, lnps)
        area = core.ops.mass.double().numpy()
        area = area / area.sum()

        def winds(st):
            w = core.column_winds(st)[0].double().numpy()  # [L, V, 3]
            return np.einsum("lvi,vi->lv", w, east), np.einsum("lvi,vi->lv", w, north)

        ue0, vn0 = winds(s)
        out = {"day": [], "ps_l2_hpa": [], "ps_max_hpa": [], "ps_min_nh_hpa": [], "u_l2": [], "v_l2": [],
               "u_l2_vs_analytic0": [], "wave_ps_amp_hpa": [], "wave_v850_amp": [], "cfl_splits": [],
               "kinetic_j": [], "fourth_j": []}
        out["initial_u_vs_analytic_l2"] = float(np.sqrt(((ue0 - u0) ** 2 * area).sum(1).mean()))
        k850 = int(np.argmin(np.abs(sig - 0.85)))
        t_b = time.time()
        with torch.no_grad():
            for dday in range(1, days + 1):
                s = core.integrate(s, 86400.0, substeps)
                ps = np.exp(s.lnps[0].double().numpy()) / 100
                uu, vv = winds(s)
                out["day"].append(dday)
                out["ps_l2_hpa"].append(float(np.sqrt(((ps - 1000) ** 2 * area).sum())))
                out["ps_max_hpa"].append(float(np.abs(ps - 1000).max()))
                out["ps_min_nh_hpa"].append(float(ps[lat > 0].min()))
                if dual:
                    out["kinetic_j"].append(float(core.kinetic_energy_total(s)))
                    out["fourth_j"].append(float(core.fourth_energy(s)))
                out["u_l2"].append(float(np.sqrt(((uu - ue0) ** 2 * area).sum(1).mean())))
                out["v_l2"].append(float(np.sqrt(((vv - vn0) ** 2 * area).sum(1).mean())))
                out["u_l2_vs_analytic0"].append(float(np.sqrt(((uu - u0) ** 2 * area).sum(1).mean())))
                out["wave_ps_amp_hpa"].append(zonal_amplitudes(ps, lat, lon, area))
                out["wave_v850_amp"].append(zonal_amplitudes(vv[k850], lat, lon, area))
                out["cfl_splits"].append(int(getattr(core, "cfl_splits", 0)))
                if not np.isfinite(ps).all():
                    break
                if dday in (1, 5, 10, 15, 20, 25, 30) or dday == days:
                    w5 = out["wave_ps_amp_hpa"][-1]
                    print(name, dday, f"ps l2 {out['ps_l2_hpa'][-1]:.3f} max {out['ps_max_hpa'][-1]:.2f} hPa, "
                          f"u l2 {out['u_l2'][-1]:.3f} v l2 {out['v_l2'][-1]:.3f} m/s, ps m=1..6 "
                          f"{[round(x, 3) for x in w5[:6]]}", flush=True)
        out["seconds"] = time.time() - t_b
        out["final_ps_hpa"] = ps.tolist()
        out["lat"], out["lon"] = lat.tolist(), lon.tolist()
        res[name] = out
    return res


def standard_atmosphere_T(p):
    """US standard atmosphere 1976 below 20 km: T(p) (K) for p in Pa."""
    T0, G0, Rd, lapse, p11 = 288.15, 9.80665, 287.05, 0.0065, 22632.06
    return np.where(p >= p11, T0 * (p / 101325.0) ** (Rd * lapse / G0), 216.65)


# resting profiles that differ from the reference state of §46: (T at sea level K, lapse rate K/m, T_min K)
POLYTROPES = {"tropical": (300.0, 0.0060, 195.0),  # +12 K at the surface, +13 K at 500 hPa, −17 K at 100 hPa
              "polar": (255.0, 0.0040, 215.0),  # −33 K at the surface, −17 K at 500 hPa
              "lapse": (288.15, 0.0065, 0.0)}  # the standard troposphere with no tropopause (no kink in T(ln p))


def rest(days, substeps=16, nu_off=False, names=("cored", "corer"), profile="standard"):
    """``profile``: "standard" (the US standard atmosphere, T = T(p), pₛ = p(z_s): the reference state of §46 itself),
    "isothermal" (T = 250 K, pₛ = 1013.25 hPa · exp(−g z_s/(R · 250 K)): exactly at rest in both cores even without
    the reference, since T is constant along σ surfaces), or "tropical" / "polar" (``POLYTROPES``: another lapse rate,
    so T varies along σ surfaces over terrain and departs from the reference by 10–35 K: the test of what the
    reference subtraction leaves)."""
    import torch
    from ncore.dynamics.sigma import SigmaState
    from ncore.dynamics.sigma_dual import SigmaDualState
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    cores = build_cores(names)
    res = {}
    T0, G0, Rd, lapse = 288.15, 9.80665, 287.05, 0.0065
    for name, core in cores.items():
        mesh = core.ops.mesh
        xyz = np.asarray(mesh.xyz, dtype=np.float64)
        lat, lon, east, north = east_north(xyz)
        sig = core.sigma.double().numpy()
        zs = core.orography.double().numpy() / G0
        # the levels' pressures: σ pₛ, or a + b pₛ on hybrid layers (design.md §48)
        lev_p = lambda ps_: core.layer_pressure(torch.as_tensor(ps_, dtype=core.sigma.dtype)).double().numpy()  # noqa: E731
        if profile == "standard":
            from ncore.dynamics import reference
            ps = 101325.0 * (1 - lapse * zs / T0) ** (G0 / (Rd * lapse))
            temp = reference.temperature(torch.as_tensor(lev_p(ps))).numpy()
        elif profile in POLYTROPES:  # a constant lapse rate Γ from T₀ at sea level down to T_min, isothermal above
            t0, gam, tmin = POLYTROPES[profile]
            ps = 101325.0 * (1 - gam * zs / t0) ** (G0 / (Rd * gam))
            p = lev_p(ps)
            temp = np.maximum(t0 * (p / 101325.0) ** (Rd * gam / G0), tmin)
        else:
            ps = 101325.0 * np.exp(-G0 * zs / (Rd * 250.0))
            temp = np.full((len(sig), len(zs)), 250.0)
        V, L = len(lat), len(sig)
        if nu_off:
            core.nu = 0.0
        tt = torch.as_tensor(temp, dtype=torch.float32)[None]
        lnps = torch.as_tensor(np.log(ps), dtype=torch.float32)[None]
        q = torch.zeros(1, L, V)
        if hasattr(core, "dual"):
            s = SigmaDualState(torch.zeros(1, L, core.dual.n_edges), tt, q, lnps)
        else:
            s = SigmaState(torch.zeros(1, L, V), torch.zeros(1, L, V), tt, q, lnps)
        area = core.ops.mass.double().numpy()
        area = area / area.sum()
        out = {"day": [], "rms_wind": [], "max_wind": [], "max_wind_lat_lon_zs": [], "ps_change_l2_hpa": [],
               "rms_wind_by_height": []}
        zbins = [(0, 500), (500, 1500), (1500, 3000), (3000, 1e9)]
        t_b = time.time()
        with torch.no_grad():
            for dday in range(1, days + 1):
                s = core.integrate(s, 86400.0, substeps)
                w = np.linalg.norm(core.column_winds(s)[0].double().numpy(), axis=-1)  # [L, V]
                out["day"].append(dday)
                out["rms_wind"].append(np.sqrt((w**2 * area).sum(1)).round(4).tolist())
                out["max_wind"].append(w.max(1).round(3).tolist())
                k, v = np.unravel_index(np.argmax(w), w.shape)
                out["max_wind_lat_lon_zs"].append([int(k), float(np.degrees(lat[v])), float(np.degrees(lon[v])),
                                                   float(zs[v])])
                ps1 = np.exp(s.lnps[0].double().numpy())
                out["ps_change_l2_hpa"].append(float(np.sqrt(((ps1 - ps) ** 2 * area).sum()) / 100))
                out["rms_wind_by_height"].append({f"{a_:.0f}-{b_:.0f}": float(np.sqrt(
                    (w[-1][(zs >= a_) & (zs < b_)] ** 2 * area[(zs >= a_) & (zs < b_)]).sum()
                    / area[(zs >= a_) & (zs < b_)].sum())) for a_, b_ in zbins})
                if dday in (1, 2, 5, 10) or dday == days:
                    print(name, dday, "rms (lowest/mid/top)", [out["rms_wind"][-1][i] for i in (L - 1, L // 2, 0)],
                          "max", round(max(out["max_wind"][-1]), 2), "at", out["max_wind_lat_lon_zs"][-1],
                          "by zs (lowest layer)", {k_: round(v_, 3) for k_, v_ in out["rms_wind_by_height"][-1].items()},
                          flush=True)
        out["seconds"] = time.time() - t_b
        out["final_lowest_wind"] = w[-1].round(3).tolist()
        out["lat"], out["lon"], out["zs"] = np.degrees(lat).tolist(), np.degrees(lon).tolist(), zs.tolist()
        res[name] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("operators")
    o.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    o.add_argument("--mesh", default="icosahedral", choices=["icosahedral", "centred"])
    o.add_argument("--out", required=True)
    ov = sub.add_parser("vertex-operators", help="the same truncation errors for the vertex core's operators")
    ov.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ov.add_argument("--mesh", default="icosahedral", choices=["icosahedral", "centred"])
    ov.add_argument("--out", required=True)
    j = sub.add_parser("jw")
    j.add_argument("--days", type=int, default=30)
    j.add_argument("--substeps", type=int, default=16)
    j.add_argument("--cores", nargs="+", default=["cored", "corer"])
    j.add_argument("--dual-wind-nu", default="own", choices=["own", "vertex"],
                   help="vertex: the dual core's wind ∇⁴ at the vertex core's strength (scalars unchanged); the "
                        "explicit ∇⁴ then needs --substeps 128 (ν λ² Δt = 6.9 at 90 minutes)")
    j.add_argument("--mesh", default="icosahedral", choices=["icosahedral", "centred"], help="centred: both cores on §46's mesh")
    j.add_argument("--perturb", action="store_true", help="JW06's 1 m/s bump (the baroclinic wave)")
    j.add_argument("--hybrid", action="store_true", help="the two-manifold core on hybrid σ–p layers (§48)")
    j.add_argument("--out", required=True)
    r_ = sub.add_parser("rest")
    r_.add_argument("--mesh", default="icosahedral", choices=["icosahedral", "centred"])
    r_.add_argument("--profile", default="standard", choices=["standard", "isothermal", "tropical", "polar", "lapse"])
    r_.add_argument("--reference", action="store_true", help="both cores with reference_state='standard' (§46)")
    r_.add_argument("--columns", action="store_true", help="the two-manifold core with continuous columns (§47), "
                    "on both meshes (--mesh is ignored)")
    r_.add_argument("--hybrid", action="store_true", help="the two-manifold core on hybrid σ–p layers (§48), "
                    "without and with the continuous columns")
    r_.add_argument("--hybrid-forms", nargs="+", default=["plain", "cols"], choices=["plain", "cols", "lin"],
                    help="which hybrid variants: plain (cored_h), cols (cored_h_cols), lin (cored_h_lin)")
    r_.add_argument("--eta-top", type=float, default=0.2)
    r_.add_argument("--exponent", type=float, default=1.2)
    r_.add_argument("--days", type=int, default=10)
    r_.add_argument("--nu-off", action="store_true", help="no ∇⁴ (pressure-gradient error alone)")
    r_.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.cmd == "operators":
        res = operators(a.levels, kind=a.mesh)
    elif a.cmd == "vertex-operators":
        res = vertex_operators(a.levels, kind=a.mesh)
    elif a.cmd == "jw":
        names = core_specs("centred") if a.mesh == "centred" else tuple(a.cores)
        if a.hybrid:
            names = hybrid_specs(a.mesh, columns=(False, True))
        res = jw_steady(a.days, substeps=a.substeps, names=names, dual_wind_nu=a.dual_wind_nu, perturb=a.perturb)
    else:
        if a.hybrid:
            forms = tuple({"plain": False, "cols": True, "lin": "lin"}[f] for f in a.hybrid_forms)
            names = hybrid_specs(a.mesh, a.eta_top, a.exponent, columns=forms)
        else:
            names = column_specs() if a.columns else core_specs(a.mesh, reference=a.reference)
        res = rest(a.days, nu_off=a.nu_off, names=names, profile=a.profile)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res.get("order_l2_linf", {}), indent=None))


if __name__ == "__main__":
    main()
