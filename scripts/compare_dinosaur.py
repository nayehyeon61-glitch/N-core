"""Baseline: dinosaur (spectral σ-coordinate primitive equations, JAX) from the same ERA5 initial states.

    pip install -e <dinosaur checkout>          # jax, tree-math, pint, xarray …
    python -I scripts/compare_dinosaur.py --data data/era5_5p625_daily --grid T42 --n-ics 48 --days 10 \
        --out runs/dinosaur_T42.json

Same setup as the Riemannian core wherever the comparison should isolate the horizontal discretisation:

* the same 13 σ layers (``DEFAULT_BOUNDARIES``) and the same column mapping pressure levels ⇄ σ
  (linear in ln p, lapse-rate extrapolation below the lowest level), virtual temperature with q;
* dinosaur's own numerics otherwise: spherical harmonics on a Gaussian grid, IMEX SIL3 (dt = 20 min at T42),
  its hyperdiffusion step filter (τ from the dinosaur ERA5 notebook) and its digital filter initialisation
  (6 h), isothermal T_ref = 250 K;
* scored like ``evaluate.py``: x̂_k = x_0 + R[dec(S_k) − dec(S_0^init)] on the ERA5 5.625° grid, latitude-
  weighted RMSE against the daily means.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.data.era5 import ERA5Pairs  # noqa: E402
from ncore.dynamics.primitive import GRAVITY, R_DRY  # noqa: E402
from ncore.dynamics.sigma import DEFAULT_BOUNDARIES  # noqa: E402
from ncore.dynamics.vertical import interp_fixed_source  # noqa: E402
from ncore.model.riemann_gcm import _EXP, LAPSE  # noqa: E402

HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("z", 850), ("t", 500)]


def bilinear(field: np.ndarray, lat_s, lon_s, lat_t, lon_t) -> np.ndarray:
    """[..., lat_s, lon_s] → [..., lat_t, lon_t]; periodic in longitude, constant beyond the outer latitudes."""
    lat_s, lon_s = np.asarray(lat_s), np.asarray(lon_s)
    i = np.clip(np.searchsorted(lat_s, lat_t) - 1, 0, len(lat_s) - 2)
    wy = np.clip((lat_t - lat_s[i]) / (lat_s[i + 1] - lat_s[i]), 0, 1)
    dlon = lon_s[1] - lon_s[0]
    x = ((lon_t - lon_s[0]) % 360.0) / dlon
    j = np.floor(x).astype(int) % len(lon_s)
    wx = x - np.floor(x)
    j1 = (j + 1) % len(lon_s)
    f0 = field[..., i, :]
    a = f0[..., :, j] * (1 - wx) + f0[..., :, j1] * wx
    f1 = field[..., i + 1, :]
    b = f1[..., :, j] * (1 - wx) + f1[..., :, j1] * wx
    return a * (1 - wy)[:, None] + b * wy[:, None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--grid", default="T42", choices=["T21", "T31", "T42"])
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--dt-min", type=float, default=None)
    ap.add_argument("--no-dfi", action="store_true")
    ap.add_argument("--out", default="runs/dinosaur.json")
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    from dinosaur import coordinate_systems, filtering, primitive_equations, scales
    from dinosaur import sigma_coordinates, spherical_harmonic, time_integration

    units = scales.units
    ds = ERA5Pairs(a.data, [a.year], horizon=a.days, extra=("sp",))
    step_h = ds.step_hours
    lat, lon, lev = ds.lat, ds.lon, np.asarray(ds.levels, dtype=np.float64)
    grid = getattr(spherical_harmonic.Grid, a.grid)()
    vert = sigma_coordinates.SigmaCoordinates(DEFAULT_BOUNDARIES)
    coords = coordinate_systems.CoordinateSystem(grid, vert)
    glon = np.rad2deg(np.asarray(grid.nodal_axes[0]))
    glat = np.rad2deg(np.arcsin(np.asarray(grid.nodal_axes[1])))  # ascending
    specs = primitive_equations.PrimitiveEquationsSpecs.from_si()
    nd = lambda x, u: np.asarray(specs.nondimensionalize(x * u))  # noqa: E731
    dimz = lambda x, u: np.asarray(specs.dimensionalize(x, u).magnitude)  # noqa: E731

    to_g = lambda f: bilinear(f, lat, lon, glat, glon)  # [..., lat, lon] → [..., glat, glon]  # noqa: E731
    to_era = lambda f: bilinear(f, glat, glon, lat, lon)  # noqa: E731
    nodal = lambda f: np.swapaxes(f, -1, -2)  # [..., lat, lon] ⇄ dinosaur's [..., lon, lat]  # noqa: E731

    ref_t = 250.0 * np.ones(vert.layers)
    oro_m = to_g(ds.orog / GRAVITY)
    orography = filtering.exponential_filter(grid, order=2)(grid.to_modal(nodal(nd(oro_m, units.m))))
    eq = primitive_equations.MoistPrimitiveEquations(nd(ref_t, units.degK), orography, coords, specs)
    res_factor = grid.latitude_nodes / 128
    dt_min = a.dt_min or {"T21": 30.0, "T31": 25.0, "T42": 20.0}[a.grid]
    dt = nd(dt_min, units.minute)
    tau = nd(8.6 / (2.4 ** np.log2(res_factor)), units.hour)
    hyper = time_integration.horizontal_diffusion_step_filter(grid, dt=dt, tau=tau, order=2)
    step_fn = time_integration.step_with_filters(time_integration.imex_rk_sil3(eq, dt), [hyper])
    inner = int(round(step_h * 60 / dt_min))
    integrate = jax.jit(time_integration.trajectory_from_step(step_fn, outer_steps=a.days, inner_steps=inner))
    dfi = jax.jit(time_integration.digital_filter_initialization(
        equation=eq, ode_solver=time_integration.imex_rk_sil3, filters=[hyper],
        time_span=nd(6.0, units.hour), cutoff_period=nd(6.0, units.hour), dt=dt))

    ln_p = torch.log(torch.tensor(lev * 100.0))
    ln_sig = torch.log(torch.tensor(vert.centers))

    def encode(x):  # one IC: dict of [L, lat, lon] (sp [lat, lon]) → dinosaur modal state
        sp = to_g(x["sp"])
        tgt = ln_sig[:, None, None] + torch.log(torch.tensor(sp))[None]
        col = lambda f: interp_fixed_source(torch.tensor(to_g(f)).flatten(1), ln_p, tgt.flatten(1))  # noqa: E731
        shape = (vert.layers, *sp.shape)
        t, _, below = col(x["t"])
        t_low = torch.tensor(to_g(x["t"][-1:])).flatten(1) * torch.exp(_EXP * (tgt.flatten(1) - ln_p[-1]))
        t = torch.where(below, t_low, t).reshape(shape).numpy()
        u, v, q = (col(x[k])[0].reshape(shape).numpy() for k in ("u", "v", "q"))
        un, vn = nodal(nd(u, units.m / units.s)), nodal(nd(v, units.m / units.s))
        vor, div = spherical_harmonic.uv_nodal_to_vor_div_modal(grid, un, vn)
        return primitive_equations.State(
            vorticity=vor, divergence=div,
            temperature_variation=grid.to_modal(nodal(nd(t - ref_t[:, None, None], units.degK))),
            log_surface_pressure=grid.to_modal(nodal(np.log(nd(sp, units.pascal))))[None],
            tracers={"specific_humidity": grid.to_modal(nodal(q))},
        )

    def decode(s):  # dinosaur state → dict on ERA5 pressure levels and the 5.625° grid
        u, v = spherical_harmonic.vor_div_to_uv_nodal(grid, s.vorticity, s.divergence)
        tn = np.asarray(grid.to_nodal(s.temperature_variation)) + nd(ref_t, units.degK)[:, None, None]
        qn = np.asarray(grid.to_nodal(s.tracers["specific_humidity"]))
        lnps_nd = np.asarray(grid.to_nodal(s.log_surface_pressure))[0]
        phi = primitive_equations.get_geopotential_on_sigma(
            tn, qn, nodal_orography=np.asarray(grid.to_nodal(orography)), sigma=vert,
            gravity_acceleration=specs.gravity_acceleration, ideal_gas_constant=specs.ideal_gas_constant,
            water_vapor_gas_constant=specs.R_vapor)
        back = lambda f: np.swapaxes(np.asarray(f), -1, -2)  # noqa: E731
        T = torch.tensor(back(dimz(tn, units.degK)))
        Q = torch.tensor(back(qn))
        PHI = torch.tensor(back(dimz(np.asarray(phi), units.m**2 / units.s**2)))
        U = torch.tensor(back(dimz(np.asarray(u), units.m / units.s)))
        V = torch.tensor(back(dimz(np.asarray(v), units.m / units.s)))
        sp = np.exp(lnps_nd) * dimz(1.0, units.pascal)
        sp = back(sp)
        lnps = torch.log(torch.tensor(sp)).flatten()
        L = vert.layers
        flat = lambda f: f.reshape(L, -1)  # noqa: E731
        tgt = ln_p[:, None] - lnps[None]
        t, above, below = interp_fixed_source(flat(T), ln_sig, tgt)
        tv = flat(T) * (1 + 0.6078 * flat(Q))
        ratio = torch.exp(_EXP * (tgt - ln_sig[-1]))
        t = torch.where(below, flat(T)[-1:] * ratio, t)
        z = interp_fixed_source(flat(PHI), ln_sig, tgt)[0]
        z = torch.where(below, flat(PHI)[-1:] + (GRAVITY * tv[-1:] / LAPSE) * (1 - ratio), z)
        z = torch.where(above, flat(PHI)[:1] + R_DRY * tv[:1] * (ln_sig[0] - tgt), z)
        out = {"t": t, "z": z, "q": interp_fixed_source(flat(Q), ln_sig, tgt)[0],
               "u": interp_fixed_source(flat(U), ln_sig, tgt)[0], "v": interp_fixed_source(flat(V), ln_sig, tgt)[0]}
        shape = (len(lev), *sp.shape)
        res = {k: to_era(f.reshape(shape).numpy()) for k, f in out.items()}
        res["sp"] = to_era(sp)
        return res

    w = np.cos(np.deg2rad(lat))[:, None]
    w = w / w.mean()
    # the initial dates of scripts/ito_exchange.py (365-day years: a leap year keeps the same dates)
    ics = np.linspace(0, min(len(ds), 365 - a.days) - 1, a.n_ics).astype(int)
    keys = ("u", "v", "t", "z", "q", "sp")
    sq = {k: np.zeros((a.days, len(lev) if k != "sp" else 1)) for k in keys}
    name = f"dinosaur_{a.grid}" + ("" if a.no_dfi else "+dfi")
    t0 = time.time()
    for n, i in enumerate(ics):
        b = ds[int(i)]
        x0 = {k: b[k][0].numpy().astype(np.float64) for k in keys}
        s0 = encode(x0)
        if not a.no_dfi:
            s0 = dfi(s0)
        d0 = decode(s0)
        _, traj = integrate(s0)
        for k in range(a.days):
            sk = jax.tree_util.tree_map(lambda y, k=k: y[k], traj)
            dk = decode(sk)
            for v in keys:
                pred = x0[v] + (dk[v] - d0[v])
                e = ((pred - b[v][k + 1].numpy()) ** 2 * w).mean(axis=(-2, -1))
                sq[v][k] += np.atleast_1d(e)
        if (n + 1) % 8 == 0:
            print(f"{n + 1}/{len(ics)} ICs {time.time() - t0:.0f}s", flush=True)
    rmse = {}
    for v in keys:
        r = np.sqrt(sq[v] / len(ics))
        if v == "sp":
            rmse["sp"] = r[:, 0].round(3).tolist()
            continue
        for li, p in enumerate(ds.levels):
            rmse[f"{v}{p}"] = r[:, li].round(5).tolist()
    res = {"year": a.year, "n_ics": len(ics), "lead_hours": [step_h * (k + 1) for k in range(a.days)],
           "rmse": {name: rmse}, "settings": {"grid": a.grid, "dt_min": dt_min, "tau_h": 8.6 / (2.4 ** np.log2(res_factor)),
                                              "dfi": not a.no_dfi, "layers": vert.layers, "T_ref": 250.0}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    for v, p in HEADLINE:
        print(f"{v}{p}", [round(x, 3) for x in rmse[f"{v}{p}"]])
    print("sp", rmse["sp"])
    del jnp


if __name__ == "__main__":
    main()
