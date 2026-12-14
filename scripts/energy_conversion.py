"""Energy conversion structure of temperature, water vapour, wind and the sun (design.md §27.1).

The reservoirs are the parts of the moist total energy (the metric g of §25, Ehrendorfer, Errico & Raeder 1999):
kinetic energy of the rotational and the divergent wind (KE_rot, KE_div), available potential energy (APE, from T),
latent energy (LE, from q) and surface pressure (PS). On ERA5 states of a year every operator F_i of a core is
evaluated as in §25 and its work on each reservoir is split by band of total wavenumber n:

  anomaly work   ⟨x′_r, F_i,r⟩_g   (W/m²): how fast F_i grows (+) or damps (−) the departure of reservoir r from the
                 seasonal mean (x′ = x − x̄(season) of all five fields, x̄ fitted on 2015–2017),
  total work     ⟨x_r, F_i,r⟩_g on the full state (n ≥ 1): for T the generation of the APE of the whole state, the
                 differential heating that keeps the equator–pole gradient (the work of the sun on the mean state),

and the observed one-day tendency of the reservoirs (centred difference of the analyses) is split the same way.

Observed conversions, ERA5 itself (pressure levels, no model):

  C(APE→KE) = −Σ_l (R/p_l) ⟨ω_l, T_l⟩ Δp_l/g  per band, with the analysed ω and with the continuity ω of the analysed
              winds (what the core's dry dynamics would do with them),
  latent    column heating L·P (24 h precipitation) and its APE generation G_L = ⟨(L·P), T_φ⟩/T_r, T_φ the
            temperature weighted with the model's mean condensation profile (the same profile for the model's own
            condensation on the same states, so the two are comparable),
  surface   evaporation and sensible heat (ERA5 surface fluxes) against the core's surface operator,
  sun       daily insolation at the top (computed): the radiative fluxes of the WeatherBench2 copies of ERA5 are empty,
            so the net radiation is only seen as the residual of the budgets.

  python scripts/energy_conversion.py --world core71 --n-dates 24 --out docs/results/lagrangian/conversion_era5.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import heat_flow as hf  # noqa: E402
from operator_gram import Metric, diff, operators, prepare, tangent  # noqa: E402

from ncore.dynamics.moisture import LATENT_HEAT  # noqa: E402
from ncore.dynamics.primitive import CP_DRY, GRAVITY, R_DRY  # noqa: E402
from ncore.forecast import Forecaster  # noqa: E402
from ncore.model.riemann_gcm import daily_insolation  # noqa: E402
from ncore.stochastic.pifield import ALL_FIELDS, fit_seasonal, season_basis  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25-40": (25, 40), "n41+": (41, 10**6)}
RES = {"zeta": "KE_rot", "div": "KE_div", "temp": "APE", "q": "LE", "lnps": "PS"}
T_R, P_R = 280.0, 1.0e5


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Zonal:
    """Zonal mean on the mesh (area-weighted means over 32 latitude belts, broadcast back): an orthogonal projection
    for the area inner product. Z x is the part invariant under rotation about the Earth's axis (the reduced space of
    the S¹ symmetry, Marsden–Weinstein), x − Z x the eddies (its fibres)."""

    def __init__(self, core, lat_deg):
        area = core.ops.mass.double()
        bins = np.digitize(np.asarray(lat_deg).reshape(-1), np.linspace(-90, 90, 33))
        V = area.shape[0]
        Z = torch.zeros(V, V, dtype=torch.float64)
        for b in np.unique(bins):
            idx = torch.as_tensor(np.where(bins == b)[0])
            w = area[idx] / area[idx].sum()
            Z[idx[:, None], idx[None, :]] = w[None, :].expand(len(idx), len(idx))
        self.ZT = Z.T.contiguous()

    def __call__(self, t, part):
        if part == "all":
            return t
        out = type(t)()
        for k, v in t.items():
            z = v.double() @ self.ZT
            out[k] = z if part == "zonal" else v.double() - z
        return out


PARTS = ("all", "zonal", "eddy")


def field_products(met: Metric, a, b) -> dict:
    """g(a, b) per field (reservoir) and band, summed over the batch: {field: [nbands]} (J/m² · area / s)."""
    wl = met.wl[None, :, None]
    sa, sb = met.spec(a), met.spec(b)
    per = {"zeta": (wl * sa["zeta"] * sb["zeta"] * met.inv_mu).sum(1),
           "div": (wl * sa["div"] * sb["div"] * met.inv_mu).sum(1),
           "temp": (wl * (CP_DRY / T_R) * sa["temp"] * sb["temp"]).sum(1),
           "q": (wl * (LATENT_HEAT**2 / (CP_DRY * T_R)) * sa["q"] * sb["q"]).sum(1),
           "lnps": (R_DRY * T_R * P_R / GRAVITY) * sa["lnps"] * sb["lnps"]}
    return {f: torch.stack([(e * met.band_mask[k]).sum() for k in BANDS]) for f, e in per.items()}


def seasonal_mean(fc, model, years, every, cache):
    """Annual mean and first harmonic of the five encoded fields, from the analyses of ``years`` (cached)."""
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    dates = [dt.date(y, 1, 1) + dt.timedelta(days=i) for y in years for i in range(0, 365, every)]
    xs, doys = [], []
    for i in range(0, len(dates), 16):
        dd = dates[i:i + 16]
        x, _ = fc.initial_state([d.isoformat() for d in dd])
        s = model.encode(x)
        xs.append(torch.cat([s.zeta, s.div, s.temp, s.q, s.lnps.unsqueeze(-2)], -2).double())
        doys += [d.timetuple().tm_yday - 1 for d in dd]
    coef = fit_seasonal(torch.cat(xs), torch.tensor(doys))
    torch.save(coef, cache)
    log(f"seasonal mean of the five fields from {len(dates)} analyses → {cache}")
    return coef


def as_tangent(s, packed):
    L = s.temp.shape[-2]
    return tangent(s, zeta=packed[:, :L], div=packed[:, L:2 * L], temp=packed[:, 2 * L:3 * L], q=packed[:, 3 * L:4 * L],
                   lnps=packed[:, -1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/era5_5p625_daily")
    ap.add_argument("--world", default="core71")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-dates", type=int, default=24)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cache", default="/home/user/runs/lagrangian/xbar5.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    fc = Forecaster(a.data, {"w": a.world})
    model = fc.models["w"]
    core = model.core
    met = Metric(core)
    met.band_mask = {k: ((met.deg >= lo) & (met.deg <= hi)).double() for k, (lo, hi) in BANDS.items()}
    area = float(core.ops.mass.double().sum())
    coef = seasonal_mean(fc, model, [2015, 2016, 2017], 4, a.cache)
    zon = Zonal(core, np.degrees(np.asarray(model.mesh_lat)))

    y = a.year
    nday = (dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days
    days = np.linspace(1, nday - 2, a.n_dates).round().astype(int).tolist()
    grid = {v: np.load(os.path.join(a.data, str(y), f"{v}.npy"), mmap_mode="r")
            for v in ("u", "v", "t", "sp", "w", "tp24", "slhf", "sshf")}
    lev = hf.LEV * 100.0
    dp = np.gradient(lev)  # Pa, layer thickness about each level
    deg = met.deg
    fwd = core.hm_fwd.double()

    names = None
    anom, total = {}, {}
    obs = {k: np.zeros(len(BANDS)) for k in ("C_era5", "C_cont", "C_model", "GL_era5", "GL_model", "GSH_era5", "GSH_model",
                                              "LE_era5_sink", "LE_model_sink")}
    sums = {k: 0.0 for k in ("LP_era5", "LP_model", "E_era5", "E_model", "SH_era5", "SH_model", "clim_heat", "cond_heat",
                             "pi_src_heat", "comm_heat", "insolation")}
    corr = {k: np.zeros(3) for k in ("LP", "E", "SH", "clim_vs_insolation")}
    prof = None
    n = 0
    for i0 in range(0, len(days), a.batch):
        dd = days[i0:i0 + a.batch]
        dates = [dt.date(y, 1, 1) + dt.timedelta(days=d) for d in dd]
        x0, t0 = fc.initial_state([d.isoformat() for d in dates])
        xm, _ = fc.initial_state([(d - dt.timedelta(days=1)).isoformat() for d in dates])
        xp, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dates])
        if getattr(model, "condensation", None) is not None:
            model.condensation.lead = 0
        doy = torch.tensor([d.timetuple().tm_yday - 1 for d in dates])
        s0, bc = prepare(model, x0, {"time": t0, "cosz_offsets_h": fc.cosz})
        ops, _ = operators(model, s0, bc, doy)
        ops["obs"] = diff(model.encode(xp), model.encode(xm), 2 * 86400.0)
        names = list(ops)
        packed = torch.cat([s0.zeta, s0.div, s0.temp, s0.q, s0.lnps.unsqueeze(-2)], -2).double()
        xbar = torch.einsum("ns,spv->npv", season_basis(doy).double(), coef.double())
        xa, xf = as_tangent(s0, packed - xbar), as_tangent(s0, packed)
        for o, F in ops.items():
            for part in PARTS:
                for f, v in field_products(met, zon(xa, part), zon(F, part)).items():
                    anom.setdefault(part, {}).setdefault(o, {}).setdefault(f, torch.zeros(len(BANDS), dtype=torch.float64))
                    anom[part][o][f] += v
                for f, v in field_products(met, zon(xf, part), zon(F, part)).items():
                    total.setdefault(part, {}).setdefault(o, {}).setdefault(f, torch.zeros(len(BANDS), dtype=torch.float64))
                    total[part][o][f] += v

        # ---- observed conversions on the pressure levels (ERA5 alone)
        g = {k: np.asarray(grid[k][dd], np.float64) for k in grid}
        w_cont = hf.omega(g["u"], g["v"], g["sp"])
        above = lev[:, None, None] < g["sp"][:, None] - 1000.0

        def modes(f):  # [N, (L,) 32, 64] → mesh → mode coefficients
            t = torch.as_tensor(f, dtype=torch.float32)
            sh = t.shape
            m = model.remap.scalar_to_mesh(t.reshape(-1, *sh[-2:])).double()
            return (m @ fwd).reshape(*sh[:-2], -1)

        def bands_of(prod):  # [..., M] → [nbands]
            return np.array([float((prod * ((deg >= lo) & (deg <= hi)).double()).sum()) for lo, hi in BANDS.values()])

        th = modes(np.where(above, g["t"], 0.0))
        wt = torch.as_tensor(-(R_DRY / lev)[None, :, None] * (dp / GRAVITY)[None, :, None])
        obs["C_era5"] += bands_of(wt * modes(np.where(above, g["w"], 0.0)) * th)
        obs["C_cont"] += bands_of(wt * modes(np.where(above, w_cont, 0.0)) * th)

        # the core's own conversion on the σ levels: −Σ_l Δm_l R ⟨T_l, (ω/p)_l⟩ (the κTω/p term of its T equation)
        psi, chi = core.streamfunctions(s0)
        om_p = core.vertical(s0, psi, chi)[2].double()
        dm0 = (torch.exp(s0.lnps.double())[:, None] * core.dsigma.double()[None, :, None] / GRAVITY)
        obs["C_model"] += bands_of(-R_DRY * (s0.temp.double() @ fwd) * ((dm0 * om_p) @ fwd))

        # latent heating: ERA5 L·P and the core's condensation on the same states, both with one vertical profile
        dT, dq = model.condensation.increments(core, s0, model.step_seconds / model.n_substeps)
        dtc = model.step_seconds / model.n_substeps
        dm = (torch.exp(s0.lnps.double())[:, None] * core.dsigma.double()[None, :, None] / GRAVITY)  # kg/m² [N, L, V]
        heat_l = CP_DRY * dm * dT.double() / dtc  # W/m² per layer
        col_model = heat_l.sum(1)  # [N, V]
        if prof is None:
            pr = heat_l.sum((0, 2))
            prof = (pr / pr.sum()).clamp_min(0)
            prof = prof / prof.sum()
        t_phi = (s0.temp.double() * prof[None, :, None]).sum(1)  # [N, V]
        tphi_h = t_phi @ fwd
        lp = torch.as_tensor(model.remap.scalar_to_mesh(torch.as_tensor(g["tp24"] * 1000.0 / 86400.0 * LATENT_HEAT,
                                                                         dtype=torch.float32))).double()
        obs["GL_era5"] += bands_of((lp @ fwd) * tphi_h / T_R)
        obs["GL_model"] += bands_of((col_model @ fwd) * tphi_h / T_R)
        # surface: ERA5 fluxes are positive downward; the surface operator's column tendencies
        evap = model.remap.scalar_to_mesh(torch.as_tensor(-g["slhf"], dtype=torch.float32)).double()  # W/m², L·E
        sh = model.remap.scalar_to_mesh(torch.as_tensor(-g["sshf"], dtype=torch.float32)).double()
        surf = ops["surf"]
        e_model = (LATENT_HEAT * dm * surf["q"]).sum(1)
        sh_model = (CP_DRY * dm * surf["temp"]).sum(1)
        t_low = s0.temp.double()[:, -3:].mean(1) @ fwd  # lowest three layers: where the surface heat goes
        obs["GSH_era5"] += bands_of((sh @ fwd) * t_low / T_R)
        obs["GSH_model"] += bands_of((sh_model @ fwd) * t_low / T_R)
        # the sink of latent energy by precipitation (q weighted with the same profile)
        q_phi = (s0.q.double() * prof[None, :, None]).sum(1) @ fwd
        obs["LE_era5_sink"] += bands_of(-(lp @ fwd) * q_phi * LATENT_HEAT / (CP_DRY * T_R))
        obs["LE_model_sink"] += bands_of(-(col_model @ fwd) * q_phi * LATENT_HEAT / (CP_DRY * T_R))

        wa = (core.ops.mass.double() / area)[None]
        ins = daily_insolation(model.mesh_lat, t0).double()
        clim_col = (CP_DRY * dm * ops["clim"]["temp"]).sum(1)
        for k, (f1, f2) in {"LP": (lp, col_model), "E": (evap, e_model), "SH": (sh, sh_model),
                            "clim_vs_insolation": (ins - (ins * wa).sum(-1, keepdim=True), clim_col)}.items():
            a1, a2 = f1 - (f1 * wa).sum(-1, keepdim=True), f2 - (f2 * wa).sum(-1, keepdim=True)
            corr[k] += [float((a1 * a2 * wa).sum()), float((a1 * a1 * wa).sum()), float((a2 * a2 * wa).sum())]
        for k, f in {"LP_era5": lp, "LP_model": col_model, "E_era5": evap, "E_model": e_model, "SH_era5": sh,
                     "SH_model": sh_model, "clim_heat": clim_col,
                     "cond_heat": (CP_DRY * dm * ops["cond"]["temp"]).sum(1),
                     "pi_src_heat": (CP_DRY * dm * ops["pi_src"]["temp"]).sum(1),
                     "comm_heat": (CP_DRY * dm * ops["comm"]["temp"]).sum(1), "insolation": ins}.items():
            sums[k] += float((f * wa).sum())
        n += len(dd)
        log(f"{n}/{len(days)} dates")

    res = {"world": a.world, "year": y, "dates": n, "bands": list(BANDS), "reservoirs": RES,
           "units": "W/m² (area mean); anomaly_work[op][reservoir] per band",
           "anomaly_work": {p: {o: {RES[f]: (v / n / area).tolist() for f, v in anom[p][o].items()} for o in names}
                            for p in PARTS},
           "total_work": {p: {o: {RES[f]: (v / n / area).tolist() for f, v in total[p][o].items()} for o in names}
                          for p in PARTS},
           "observed": {k: (v / n / area).tolist() for k, v in obs.items()},
           "global_mean_W_m2": {k: v / n for k, v in sums.items()},
           "pattern_corr": {k: v[0] / np.sqrt(v[1] * v[2]) for k, v in corr.items()},
           "pattern_rms_ratio_model_to_era5": {k: float(np.sqrt(v[2] / v[1])) for k, v in corr.items()},
           "condensation_profile": prof.tolist() if prof is not None else None}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    log("saved", a.out)
    for k in ("C_era5", "C_cont", "GL_era5", "GL_model"):
        log(k, [round(x, 3) for x in res["observed"][k]])
    log("global means", {k: round(v, 2) for k, v in res["global_mean_W_m2"].items()})


if __name__ == "__main__":
    main()
