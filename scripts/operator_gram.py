"""Shared directions and shared budgets of the core's operators (design.md §25, Research Note 02 experiment A).

The core integrates  ẋ = F_dyn + F_hyper + F_clim + F_surf + F_comm + F_Π + F_c  (+ the Itô kick), every F_i a
tangent vector of the state manifold M at x. Two operators can overlap in two different ways:

  direction  ρ_ij = G_ij / √(G_ii G_jj),  G_ij = E_x g_x(F_i, F_j)   (Gram matrix of the tangent vectors)
  budget     the same physical heating supplied by two closures (seen in the mean heating and in the moist
             enthalpy m = c_p T + L q each operator makes or destroys)

The metric g is the moist total-energy norm on the reference column (Ehrendorfer, Errico & Raeder 1999),

  g(a, b) = Σ_l Δσ_l p_r/g ∫ [∇ψ_a·∇ψ_b + ∇χ_a·∇χ_b + c_p/T_r T_a T_b + L²/(c_p T_r) q_a q_b] dA
            + R T_r p_r/g ∫ lnpₛ_a lnpₛ_b dA,

evaluated in the Laplace–Beltrami eigenbasis (∫∇ψ_a·∇ψ_b = Σ ζ̂_a ζ̂_b/μ), so it splits exactly into bands of total
wavenumber n. Condensation moves along (L/c_p ∂_T − ∂_q), whose two parts have the same weight in g.

Each band also gets the anomaly budget ⟨x′, F_i⟩ (W/m²: how fast operator i grows (+) or damps (−) the departure
x′ = x − x̄(season) of ζ, T and ln pₛ from the Π field's seasonal mean) and the moist enthalpy each operator makes,
c_p F_T + L F_q (W/m², global mean and band rms).

Samples: ERA5 2018 daily states and forecast states of a member file (heat_flow layout) at chosen leads; each state
is encoded and balanced as the model does at the start of a day.

  python scripts/operator_gram.py --world 'core6m' --members /home/user/runs/heat/members/v6cvMH.npy \
      --truth /home/user/runs/heat/members/truth_m.npy --leads 1 5 10 --out docs/results/operators/gram.json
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

from ncore.dynamics.moisture import LATENT_HEAT  # noqa: E402
from ncore.dynamics.primitive import CP_DRY, GRAVITY, R_DRY  # noqa: E402
from ncore.forecast import Forecaster, core_v6m  # noqa: E402
from ncore.model.riemann_gcm import day_of_year, daily_insolation  # noqa: E402
from ncore.stochastic.pifield import degrees  # noqa: E402

DATA = "/home/user/data/era5_5p625_daily"
T_R, P_R = 280.0, 1.0e5
BANDS = {"n0": (0, 0), "n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25-40": (25, 40), "n41+": (41, 10**6)}
OPS = ("dyn", "hyper", "clim", "surf", "comm", "pi_src", "pi_state", "cond", "cond_cut")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def unpack(x):
    out = {k: torch.as_tensor(np.ascontiguousarray(x[:, 13 * i:13 * (i + 1)])).float()
           for i, k in enumerate(("u", "v", "t", "z", "q"))}
    out["sp"] = torch.as_tensor(np.ascontiguousarray(x[:, 65])).float()
    return out


class Tangent(dict):
    """A tangent vector: ζ, δ, T, q [B, L, V] and lnps [B, V] (missing parts are zero)."""


def tangent(s, a=None, **kw):
    z = torch.zeros_like(s.temp, dtype=torch.float64)
    t = Tangent(zeta=z, div=z, temp=z, q=z, lnps=torch.zeros_like(s.lnps, dtype=torch.float64))
    if a is not None:
        t.update(zeta=a.zeta.double(), div=a.div.double(), temp=a.temp.double(), q=a.q.double(), lnps=a.lnps.double())
    for k, v in kw.items():
        t[k] = v.double()
    return t


def diff(a, b, dt):
    return Tangent(zeta=(a.zeta.double() - b.zeta.double()) / dt, div=(a.div.double() - b.div.double()) / dt,
                   temp=(a.temp.double() - b.temp.double()) / dt, q=(a.q.double() - b.q.double()) / dt,
                   lnps=(a.lnps.double() - b.lnps.double()) / dt)


class Metric:
    def __init__(self, core):
        self.fwd = core.hm_fwd.double()
        mu = core.hm_mu.double()
        self.deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
        self.inv_mu = torch.where(mu > 1e-20, 1.0 / mu.clamp_min(1e-30), torch.zeros_like(mu))
        self.wl = core.dsigma.double() * P_R / GRAVITY  # kg/m² per layer
        self.masks = {b: ((self.deg >= lo) & (self.deg <= hi)).double() for b, (lo, hi) in BANDS.items()}

    def spec(self, t):
        return {k: t[k] @ self.fwd for k in ("zeta", "div", "temp", "q", "lnps")}

    def band_products(self, a, b):
        """g(a, b) per band and per sample [B, nbands] (J/m² per s² ↔ W²/m² per J/m²: units of energy rate²)."""
        wl = self.wl[None, :, None]
        e = (wl * (a["zeta"] * b["zeta"] + a["div"] * b["div"]) * self.inv_mu
             + wl * (CP_DRY / T_R) * a["temp"] * b["temp"]
             + wl * (LATENT_HEAT**2 / (CP_DRY * T_R)) * a["q"] * b["q"]).sum(1)
        e = e + (R_DRY * T_R * P_R / GRAVITY) * a["lnps"] * b["lnps"]  # [B, M]
        return torch.stack([(e * m).sum(-1) for m in self.masks.values()], -1)


def prepare(model, x, forcings):
    """The balanced core state of the start of a day and the column boundary conditions (as model.forward)."""
    bc = None
    if model.column is not None:
        bc = {"ts": model.column.surface_temperature(model.remap.scalar_to_mesh(x["t2m"])),
              "insolation": daily_insolation(model.mesh_lat, forcings["time"])}
        if model.t_clim_mesh is not None:
            bc["t_ref_p"] = model.t_clim_mesh[day_of_year(forcings["time"]).to(model.t_clim_mesh.device)]
            bc["ln_p"] = model.ln_p_levels
    s0 = model.encode(x)
    s0 = model.balance(s0, model._diabatic_forcing(bc, forcings) if model.init_diabatic else None)
    return s0, bc


def operators(model, s, bc, doy):
    """Tendency (per second) of every operator at state s, as tangent vectors."""
    core = model.core
    dt = model.step_seconds / model.n_substeps
    out = {}
    nu = core.nu
    total = core.tendency(s)
    core.nu = 0.0
    try:
        adiab = core.tendency(s)
    finally:
        core.nu = nu
    out["dyn"] = tangent(s, adiab)
    out["hyper"] = diff(total, adiab, 1.0)
    col = model.column
    t1, _ = col.newtonian(s.temp, s.lnps, dt, bc)
    clim_T = (t1.double() - s.temp.double()) / dt
    cond = model.condensation
    if cond is not None and cond.clim is not None:  # residual closure: the relaxation gives back the conditional mean of the heating
        clim_T = clim_T - cond.clim_rate(doy).double() * cond.lead_scale()
    out["clim"] = tangent(s, temp=clim_T)
    newt = col.opt.newtonian
    col.opt.newtonian = False
    try:
        s_bl = col(s, dt, bc)[0]
    finally:
        col.opt.newtonian = newt
    out["surf"] = diff(s_bl, s, dt)
    if model.commutator is not None:
        tT, tq = model.commutator.tendencies(core, s)
        out["comm"] = tangent(s, temp=tT.double()) if tq is None else tangent(s, temp=tT.double(), q=tq.double())
    else:
        out["comm"] = tangent(s)
    pi = model.pi
    xbar = pi.seasonal(pi.xbar, doy)
    L = pi.L

    rows = getattr(pi, "rows", {"zeta": slice(0, L), "temp": slice(L, 2 * L), "lnps": slice(2 * L, 2 * L + 1)})

    def rates(d):
        dps = torch.exp(s.lnps.double()) * d[:, -1].double()
        dps = dps - core.ops.mean(dps)[..., None]
        return tangent(s, lnps=dps / torch.exp(s.lnps.double()) / 86400.0,
                       **{f: d[:, r] / 86400.0 for f, r in rows.items() if f != "lnps"})

    def as_anomaly(anom):
        return tangent(s, lnps=anom[:, -1], **{f: anom[:, r] for f, r in rows.items() if f != "lnps"})
    out["pi_src"] = rates(pi.source * pi.seasonal(pi.src, doy))
    out["pi_state"] = rates(pi.gain * pi.law(core, pi.pack_state(s) - xbar))
    if cond is None:  # a world without condensation: zero vectors (their ρ is meaningless)
        out["cond"] = out["cond_cut"] = tangent(s)
        return out, as_anomaly(pi.pack_state(s).double() - xbar.double())
    dT, dq = cond.increments(core, s, dt)
    out["cond"] = tangent(s, temp=dT / dt, q=dq / dt)
    lo = (degrees(core.hm_mu, float(core.ops.mesh.radius)) < 6)
    fwd, inv = core.hm_fwd[:, lo].double(), core.hm_inv[lo, :].double()
    dTc = dT.double() - (dT.double() @ fwd) @ inv
    out["cond_cut"] = tangent(s, temp=dTc / dt, q=dq / dt)
    return out, as_anomaly(pi.pack_state(s).double() - xbar.double())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--world", default="core6m", help="spec of the world whose operators are compared "
                    "(its condensation is evaluated with the full heating; 'cond_cut' removes n < 6)")
    ap.add_argument("--members", default="/home/user/runs/heat/members/v6cvMH.npy")
    ap.add_argument("--truth", default="/home/user/runs/heat/members/truth_m.npy")
    ap.add_argument("--times", default="/home/user/runs/heat/members/times.npy")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--member", type=int, default=0)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.world in ("core6m", "core7", "core71"):
        if a.world == "core6m":
            kw = core_v6m(1)
            kw["condensation"] = dict(kw["condensation"], heat_min_degree=0)
        elif a.world == "core7":
            from ncore.forecast import core_v7
            kw = core_v7(1)
        else:
            from ncore.forecast import core_v71
            kw = core_v71(1)
        kw["pi_field"] = dict(kw["pi_field"], noise=0.0)
        kw.pop("energy_exchange", None)
        spec = "core:" + json.dumps(kw)
    else:
        spec = a.world
    fc = Forecaster(a.data, {"w": spec})
    model = fc.models["w"]
    core = model.core
    met = Metric(core)
    mem = np.load(a.members, mmap_mode="r")
    tru = np.load(a.truth, mmap_mode="r")
    t0 = np.load(a.times).astype(np.float64)
    N = mem.shape[0]
    init_dates = [dt.datetime.fromtimestamp(float(t), dt.timezone.utc).date().isoformat() for t in t0]
    x_ic, _ = fc.initial_state(init_dates)  # for the persisted t2m boundary condition
    groups = {}
    for lead in a.leads:
        groups[f"ERA5 d{lead}"] = (tru[:, 0, lead - 1], lead)
        groups[f"model d{lead}"] = (mem[:, a.member, lead - 1], lead)
    nb, no = len(BANDS), len(OPS)
    res = {"bands": list(BANDS), "ops": list(OPS), "world": spec[:200], "metric": "moist total energy, T_r 280 K",
           "init_dates": init_dates, "groups": {}}
    for gname, (arr, lead) in groups.items():
        # the closure acting on the next day: an analysis starts day 1, a forecast state after day L starts day L + 1
        if model.condensation is not None:
            model.condensation.lead = 1 if gname.startswith("ERA5") else lead + 1
        G = torch.zeros(nb, no, no, dtype=torch.float64)
        budget = torch.zeros(nb, no, dtype=torch.float64)
        m_mean = torch.zeros(no, dtype=torch.float64)
        m_band = torch.zeros(nb, no, dtype=torch.float64)
        heat_mean = torch.zeros(no, dtype=torch.float64)
        vecs = {o: [] for o in OPS}
        n = 0
        tg = time.time()
        for i0 in range(0, N, a.batch):
            idx = list(range(i0, min(N, i0 + a.batch)))
            x = unpack(np.asarray(arr[idx]))
            x["t2m"] = x_ic["t2m"][idx]
            times = torch.as_tensor(t0[idx] + 86400.0 * lead, dtype=torch.float64)
            forcings = {"time": times, "cosz_offsets_h": fc.cosz}
            doy = day_of_year(times)
            with torch.no_grad():
                s, bc = prepare(model, x, forcings)
                ops, xp = operators(model, s, bc, doy)
            spc = {o: met.spec(ops[o]) for o in OPS}
            xps = met.spec(xp)
            for i, oi in enumerate(OPS):
                for j, oj in enumerate(OPS[i:], start=i):
                    g = met.band_products(spc[oi], spc[oj]).sum(0)
                    G[:, i, j] += g
                    G[:, j, i] = G[:, i, j]
                budget[:, i] += met.band_products(xps, spc[oi]).sum(0)
                # moist enthalpy made by the operator (W/m², reference column): c_p F_T + L F_q, vertically summed
                mcol = ((CP_DRY * ops[oi]["temp"] + LATENT_HEAT * ops[oi]["q"]) * met.wl[None, :, None]).sum(1)
                hcol = (CP_DRY * ops[oi]["temp"] * met.wl[None, :, None]).sum(1)
                area = core.ops.mass.double()
                m_mean[i] += ((mcol * area).sum(-1) / area.sum()).sum()
                heat_mean[i] += ((hcol * area).sum(-1) / area.sum()).sum()
                mspec = mcol @ met.fwd  # ∫ f g dA = Σ f̂ ĝ
                m_band[:, i] += torch.stack([((mspec**2) * mk).sum(-1) for mk in met.masks.values()], -1).sum(0) \
                    / float(area.sum())
                vecs[oi].append({k: v.float() for k, v in spc[oi].items()})
            n += len(idx)
        # fluctuating part: Gram of departures from the group mean (state dependence, not the shared mean)
        mean = {o: {k: torch.cat([v[k] for v in vecs[o]]).double().mean(0, keepdim=True) for k in vecs[o][0]} for o in OPS}
        Gf = torch.zeros(nb, no, no, dtype=torch.float64)
        dev = {o: {k: torch.cat([v[k] for v in vecs[o]]).double() - mean[o][k] for k in mean[o]} for o in OPS}
        for i, oi in enumerate(OPS):
            for j, oj in enumerate(OPS):
                Gf[:, i, j] = met.band_products(dev[oi], dev[oj]).sum(0)
        Gm = torch.zeros(nb, no, no, dtype=torch.float64)
        for i, oi in enumerate(OPS):
            for j, oj in enumerate(OPS):
                Gm[:, i, j] = met.band_products(mean[oi], mean[oj]).sum(0)

        def corr(M):
            d = torch.sqrt(torch.diagonal(M, dim1=-2, dim2=-1).clamp_min(1e-300))
            return M / (d[..., :, None] * d[..., None, :])
        area_tot = float(core.ops.mass.double().sum())
        res["groups"][gname] = {
            "n": n,
            "rho": corr(G).tolist(), "rho_fluct": corr(Gf).tolist(), "rho_mean": corr(Gm).tolist(),
            "norm_W": {o: (torch.sqrt(torch.diagonal(G, dim1=-2, dim2=-1)[:, i] / n)).tolist()
                       for i, o in enumerate(OPS)},
            "anomaly_budget_W_m2": {o: (budget[:, i] / n / area_tot).tolist() for i, o in enumerate(OPS)},
            "moist_enthalpy_mean_W_m2": {o: float(m_mean[i] / n) for i, o in enumerate(OPS)},
            "heating_mean_W_m2": {o: float(heat_mean[i] / n) for i, o in enumerate(OPS)},
            "moist_enthalpy_rms_W_m2": {o: torch.sqrt(m_band[:, i] / n).tolist() for i, o in enumerate(OPS)},
        }
        log(gname, f"{n} states", f"{time.time() - tg:.0f}s")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    log("saved", a.out)


if __name__ == "__main__":
    main()
