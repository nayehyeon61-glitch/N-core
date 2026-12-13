"""How each term of core v6 changes the integral quantities (mass, circulation, water, heat, energy), design.md §31.

Usage: python scripts/integral_budget.py DATE terms|interface [OUT.json]
Pass A: 10 days continuously on the mesh, every sub-step split into adiabatic dynamics / ∇⁴ dissipation / Π /
column (Newtonian relaxation) / Itô feed / Itô release.  Pass B: the forecast as it runs (daily grid round trip),
the change of the integrals at the grid ↔ mesh interface and at the balance (NNMI) step."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.forecast import Forecaster
from ncore.model.riemann_gcm import day_of_year, daily_insolation, saturation_adjustment
from ncore.dynamics.sigma import SigmaState
torch.set_num_threads(4)
DATE, M, DAYS = sys.argv[1] if len(sys.argv) > 1 else "2018-01-15", 4, 10
MODE = sys.argv[2] if len(sys.argv) > 2 else "terms"
OUT = sys.argv[3] if len(sys.argv) > 3 else f"integral_{MODE}_{DATE}.json"
fc = Forecaster(os.environ.get("NCORE_DATA", "/home/user/data/era5_5p625_daily"), {"v6": f"core6x{M}"})
m = fc.models["v6"]; core = m.core
from ncore.dynamics.sigma import CP_DRY, GRAVITY
G, CP = GRAVITY, CP_DRY
area = core.ops.mass.double(); A = float(area.sum()); dsig = core.dsigma.double(); orog = core.orography.double()

def Q(s):
    ps = torch.exp(s.lnps.double()); dm = ps[:, None, :] * dsig[:, None] / G
    psi, chi = core.streamfunctions(s); ke = core.ops.kinetic_energy(psi, chi).double()
    z, d = s.zeta.double(), s.div.double()
    return {"mass": (ps * area).sum(-1) / G, "water": (dm * s.q.double() * area).sum((-1, -2)),
            "heat": CP * (dm * s.temp.double() * area).sum((-1, -2)), "ke": (dm * ke * area).sum((-1, -2)),
            "pes": (orog * ps * area).sum(-1) / G,
            "circ": (z * area).sum(-1), "circ_abs": (z.abs() * area).sum(-1),
            "divi": (d * area).sum(-1), "div_abs": (d.abs() * area).sum(-1)}

KEYS = ("mass", "water", "heat", "ke", "pes", "circ", "divi")
def diff(a, b): return {k: b[k] - a[k] for k in KEYS}
def add(acc, name, d):
    acc.setdefault(name, {k: torch.zeros_like(v) for k, v in d.items()})
    for k in d: acc[name][k] = acc[name][k] + d[k]

x0, t0 = fc.initial_state([DATE]); x0 = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}
t0 = t0.double().repeat_interleave(M, 0)

def bc_of(x, time):
    bc = {"ts": m.column.surface_temperature(m.remap.scalar_to_mesh(x["t2m"])), "insolation": daily_insolation(m.mesh_lat, time)}
    if m.t_clim_mesh is not None:
        bc["t_ref_p"] = m.t_clim_mesh[day_of_year(time).to(m.t_clim_mesh.device)]; bc["ln_p"] = m.ln_p_levels
    return bc

assert m.heat is None and m.commutator is None and m.condensation is None and m.physics is None
print("mass_fixer", core.mass_fixer, "energy_fixer", core.energy_fixer, "scheme", m.time_scheme, "flux", core.flux_continuity,
      "latent", getattr(m.pi, "latent", None), "nsub", m.n_substeps, flush=True)
stepper = core.step_imex_mass if core.flux_continuity else core.step_imex


def run_terms():
    """10 days on the mesh, every sub-step split into adiabatic dynamics / ∇⁴ / Π / column / Itô feed / release."""
    global acc
    torch.manual_seed(0); m.exchange.reset(); m.pi.reset()
    with torch.no_grad():
        f0 = {"time": t0, "cosz_offsets_h": fc.cosz}
        bc = bc_of(x0, t0)
        s = m.encode(x0); s = m.balance(s, m._diabatic_forcing(bc, f0) if m.init_diabatic else None)
        q_start = Q(s); acc = {}; daily = []
        nu = core.nu; dt = m.step_seconds / m.n_substeps
        for day in range(DAYS):
            time = t0 + 86400.0 * day; bc = bc_of(x0, time); doy = day_of_year(time)
            forcing = core.pi.forcing(core, s, doy, m.step_seconds, m.n_substeps, extra=None)
            column = lambda s_, dt_: m.column(s_, dt_, bc)[0]
            for _ in range(m.n_substeps):
                forcing.begin_step(core, s, dt)
                a = Q(s); s = m.exchange.feed(core, s, dt); b = Q(s); add(acc, "ito_feed", diff(a, b))
                core.nu = 0.0
                try:
                    s_ad = stepper(s, dt, None)
                finally:
                    core.nu = nu
                s_dy = stepper(s, dt, None); s_fu = stepper(s, dt, forcing)
                q_ad, q_dy, q_fu = Q(s_ad), Q(s_dy), Q(s_fu)
                add(acc, "dyn_adiabatic", diff(b, q_ad)); add(acc, "dyn_hyperdiff", diff(q_ad, q_dy)); add(acc, "pi", diff(q_dy, q_fu))
                s_begin = s; s = s_fu
                s_pre = s; s = column(s, dt); m.exchange.feed_column(core, s_pre, s); c = Q(s); add(acc, "column", diff(q_fu, c))
                if hasattr(forcing, "end_step"):
                    s = forcing.end_step(core, s_begin, s, dt); e = Q(s); add(acc, "pi_end", diff(c, e)); c = e
                s = m.exchange.release(core, s, dt); r = Q(s); add(acc, "ito_release", diff(c, r))
            qd = Q(s); daily.append({k: float(((qd[k] - q_start[k]) / (q_start[k] if k in ("mass", "water") else 1)).abs().max())
                                     for k in ("mass", "water")})
            print("A day", day + 1, daily[-1], "finite", bool(torch.isfinite(s.temp).all()), flush=True)
        q_end = Q(s)
        res_book = m.exchange.budget(core, s)

    sec = DAYS * 86400.0
    out = {"date": DATE, "members": M, "days": DAYS, "terms": {}}
    M0, W0 = q_start["mass"], q_start["water"]
    for name, d in acc.items():
        out["terms"][name] = {
            "mass_rel": d["mass"].div(M0).tolist(), "water_rel": d["water"].div(W0).tolist(),
            "heat_Wm2": (d["heat"] / A / sec).tolist(), "ke_Wm2": (d["ke"] / A / sec).tolist(), "pes_Wm2": (d["pes"] / A / sec).tolist(),
            "energy_Wm2": ((d["heat"] + d["ke"] + d["pes"]) / A / sec).tolist(),
            "circ_rel_max": float((d["circ"].abs() / q_start["circ_abs"]).max()), "div_rel_max": float((d["divi"].abs() / q_start["div_abs"]).max())}
    tot = diff(q_start, q_end)
    out["total"] = {"mass_rel": tot["mass"].div(M0).tolist(), "water_rel": tot["water"].div(W0).tolist(),
                    "energy_Wm2": ((tot["heat"] + tot["ke"] + tot["pes"]) / A / sec).tolist(),
                    "circ_rel_max_end": float((q_end["circ"].abs() / q_end["circ_abs"]).max()),
                    "circ_rel_max_start": float((q_start["circ"].abs() / q_start["circ_abs"]).max())}
    out["reservoir_Jm2"] = {k: np.asarray(v).tolist() for k, v in res_book.items()}
    out["daily_drift"] = daily
    json.dump(out, open(OUT, "w"), indent=1)
    for name, t in out["terms"].items():
        print(f"{name:14s} mass {np.mean(t['mass_rel']):+.2e} water {np.mean(t['water_rel']):+.2e} heat {np.mean(t['heat_Wm2']):+.3f} "
              f"ke {np.mean(t['ke_Wm2']):+.3f} pes {np.mean(t['pes_Wm2']):+.3f} E {np.mean(t['energy_Wm2']):+.3f} circ {t['circ_rel_max']:.1e} div {t['div_rel_max']:.1e}")
    print("TOTAL", {k: (np.mean(v) if isinstance(v, list) else v) for k, v in out["total"].items()})
    print("RES", {k: np.round(np.mean(v), 3) for k, v in out["reservoir_Jm2"].items() if np.ndim(v) <= 1})


def run_interface():
    """The forecast as it runs: the change the mesh makes in a day vs the change the grid receives (re-encoded)."""
    torch.manual_seed(0); m.exchange.reset(); m.pi.reset()
    lat = torch.as_tensor(np.asarray(fc.lat), dtype=torch.float64); wlat = torch.cos(torch.deg2rad(lat)); wlat = wlat / wlat.sum()
    def grid_ps(x): return (x["sp"].double().mean(-1) * wlat).sum(-1)  # [B] global-mean pₛ on the grid
    rows = []; qs = []; x = x0; p0 = grid_ps(x0)
    with torch.no_grad():
        prev_end = None
        for day in range(DAYS):
            time = t0 + 86400.0 * day; f = {"time": time, "cosz_offsets_h": fc.cosz}; bc = bc_of(x, time)
            s_enc = m.encode(x); q_enc = Q(s_enc)
            s0 = m.balance(s_enc, m._diabatic_forcing(bc, f) if m.init_diabatic else None); q_bal = Q(s0)
            column = lambda s_, dt_: m.column(s_, dt_, bc)[0]
            s1 = core.integrate(s0, m.step_seconds, m.n_substeps, forcing=None, noise=None, column=column,
                                scheme=m.time_scheme, doy=day_of_year(time), exchange=m.exchange)
            q_end = Q(s1)
            inc = m.to_grid_increment(m.diagnose(s0), m.diagnose(s1))
            y = {k: x[k] + inc[k] for k in m.variables}; y["t2m"] = x["t2m"]; y["q"] = y["q"].clamp_min(0)
            if m.saturation_adjustment:
                y["q"], y["t"] = saturation_adjustment(y["q"], y["t"], m.p_levels, q_max=m.q_max)
            y.setdefault("sp", x["sp"])
            r = {"day": day + 1,
                 "mesh_day_mass": float(((q_end["mass"] - q_bal["mass"]) / q_bal["mass"]).abs().mean()),
                 "balance_mass": float(((q_bal["mass"] - q_enc["mass"]) / q_enc["mass"]).abs().mean()),
                 "interface_mass": None if prev_end is None else float(((q_enc["mass"] - prev_end["mass"]) / prev_end["mass"]).abs().mean()),
                 "interface_water": None if prev_end is None else float(((q_enc["water"] - prev_end["water"]) / prev_end["water"]).abs().mean()),
                 "mesh_day_water": float(((q_end["water"] - q_bal["water"]) / q_bal["water"]).abs().mean()),
                 "interface_energy_Wm2": None if prev_end is None else float((((q_enc["heat"] + q_enc["ke"] + q_enc["pes"]) - (prev_end["heat"] + prev_end["ke"] + prev_end["pes"])) / A / 86400).mean()),
                 "interface_ke_Wm2": None if prev_end is None else float(((q_enc["ke"] - prev_end["ke"]) / A / 86400).mean()),
                 "grid_ps_drift": float(((grid_ps(y) - p0) / p0).abs().mean()),
                 "sp_in_vars": "sp" in m.variables}
            rows.append(r)
            qs.append({k: {kk: vv.clone() for kk, vv in d.items()} for k, d in (("enc", q_enc), ("bal", q_bal), ("end", q_end))})
            prev_end = q_end; x = y
        # the change the grid receives (re-encoded) minus the change the mesh made, per day
        E = lambda q: q["heat"] + q["ke"] + q["pes"]
        for k in range(DAYS - 1):
            a, b = qs[k], qs[k + 1]
            got = {n: b["enc"][n] - a["enc"][n] for n in ("mass", "water", "heat", "ke", "pes")}
            made = {n: a["end"][n] - a["bal"][n] for n in ("mass", "water", "heat", "ke", "pes")}
            rows[k]["made_mass_rel"] = float((made["mass"] / a["bal"]["mass"]).mean()); rows[k]["got_mass_rel"] = float((got["mass"] / a["enc"]["mass"]).mean())
            rows[k]["made_water_rel"] = float((made["water"] / a["bal"]["water"]).mean()); rows[k]["got_water_rel"] = float((got["water"] / a["enc"]["water"]).mean())
            for n in ("heat", "ke", "pes"):
                rows[k][f"made_{n}_Wm2"] = float((made[n] / A / 86400).mean()); rows[k][f"got_{n}_Wm2"] = float((got[n] / A / 86400).mean())
            rows[k]["made_E_Wm2"] = sum(rows[k][f"made_{n}_Wm2"] for n in ("heat", "ke", "pes")); rows[k]["got_E_Wm2"] = sum(rows[k][f"got_{n}_Wm2"] for n in ("heat", "ke", "pes"))
            print({kk: (round(v, 9) if isinstance(v, float) else v) for kk, v in rows[k].items() if kk.startswith(("made", "got", "day", "grid"))}, flush=True)
    json.dump(rows, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    run_terms() if MODE == "terms" else run_interface()
