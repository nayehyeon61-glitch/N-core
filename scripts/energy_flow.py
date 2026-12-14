"""Where the kinetic energy goes, per total wavenumber n, in the vertex core and the two-manifold core (design.md §39).

For each date: the analysis and two cores (``corer`` = every variable at A's vertices, ``cored`` = wind on the rhombi,
vorticity at B) run 10 days. Every day, at the mesh state where the day ends, per degree n ≤ 40 (harmonics fitted at
A's 2,562 vertices, all σ layers mass-weighted, J/m²):

* KE_n = ½ a² Σ_m (ζ_nm² + δ_nm²) / (n(n+1)), the kinetic energy of the mesh state;
* D_n = −a² Σ_m (ζ_nm f^ζ_nm + δ_nm f^δ_nm) / (n(n+1)), the loss to the ∇⁴ terms (W/m², loss > 0);
* C_n = −(KE_n after one sub-step of the column physics − KE_n) / Δt, the loss to the column (surface drag; W/m²).

The analysis is read by each world's own input map, so the ratio KE_n / KE_n(analysis) compares like with like. The
change of KE_n from one day to the next plus the ∇⁴ and column losses over that day (trapezoid of the two ends) is what
the dynamics did to band n: transfer between degrees and conversion from potential energy (summed over n, the
conversion alone).

    python scripts/energy_flow.py OUT.json 2018-01-01 2018-03-12 ...
    python scripts/energy_flow.py --summary RUN.json SUMMARY.json     per band, mean over the dates
"""
from __future__ import annotations

import datetime as _dt
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from scripts.dual_weakness import real_basis  # noqa: E402

DAYS = int(__import__("os").environ.get("EF_DAYS", "10"))


def main(out: str, dates: list[str]) -> None:
    import torch

    from ncore.forecast import Forecaster, core_d, core_r
    torch.set_grad_enabled(False)
    fc = Forecaster("data/era5_5p625_daily", {"corer": "core:" + json.dumps(core_r()), "cored": "core:" + json.dumps(core_d())})
    m0 = fc.models["corer"]
    a = float(m0.mesh.radius)
    B, deg = real_basis(m0.mesh.xyz / m0.mesh.radius, 40)
    P = np.linalg.pinv(B)
    wdeg = a * a / np.maximum(deg * (deg + 1.0), 1.0)

    def kinematics(name, s):
        core = fc.models[name].core
        if hasattr(core, "PEROT"):
            z, d = core.V2C(core.CURL(s.u)), core.DIV(s.u)
            f_u, _ = core.hyper_forcing(s)
            fz, fd = core.V2C(core.CURL(f_u)), core.DIV(f_u)
            w = np.diff(np.asarray(core.sigma_boundaries)) if hasattr(core, "sigma_boundaries") else core.dsigma.numpy()
        else:
            z, d = s.zeta, s.div
            fz, fd, _ = core.hyper_forcing(s)
            w = np.diff(np.asarray(core.sigma_boundaries)) if hasattr(core, "sigma_boundaries") else core.dsigma.numpy()
        w = np.asarray(w, dtype=np.float64) * 1e5 / 9.81
        cz, cd = z[0].double().numpy() @ P.T, d[0].double().numpy() @ P.T
        gz, gd = fz[0].double().numpy() @ P.T, fd[0].double().numpy() @ P.T
        ke = 0.5 * (cz ** 2 + cd ** 2) * wdeg / (4 * np.pi)
        loss = -(cz * gz + cd * gd) * wdeg / (4 * np.pi)
        per = lambda x: np.array([(w[:, None] * x[:, deg == n]).sum() for n in range(41)])  # noqa: E731
        return per(ke).tolist(), per(loss).tolist()

    def column_loss(name, s, x, t):
        m = fc.models[name]
        if m.column is None:
            return [0.0] * 41
        tt = torch.as_tensor([t], dtype=torch.float64)
        bc = {"ts": m.column.surface_temperature(m.remap.scalar_to_mesh(x["t2m"])),
              "insolation": m_insolation(m, tt)}
        if m.t_clim_mesh is not None:
            from ncore.model.riemann_gcm import day_of_year
            bc["t_ref_p"] = m.t_clim_mesh[day_of_year(tt).to(m.t_clim_mesh.device)]
            bc["ln_p"] = m.ln_p_levels
        dt = m.step_seconds / m.n_substeps
        k0 = np.asarray(kinematics(name, s)[0])
        k1 = np.asarray(kinematics(name, m.column(s, dt, bc)[0])[0])
        return (-(k1 - k0) / dt).tolist()

    def m_insolation(m, tt):
        from ncore.model import riemann_gcm as rg
        return rg.daily_insolation(m.mesh_lat, tt)

    res = {"dates": dates, "days": DAYS, "ke": {}, "loss": {}, "column": {}, "ke_analysis": {}}
    for name in ("corer", "cored"):
        res["ke"][name], res["loss"][name], res["ke_analysis"][name], res["column"][name] = [], [], [], []
    for d in dates:
        x0, t0 = fc.initial_state(d)
        for name in ("corer", "cored"):
            m = fc.models[name]
            m._last = None
            s = m.balance(m.encode(x0), None)
            ke, lo = kinematics(name, s)
            kes, los, cols = [ke], [lo], [column_loss(name, s, x0, float(t0))]
            st = x0
            for k in range(DAYS):
                st = m(st, {"time": t0 + 86400.0 * k, "cosz_offsets_h": fc.cosz})
                ke, lo = kinematics(name, m._last[1])
                kes.append(ke)
                los.append(lo)
                cols.append(column_loss(name, m._last[1], st, float(t0) + 86400.0 * (k + 1)))
            kas = []
            for k in range(DAYS + 1):
                dk = (_dt.datetime.strptime(d, "%Y-%m-%d") + _dt.timedelta(days=k)).strftime("%Y-%m-%d")
                xk, _ = fc.initial_state(dk)
                kas.append(kinematics(name, m.balance(m.encode(xk), None))[0])
            res["ke"][name].append(kes)
            res["loss"][name].append(los)
            res["column"][name].append(cols)
            res["ke_analysis"][name].append(kas)
            r = [sum(kes[i][13:25]) / sum(kas[i][13:25]) for i in (0, 1, 3, 5, 10) if i <= DAYS]
            p = [sum(kes[i][1:6]) / sum(kas[i][1:6]) for i in (0, 1, 3, 5, 10) if i <= DAYS]
            print(d, name, "KE ratio n13-24 d0/1/3/5/10", np.round(r, 2), "n1-5", np.round(p, 2),
                  "loss W/m² n1-12 / n13-40 d0", round(sum(los[0][1:13]), 3), round(sum(los[0][13:]), 3),
                  "column W/m² d0 / d5", round(sum(cols[0][1:]), 3), round(sum(cols[min(5, DAYS)][1:]), 3), flush=True)
    json.dump(res, open(out, "w"))


BANDS = {"n1-5": (1, 6), "n6-12": (6, 13), "n13-24": (13, 25), "n25-40": (25, 41)}


def summarize(path: str, out: str) -> dict:
    """Per band and day (mean over the dates): KE / analysis, the ∇⁴ and column losses (W/m²), the day-mean change
    dKE/dt and the dynamics' share dKE/dt + losses (W/m², trapezoid of the losses at the two ends of the day)."""
    r = json.load(open(path))
    res = {"dates": r["dates"], "days": r["days"]}
    for name in r["ke"]:
        ke, lo, ka = (np.asarray(r[k][name]) for k in ("ke", "loss", "ke_analysis"))
        co = np.asarray(r["column"][name]) if "column" in r else np.zeros_like(lo)
        row = {"ke_total": float(ke[:, 0, 1:].sum(-1).mean())}
        for b, (a, c) in {**BANDS, "all": (1, 41)}.items():
            K, KA, L, C = (x[:, :, a:c].sum(-1) for x in (ke, ka, lo, co))
            dK = (K[:, 1:] - K[:, :-1]) / 86400.0
            Lm, Cm = 0.5 * (L[:, 1:] + L[:, :-1]), 0.5 * (C[:, 1:] + C[:, :-1])
            row[b] = {"ke_ratio": (K / KA).mean(0).round(3).tolist(), "loss_hyper": L.mean(0).round(4).tolist(),
                      "loss_column": C.mean(0).round(4).tolist(), "dke_dt": dK.mean(0).round(4).tolist(),
                      "dynamics": (dK + Lm + Cm).mean(0).round(4).tolist(), "ke_analysis": float(KA.mean())}
        res[name] = row
    json.dump(res, open(out, "w"))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summarize(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2:])
