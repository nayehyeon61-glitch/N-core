"""The fundamental theorem in time for the Π flow law (design.md §57): does ∫₀ᵀ G dt, taken along the core's own
flow, give the one-day increment the law was fitted to?

The flow form of the law is a generator G(x) = core(x) + (J + B_n[x′, ∂_λx′])/T. It is fitted by regressing the
one-day residual D = x₁ − F₀ (F₀ = the core's forecast without Π) on the regressors of the mean state
x̄ = ½(x₀ + F₀), i.e. a midpoint rule that assumes the forcing is simply added up over the day. In the core the
forcing is carried by the flow while it is applied (advection, rotation, adjustment) and acts on a state it has
itself changed, so the realised increment R = F_Π − F₀ need not equal the intended one P = J + B_n[x̄′, ∂_λx̄′].

For every initial day: F₀ (Π off), F_Π (Π on, flow form, noise 0, one model, Π toggled), D, R, P in the law's
modes. Per degree n and packed row: the sums of D², R², P², RP, DR, DP and the matrices Σ R Pᵀ, Σ P Pᵀ, Σ D Pᵀ
(the transfer T_n with R ≈ T_n P; the law that integrates to P is then T_n⁻¹ applied to it).

    python -I scripts/ftc/dt_transfer.py --world WORLD.json --out DIR [--years 2017 --stride 8 --offset 0 --batch 8]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.forecast import Forecaster  # noqa: E402
from ncore.model.riemann_gcm import day_of_year  # noqa: E402
from ncore.stochastic.pifield import PiField, season_basis  # noqa: E402
from ncore.device import save_host  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--world", required=True, help="JSON file: core keywords with a pi_field (flow form)")
    p.add_argument("--out", required=True)
    p.add_argument("--years", type=int, nargs="+", default=[2017])
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--offset", type=int, default=0, help="first day of the year (another set of days for a check)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tables2", default=None, help="a second law (e.g. from dt_invert.py) run on the same days: its "
                   "realised increment R₂ is scored against the same D")
    p.add_argument("--transfer2", default=None, help="pi_field.transfer file for the second law (dt_so2.py)")
    p.add_argument("--fit-sums", action="store_true", help="also the regression sums of what the law leaves, L = D − R, "
                   "on its regressors at the mean state and on the season (for dt_picard.py)")
    p.add_argument("--ynm", type=int, default=0, help="also the sums in true complex harmonics Y_nm, n ≤ this (the "
                   "zonal group SO(2): one complex transfer per (n, m) and row, its phase = the shift of the forced "
                   "pattern over the day)")
    p.add_argument("--day2", action="store_true", help="the semigroup check: a second day from the Π forecast (the "
                   "law's own states, not the analyses): R′ = Φ_Π(F_Π) − Φ₀(F_Π) against D′ = x₂ − Φ₀(F_Π)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kw = json.load(open(a.world))
    kw = {k: v for k, v in kw.items() if k not in ("energy_exchange", "warm_start")}
    kw["pi_field"] = {**kw["pi_field"], "noise": 0.0, "members": 1}
    for k in ("noise_drive", "noise_project"):
        kw["pi_field"].pop(k, None)
    fc = Forecaster(a.data, {"w": "core:" + json.dumps(kw)})
    model = fc.models["w"]
    core = model.core
    pi: PiField = core.pi
    if pi is None or pi.evolution != "flow":
        raise ValueError("the world needs a pi_field in the flow form")
    pi2 = None
    if a.tables2 or a.transfer2:
        pi2 = PiField(core, tables=a.tables2 or kw["pi_field"]["tables"], evolution="flow", noise=0.0, members=1,
                      transfer=a.transfer2)
    view = getattr(core, "vertex_view", None)
    pack = lambda st: pi.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
    cont = bool(getattr(model, "continuous_mesh", False))
    deg = pi.deg.long()
    N = int(deg.max()) + 1
    dev = model.device()  # the sums are kept where the world runs and saved on the host (design.md §64)
    days = []
    for y in a.years:
        n = (dt.date(y + 1, 1, 1) - dt.date(y, 1, 1)).days
        days += [dt.date(y, 1, 1) + dt.timedelta(days=i) for i in range(a.offset, n, a.stride)]
    if a.limit:
        days = days[:a.limit]
    acc = None
    t_start = time.time()
    Y = None
    if a.ynm:
        from scipy.special import sph_harm_y
        xyz = torch.as_tensor(core.ops.mesh.xyz, dtype=torch.float64)
        xyz = xyz / xyz.norm(dim=-1, keepdim=True)
        theta, phi = torch.arccos(xyz[:, 2].clamp(-1, 1)).numpy(), torch.atan2(xyz[:, 1], xyz[:, 0]).numpy()
        nm = [(n, m) for n in range(a.ynm + 1) for m in range(n + 1)]
        import numpy as np
        Y = torch.as_tensor(np.stack([sph_harm_y(n, m, theta, phi) for n, m in nm], -1))  # [V, K] complex
        w = torch.as_tensor(core.ops.mass, dtype=torch.float64).cpu()
        Yw = (Y.conj() * w[:, None] / w.sum() * 4 * np.pi)  # c = Σ_v w_v f_v conj(Y) (∫ f Y* dΩ)
        nm_t = torch.tensor(nm)
        Yw = Yw.to(dev)

    def forecast(x0, t0):
        y = model(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
        return pack(model._last[1] if cont else model.encode(y))

    def forecast_from(y, last, t):  # a day from where a forecast ended (the mesh state of a continuous-mesh world)
        model._last = last
        yy = model(y, {"time": t, "cosz_offsets_h": fc.cosz})
        return pack(model._last[1] if cont else model.encode(yy))

    for i0 in range(0, len(days), a.batch):
        dd = days[i0:i0 + a.batch]
        x0, t0 = fc.initial_state([d.isoformat() for d in dd])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dd])
        with torch.no_grad():
            core.pi = None
            F0 = forecast(x0, t0)
            core.pi = pi
            pi.reset()
            Fp = forecast(x0, t0)
            if a.day2:
                last_p = model._last
                yp = last_p[0]
                t1 = t0 + 86400
                x2, _ = fc.initial_state([(d + dt.timedelta(days=2)).isoformat() for d in dd])
                core.pi = None
                G0 = forecast_from(yp, last_p, t1)
                core.pi = pi
                pi.reset()
                Gp = forecast_from(yp, last_p, t1)
                D2, R2d = pack(model.encode(x2)) - G0, Gp - G0
            if pi2 is not None:
                core.pi = pi2
                pi2.reset()
                Fp2 = forecast(x0, t0)
                core.pi = pi
            X = pack(model.balance(model.encode(x0)))
            Xt = pack(model.encode(x1))
            doy = day_of_year(t0)
            xbar = pi.seasonal(pi.xbar, doy)
            src = pi.source * pi.seasonal(pi.src, doy)
            Pint = pi.gain * pi.law(core, 0.5 * (X + F0) - xbar) + src  # the intended one-day increment
            reg = pi.regressors(core, 0.5 * (X + F0) - xbar).double() if a.fit_sums else None  # [B, R, M]
            Ps = pi.gain * pi.law(core, X - xbar) + src  # the law read at the start and at the end of the day
            Pe = pi.gain * pi.law(core, F0 - xbar) + src
        D, R = Xt - F0, Fp - F0
        R2 = Fp2 - F0 if pi2 is not None else R
        ok = torch.isfinite(D).flatten(1).all(1) & torch.isfinite(R).flatten(1).all(1) & torch.isfinite(R2).flatten(1).all(1)
        cD, cR, cP, cR2, cPs, cPe = (v[ok].double() @ pi.fwd.double() for v in (D, R, Pint, R2, Ps, Pe))  # [B, P, M]
        if acc is None:
            P = cD.shape[1]
            z1 = lambda: torch.zeros(N, P, dtype=torch.float64, device=dev)  # noqa: E731
            z2 = lambda: torch.zeros(N, P, P, dtype=torch.float64, device=dev)  # noqa: E731
            acc = {k: z1() for k in ("DD", "RR", "PP", "RP", "DR", "DP", "R2R2", "DR2", "RPs", "PsPs", "RPe", "PePe")}
            acc.update({k: z2() for k in ("SRP", "SPP", "SDP", "SDD")})
            acc["count"] = torch.zeros(N, dtype=torch.float64, device=dev)
        for k, (u, v) in {"DD": (cD, cD), "RR": (cR, cR), "PP": (cP, cP), "RP": (cR, cP), "DR": (cD, cR),
                          "DP": (cD, cP), "R2R2": (cR2, cR2), "DR2": (cD, cR2),
                          "RPs": (cR, cPs), "PsPs": (cPs, cPs), "RPe": (cR, cPe), "PePe": (cPe, cPe)}.items():
            acc[k].index_add_(0, deg, (u * v).sum(0).T)
        for k, (u, v) in {"SRP": (cR, cP), "SPP": (cP, cP), "SDP": (cD, cP), "SDD": (cD, cD)}.items():
            acc[k].index_add_(0, deg, torch.einsum("bpm,bqm->mpq", u, v))
        acc["count"].index_add_(0, deg, torch.full((deg.numel(),), float(ok.sum()), dtype=torch.float64, device=dev))
        if a.day2:
            ok2 = ok & torch.isfinite(D2).flatten(1).all(1) & torch.isfinite(R2d).flatten(1).all(1)
            cD2, cRd = (v[ok2].double() @ pi.fwd.double() for v in (D2, R2d))
            for k, (u, v) in {"D2D2": (cD2, cD2), "RdRd": (cRd, cRd), "D2Rd": (cD2, cRd)}.items():
                acc.setdefault(k, torch.zeros(N, P, dtype=torch.float64, device=dev)).index_add_(0, deg, (u * v).sum(0).T)
        if Y is not None:
            yD, yR, yP, yR2 = (v[ok].double().to(Yw.dtype) @ Yw for v in (D, R, Pint, R2))  # [B, P, K]
            if "yDD" not in acc:
                K = Yw.shape[1]
                for k in ("yDD", "yRR", "yPP", "yR2R2"):  # [2, K, P]: even and odd batches (a split for checks)
                    acc[k] = torch.zeros(2, K, P, dtype=torch.float64, device=dev)
                for k in ("yRP", "yDP", "yDR", "yDR2", "yR2P"):
                    acc[k] = torch.zeros(2, K, P, dtype=torch.complex128, device=dev)
                acc["nm"] = nm_t.to(dev)
            acc["yDD"][(i0 // a.batch) % 2] += yD.abs().square().sum(0).T
            acc["yRR"][(i0 // a.batch) % 2] += yR.abs().square().sum(0).T
            acc["yPP"][(i0 // a.batch) % 2] += yP.abs().square().sum(0).T
            acc["yR2R2"][(i0 // a.batch) % 2] += yR2.abs().square().sum(0).T
            acc["yRP"][(i0 // a.batch) % 2] += (yR * yP.conj()).sum(0).T
            acc["yDP"][(i0 // a.batch) % 2] += (yD * yP.conj()).sum(0).T
            acc["yDR"][(i0 // a.batch) % 2] += (yD * yR.conj()).sum(0).T
            acc["yDR2"][(i0 // a.batch) % 2] += (yD * yR2.conj()).sum(0).T
            acc["yR2P"][(i0 // a.batch) % 2] += (yR2 * yP.conj()).sum(0).T
        if a.fit_sums:
            L, r = cD - cR, reg[ok]
            sb = season_basis(doy[ok]).double()  # [B, 3]
            if "Srr" not in acc:
                Rn, M = r.shape[1], r.shape[2]
                acc["Srr"] = torch.zeros(N, Rn, Rn, dtype=torch.float64, device=dev)
                acc["SLr"] = torch.zeros(N, P, Rn, dtype=torch.float64, device=dev)
                acc["SsL"] = torch.zeros(M, 3, P, dtype=torch.float64, device=dev)
                acc["Ssr"] = torch.zeros(M, 3, Rn, dtype=torch.float64, device=dev)
                acc["Sss"] = torch.zeros(3, 3, dtype=torch.float64, device=dev)
            acc["Srr"].index_add_(0, deg, torch.einsum("brm,bqm->mrq", r, r))
            acc["SLr"].index_add_(0, deg, torch.einsum("bpm,brm->mpr", L, r))
            acc["SsL"] += torch.einsum("bs,bpm->msp", sb, L)
            acc["Ssr"] += torch.einsum("bs,brm->msr", sb, r)
            acc["Sss"] += sb.T @ sb
        log(f"{i0 + len(dd)}/{len(days)} ({time.time() - t_start:.0f} s), failed {int((~ok).sum())}")
        save_host({"acc": {k: v.cpu() for k, v in acc.items()}, "rows": {f: list(range(P))[r] if isinstance(r, slice) else list(r)
                                         for f, r in pi.rows.items()}, "days": [d.isoformat() for d in days[:i0 + len(dd)]]},
                   os.path.join(a.out, "sums.pt"))
    summary = summarise({k: v.cpu() for k, v in acc.items()}, pi.rows)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for line in table(summary):
        print(line)


def summarise(acc, rows):
    out = {}
    for f, r in rows.items():
        idx = torch.arange(acc["DD"].shape[1])[r]
        for b, (lo, hi) in BANDS.items():
            s = {k: float(acc[k][lo:hi + 1][:, idx].sum()) for k in acc if acc[k].dim() == 2 and acc[k].shape[0] == acc["DD"].shape[0]
                 and acc[k].shape[1] == acc["DD"].shape[1]}
            if s["DD"] <= 0 or s["PP"] <= 0:
                continue
            out[f"{f} {b}"] = {
                "gain R/P": s["RP"] / s["PP"],
                "corr(R,P)": s["RP"] / (s["RR"] * s["PP"]) ** 0.5,
                "explained by P (intended)": 1 - (s["DD"] - 2 * s["DP"] + s["PP"]) / s["DD"],
                "explained by R (realised)": 1 - (s["DD"] - 2 * s["DR"] + s["RR"]) / s["DD"],
                "|R|/|P|": (s["RR"] / s["PP"]) ** 0.5,
                "explained by R2 (second law)": 1 - (s["DD"] - 2 * s["DR2"] + s["R2R2"]) / s["DD"],
                "day 2 explained by R′ (semigroup)": (1 - (s["D2D2"] - 2 * s["D2Rd"] + s["RdRd"]) / s["D2D2"])
                if s.get("D2D2", 0) > 0 else None,
                "corr(R, P at start)": s["RPs"] / (s["RR"] * s["PsPs"]) ** 0.5 if s.get("PsPs", 0) > 0 else None,
                "corr(R, P at end)": s["RPe"] / (s["RR"] * s["PePe"]) ** 0.5 if s.get("PePe", 0) > 0 else None,
            }
    return out


def table(summary):
    yield f"{'':18s} {'gain':>6s} {'corr':>6s} {'|R|/|P|':>8s} {'expl P':>7s} {'expl R':>7s} {'expl R2':>7s}"
    for k, v in summary.items():
        yield (f"{k:18s} {v['gain R/P']:6.3f} {v['corr(R,P)']:6.3f} {v['|R|/|P|']:8.3f} "
               f"{v['explained by P (intended)']:7.3f} {v['explained by R (realised)']:7.3f} "
               f"{v['explained by R2 (second law)']:7.3f}")


if __name__ == "__main__":
    main()
