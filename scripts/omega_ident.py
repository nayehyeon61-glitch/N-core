"""Closed-loop identification of the T↔ω loop (design.md §24.6; Ljung, System Identification, 2nd ed., §13.4–13.5).

Temperature drives vertical motion (the "plant" G: hydrostatic Φ, the QG ω equation) and vertical motion drives
temperature back (the "regulator" F: adiabatic cooling S_p ω, given back in part by condensation heating Q). On data
from the running loop, correlations mix G with the inverse of F (Ljung 13.41–13.43), so a Liang flow or a regression of
ERA5 is not a measure of either direction alone. Here the loop is opened by an external reference signal r (Ljung's
indirect approach): do(T := T + εP) for patterns that excite more than one part of the loop (Theorem 13.2:
informative only for a persistently exciting r), each on its own and with both signs against the unperturbed run:

  patterns  mid-latitude n 6–12, mid-latitude n 13–24 (both balanced by their thermal-wind ζ), tropical n 6–12
            (temperature only: there gravity waves remove it, the weak-temperature-gradient balance)
  amplitudes ε = 0.25, 0.5, 1 K;  signs + and − separately (condensation has a threshold: the even part of the
            response measures the non-linearity that a central difference hides)

and splits the loop into
  plant     δω against the QG response δω_QG of the same perturbed state (slope, correlation), per sub-step;
  regulator λ = −⟨δQ S_p δω⟩ / ⟨(S_p δω)²⟩: the fraction of the adiabatic cooling of the response that condensation
            gives back (σ_eff = σ (1 − λ), the moist stability of the note's §4); the loop gain of the moist
            amplification of ω is then ≈ 1/(1 − λ) for the σΔ term.

    python scripts/omega_ident.py --world moist='core:{...}' dry='core:{...}' --n-ics 6 --out runs/omega/ident.json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from omega_causal import DATA, QG, capture_core, log  # noqa: E402

from ncore.dynamics.primitive import R_DRY  # noqa: E402
from ncore.forecast import Forecaster  # noqa: E402

PATTERNS = {"mid n6-12": ("mid", "n6-12", True), "mid n13-24": ("mid", "n13-24", True),
            "tropics n6-12": ("trop", "n6-12", False)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--world", nargs="+", required=True, metavar="NAME=SPEC")
    ap.add_argument("--n-ics", type=int, default=6)
    ap.add_argument("--ic-stride", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--patterns", nargs="+", default=list(PATTERNS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    worlds = dict(w.split("=", 1) for w in a.world)
    fc = Forecaster(a.data, worlds)
    days = np.linspace(0, 354, 48).astype(int)[:: a.ic_stride][: a.n_ics]
    dates = [(dt.date(2018, 1, 1) + dt.timedelta(days=int(d))).isoformat() for d in days]
    pat_dates = [(dt.date(2018, 1, 1) + dt.timedelta(days=int((d + 30) % 360))).isoformat() for d in days]
    x0, ts = fc.initial_state(dates)
    xp, _ = fc.initial_state(pat_dates)
    res = {"dates": dates, "eps_K": a.eps, "patterns": a.patterns, "worlds": {}}
    for name, spec in worlds.items():
        model = fc.models[name]
        core = model.core
        nsub = model.n_substeps
        keep = list(range(1, nsub + 1))
        dts = model.step_seconds / nsub
        qg = QG(core, model.mesh.lat, core.sigma.double().numpy() * 1e5, 1e5)
        sig_np = core.sigma.double().numpy()
        lv = torch.as_tensor((sig_np >= 0.3) & (sig_np <= 0.85))
        wv = torch.zeros(len(sig_np), dtype=torch.float64)
        wv[(sig_np >= 0.3) & (sig_np <= 0.85)] = 1.0
        wv[(sig_np >= 0.2) & (sig_np < 0.3)] = 0.5
        wv[(sig_np > 0.85) & (sig_np <= 0.93)] = 0.5
        al = qg.lat_deg.abs()
        regions = {"mid": qg.area * ((al >= 30) & (al <= 65)), "trop": qg.area * (al <= 20)}
        tapers = {"mid": ((al - 20) / 10).clamp(0, 1) * ((80 - al) / 10).clamp(0, 1),
                  "trop": ((25 - al) / 10).clamp(0, 1)}
        with torch.no_grad():
            tp0 = model.encode(xp).temp.double()
        cond = getattr(model, "condensation", None)
        orig_encode = model.encode

        def pattern(region, scale, balanced):
            tp = qg.band(tp0, scale)
            w = regions[region]
            rms = ((tp[:, lv] ** 2 * w).sum((-1, -2)) / (w.sum() * int(lv.sum()))).sqrt()
            P = (tp / rms[:, None, None]) * wv[None, :, None] * tapers[region]
            if balanced:
                dphi = R_DRY * torch.einsum("kj,bjv->bkv", core.Hm.double(), P)
                Pz = core.ops.laplacian((dphi / qg.f_loc).float()).double() * tapers[region]
            else:
                Pz = torch.zeros_like(P)
            return P, Pz

        def run(P=None, Pz=None, eps=0.0):
            def enc(x):
                s = orig_encode(x)
                if P is None:
                    return s
                return type(s)(s.zeta + (eps * Pz).to(s.zeta.dtype), s.div, s.temp + (eps * P).to(s.temp.dtype), s.q,
                               s.lnps)
            model.encode = enc
            if getattr(model, "pi", None) is not None:
                model.pi.reset()
            if cond is not None:
                cond.start("record")
                cond.reset()
            store = capture_core(core, keep)
            try:
                with torch.no_grad():
                    model(x0, {"time": ts, "cosz_offsets_h": fc.cosz})
            finally:
                model.encode = orig_encode
                for n in ("step_imex_mass", "step_imex", "step_midpoint"):
                    if n in core.__dict__:
                        del core.__dict__[n]
            heat = [d[0].double() / dts for d in cond.tape] if cond is not None else None  # K/s per sub-step
            return store["states"], heat

        def omega_of(s):
            psi, chi = core.streamfunctions(s)
            return (core.vertical(s, psi, chi)[2] * core.pressure(s)).double()

        t0 = time.time()
        base, heat_b = run()
        sig0 = qg.sigma0(base[nsub].temp.double())
        Sp = (sig0 * qg.p / R_DRY)[..., None]  # K/Pa [B, L, 1]
        wb = {k: omega_of(base[k]) for k in keep}
        fb = {k: qg.solve(qg.forcing(base[k].zeta, base[k].temp)[0], sig0) for k in keep}
        out = {}
        for pname in a.patterns:
            region, scale, balanced = PATTERNS[pname]
            P, Pz = pattern(region, scale, balanced)
            w = regions[region]

            def band(x):
                return qg.band(x, scale)[:, lv]

            def dot(x, y):
                return float((band(x) * band(y) * w).sum())

            resp = {}
            for eps in a.eps:
                for sgn in (+1.0, -1.0):
                    st, heat = run(P, Pz, sgn * eps)
                    rows = []
                    for k in keep:
                        dw = (omega_of(st[k]) - wb[k]) / (sgn * eps)
                        dT = (st[k].temp.double() - base[k].temp.double()) / (sgn * eps)
                        dwq = (qg.solve(qg.forcing(st[k].zeta, st[k].temp)[0], sig0) - fb[k]) / (sgn * eps)
                        r = {"dw": dw, "dT": dT, "dwq": dwq}
                        if heat is not None:
                            r["dQ"] = (heat[k - 1] - heat_b[k - 1]) / (sgn * eps)
                        rows.append(r)
                    resp[(eps, sgn)] = rows
                log(f"{name} {pname} ε={eps}: {time.time() - t0:.0f} s")
            rec = {}
            for eps in a.eps:
                rp, rm = resp[(eps, 1.0)], resp[(eps, -1.0)]
                by_h = {}
                for i, k in enumerate(keep):
                    if k not in {max(1, round(h * nsub / 24.0)) for h in (1.5, 6.0, 12.0, 24.0)}:
                        continue
                    odd = {f: 0.5 * (rp[i][f] + rm[i][f]) for f in rp[i]}  # per-K responses: (R₊ − R₋)/2ε
                    even = {f: 0.5 * (rp[i][f] - rm[i][f]) for f in rp[i]}  # (R₊ + R₋)/2ε: non-linear part
                    x = {"hours": k * 24.0 / nsub,
                         "rms_dT": (dot(odd["dT"], odd["dT"]) / float(w.sum() * odd["dT"].shape[0] * int(lv.sum()))) ** 0.5,
                         "rms_domega_1e2": 100 * (dot(odd["dw"], odd["dw"]) / float(w.sum() * odd["dw"].shape[0] * int(lv.sum()))) ** 0.5,
                         "plant_slope_vs_qg": dot(odd["dw"], odd["dwq"]) / dot(odd["dwq"], odd["dwq"]),
                         "plant_corr_vs_qg": dot(odd["dw"], odd["dwq"]) / np.sqrt(dot(odd["dw"], odd["dw"]) * dot(odd["dwq"], odd["dwq"])),
                         "nonlinear_omega": (dot(even["dw"], even["dw"]) / dot(odd["dw"], odd["dw"])) ** 0.5}
                    if "dQ" in odd:
                        c = Sp * odd["dw"]
                        x["lambda"] = -dot(odd["dQ"], c) / dot(c, c)
                        x["lambda_plus"] = -dot(rp[i]["dQ"], Sp * rp[i]["dw"]) / dot(Sp * rp[i]["dw"], Sp * rp[i]["dw"])
                        x["lambda_minus"] = -dot(rm[i]["dQ"], Sp * rm[i]["dw"]) / dot(Sp * rm[i]["dw"], Sp * rm[i]["dw"])
                        x["nonlinear_heating"] = (dot(even["dQ"], even["dQ"]) / max(dot(odd["dQ"], odd["dQ"]), 1e-300)) ** 0.5
                    by_h[f"{x['hours']:g}h"] = x
                # regulator over the whole day: pooled over the sub-steps
                if "dQ" in rp[0]:
                    num = sum(dot(0.5 * (rp[i]["dQ"] + rm[i]["dQ"]), Sp * 0.5 * (rp[i]["dw"] + rm[i]["dw"])) for i in range(len(keep)))
                    den = sum(dot(Sp * 0.5 * (rp[i]["dw"] + rm[i]["dw"]), Sp * 0.5 * (rp[i]["dw"] + rm[i]["dw"])) for i in range(len(keep)))
                    by_h["lambda_day"] = -num / den
                rec[f"eps={eps:g}"] = by_h
                log(name, pname, f"ε={eps}", json.dumps({h: {kk: round(v, 3) for kk, v in d.items()} if isinstance(d, dict) else round(d, 3)
                                                          for h, d in by_h.items()}))
            out[pname] = rec
        res["worlds"][name] = {"spec": spec, "response": out, "seconds": time.time() - t0}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    log("saved", a.out)


if __name__ == "__main__":
    main()
