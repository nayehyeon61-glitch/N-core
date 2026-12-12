"""Kähler (complex) structure of a Π law (design.md §28): twist and amplification, poles, and the energy budget.

For each law (``--laws NAME=tables.pt``, the flow form) and degree n, on the complex amplitudes of every zonal
wavenumber m (``ncore.stochastic.kahler``): G̃(m) = −iĤ(m) − Γ(m) in the energy metric.

  hermitian_share   ‖Ĥ‖² / (‖Ĥ‖² + ‖Γ‖²): how much of the law is energy-conserving conversion and propagation
  u1_share          the trace part of Ĥ (a common phase drift along the planet's rotation) in ‖Ĥ‖²; the rest is the
                    su(P) part (the Calabi–Yau condition: holomorphic volume kept), conversion between components
  stimulated_share  the negative part of the spectrum of Γ (stimulated creation) in Σ|γ|
  poles             eigenvalues λ = −γ − iω of G̃(m) (d log ψ/dt of the normal modes): largest growth, the damping
                    and frequency of the bulk, and their image under the Cayley (Möbius) map of the one-day flow
                    form, μ = (1 + λ/2)/(1 − λ/2): |μ| < 1 inside the unit disc = decaying

With ``--samples DIR`` (the samples the law was fitted on) the work of every Kähler part on the sampled states,
⟨x̃, W^½ d_part⟩ in W/m² per band (the ledger a forecast keeps, here on the analyses), the creation by the random
force, and the same split of the core's own one-day linear law (target F − X) and of the whole one-day change
(F + D − X) on the same regressors (x′, ∂_λx′): what the core's dynamics do to the anomaly energy, what the residual
law adds, and what the atmosphere does.

    python scripts/pi_complex.py --laws v6=docs/results/pifield/pi_field_v6.pt psi=docs/results/pifield/pi_field_v6psi.pt \
        --samples runs/pifield_v6 --out docs/results/complex/kahler.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pi_field_fit as pf  # noqa: E402
from ncore.forecast import Forecaster  # noqa: E402
from ncore.stochastic.kahler import PARTS, amplitwist, blocks, generator, kahler_parts  # noqa: E402
from ncore.stochastic.pifield import FIELDS, fit_operator  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "n25+": (25, 99), "total": (1, 99)}
DAY = 86400.0


def physical(T, n):
    """The law of degree n in physical units per day [P, R] and its regressor kinds."""
    B, sx, sd = T["B"].double(), T["sx"].double(), T["sd"].double()
    kinds = tuple(T.get("regressors") or (("x", "dx") if B.shape[-1] == 2 * B.shape[1] else ("x",)))
    return sd[:, None] * B[n] / sx[None, :], kinds


def structure(law, T):
    """Per degree: shares, poles. Per band: the same, averaged with the multiplicity of the wavenumbers."""
    rows = []
    for n in range(1, law.n_max + 1):
        Bn, kinds = physical(T, n)
        h = pf.energy_weights(law, n).sqrt()
        acc = {"H2": 0.0, "G2": 0.0, "u1": 0.0, "neg": 0.0, "abs": 0.0}
        lam = []
        mom2 = 0.0
        met = {"herm2": 0.0, "all2": 0.0, "min": [], "max": [], "dirs": 0, "reversed": 0, "min0": 0.0}
        for m in range(0, n + 1):
            mult = 1 if m == 0 else 2  # ±m
            G = generator(Bn, kinds, h, m)
            H, Gam, tr = amplitwist(G)
            acc["H2"] += mult * float((H.abs() ** 2).sum())
            acc["G2"] += mult * float((Gam.abs() ** 2).sum())
            acc["u1"] += mult * law.P * tr**2
            ev = torch.linalg.eigvalsh(Gam)
            acc["neg"] += mult * float(ev.clamp_max(0).abs().sum())
            acc["abs"] += mult * float(ev.abs().sum())
            lam += [torch.linalg.eigvals(G)] * mult
            if "v" in kinds or "dv" in kinds:
                mom2 += mult * float((generator(Bn, kinds, h, m, momentum=True).abs() ** 2).sum())
            if "c" in kinds or "dc" in kinds:  # the metric part M(m) − 1: its Hermitian part deforms the Kähler metric
                K = generator(Bn, kinds, h, m, metric=True)
                Kh = (K + K.conj().T) / 2
                met["herm2"] += mult * float((Kh.abs() ** 2).sum())
                met["all2"] += mult * float((K.abs() ** 2).sum())
                ev = torch.linalg.eigvalsh(Kh)
                met["min"].append(float(ev.min()))
                met["max"].append(float(ev.max()))
                met["dirs"] += mult * len(ev)  # directions in which M = 1 + K_h is not positive: the core's change
                met["reversed"] += mult * int((ev < -1).sum())  # is reversed there and g′ = g M⁻¹ is no metric
                if m == 0:
                    met["min0"] = float(ev.min())
        lam = torch.cat(lam)
        mu = (1 + lam / 2) / (1 - lam / 2)
        rows.append({"n": n, "hermitian_share": acc["H2"] / (acc["H2"] + acc["G2"]), "u1_share": acc["u1"] / acc["H2"],
                     "stimulated_share": acc["neg"] / acc["abs"], "max_growth": float(lam.real.max()),
                     "damping_median": float((-lam.real).median()), "frequency_rms": float((lam.imag**2).mean().sqrt()),
                     "cayley_max": float(mu.abs().max()), "cayley_median": float(mu.abs().median()),
                     "norm2": acc["H2"] + acc["G2"], "momentum_norm2": mom2,
                     **({"metric_hermitian_share": met["herm2"] / met["all2"], "metric_norm2": met["all2"],
                         "metric_min": min(met["min"]), "metric_max": max(met["max"]), "metric_min0": met["min0"],
                        "metric_dirs": met["dirs"], "metric_reversed": met["reversed"],
                         # K's diagonal by field (1 + K = slope of the true change on the core's change) and its
                         # trace (the u(1) part: the clock rate of the degree)
                         "metric_diag": {**{f: float(blocks(Bn, kinds)["c"].diagonal()[r].mean())
                                            for f, r in law.rows.items()},
                                         "trace": float(blocks(Bn, kinds)["c"].diagonal().mean())}}
                        if met["all2"] > 0 and "c" in kinds else {}),
                     "poles": [[round(float(z.real), 4), round(float(z.imag), 4)] for z in lam[:: max(1, len(lam) // 60)]]})
    rnd = lambda v: round(v, 4) if isinstance(v, float) else ({k: round(x, 4) for k, x in v.items()}  # noqa: E731
                                                              if isinstance(v, dict) else v)
    out = {"per_degree": [{k: rnd(v) for k, v in r.items()} for r in rows]}
    for b, (lo, hi) in BANDS.items():
        sel = [r for r in rows if lo <= r["n"] <= hi]
        if not sel:
            continue
        w = np.array([(2 * r["n"] + 1) * r["norm2"] for r in sel])
        avg = lambda k: float(np.sum(w * np.array([r[k] for r in sel])) / w.sum())  # noqa: E731
        out[b] = {k: round(avg(k), 4) for k in ("hermitian_share", "u1_share", "stimulated_share")}
        out[b]["max_growth"] = round(max(r["max_growth"] for r in sel), 4)
        out[b]["damping_median"] = round(float(np.median([r["damping_median"] for r in sel])), 4)
        out[b]["frequency_rms"] = round(float(np.sqrt(np.mean([r["frequency_rms"] ** 2 for r in sel]))), 4)
        out[b]["cayley_max"] = round(max(r["cayley_max"] for r in sel), 4)
        if "metric_norm2" in sel[0]:  # share of the metric part that is a metric deformation; range of M − 1
            wm = np.array([(2 * r["n"] + 1) * r["metric_norm2"] for r in sel])
            out[b]["metric_hermitian_share"] = round(float(np.sum(wm * np.array([r["metric_hermitian_share"] for r in sel]))
                                                          / wm.sum()), 4)
            out[b]["metric_min"] = round(min(r["metric_min"] for r in sel), 4)
            out[b]["metric_max"] = round(max(r["metric_max"] for r in sel), 4)
            out[b]["metric_min0"] = round(min(r["metric_min0"] for r in sel), 4)
            out[b]["metric_dirs"] = int(sum(r["metric_dirs"] for r in sel))
            out[b]["metric_reversed"] = int(sum(r["metric_reversed"] for r in sel))
    return out


def budget(law, B_phys, kinds, r_of, noise_q=None):
    """Work of the Kähler parts on the sampled states, W/m² per band. ``B_phys(n)`` [P, R] per day, ``r_of(n)``
    the physical regressors [T, R, modes of n]; ``noise_q(n)`` [P] the variance of the random force per mode."""
    out = {b: {p: 0.0 for p in PARTS} for b in BANDS}
    for b in out:
        out[b].update(creation=0.0, anomaly_energy=0.0)
    P = law.P
    for n in range(1, law.n_max + 1):
        W = pf.energy_weights(law, n)
        r = r_of(n)
        Cxr = torch.einsum("tam,tcm->ac", r[:, :P], r) / r.shape[0]
        parts = kahler_parts(B_phys(n), kinds, W.sqrt())
        e = float(0.5 * (W * Cxr[:, :P].diagonal()).sum()) / law.area
        cr = 0.0 if noise_q is None else float(0.5 * (W * noise_q(n)).sum()) * r.shape[-1] / law.area / DAY
        for b, (lo, hi) in BANDS.items():
            if lo <= n <= hi:
                for p in PARTS:
                    out[b][p] += float((W[:, None] * parts[p] * Cxr).sum()) / law.area / DAY
                out[b]["creation"] += cr
                out[b]["anomaly_energy"] += e
    return {b: {k: round(v, 5 if k != "anomaly_energy" else 1) for k, v in d.items()} for b, d in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laws", nargs="+", required=True, metavar="NAME=TABLES")
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--samples", default=None, help="directory of samples.pt (and lags.pt for a law with momentum)")
    ap.add_argument("--noise", nargs="*", default=[], metavar="NAME=AMPLITUDE", help="noise amplitude of a law (default 1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    fc = Forecaster(a.data, {"base": pf.core_spec()})
    core = fc.models["base"].core
    laws = dict(v.split("=", 1) for v in a.laws)
    noise = {k: float(v) for k, v in (x.split("=", 1) for x in a.noise)}
    tabs = {k: torch.load(p, weights_only=False) for k, p in laws.items()}
    first = next(iter(tabs.values()))
    law = pf.Law(core, int(first["n_max"]), tuple(first.get("fields", FIELDS)))
    P = law.P
    rep = {"laws": laws, "noise": noise, "bands": {k: list(v) for k, v in BANDS.items()},
           "units": "shares dimensionless; rates per day; budget W/m²; anomaly_energy J/m²"}
    for name, tb in tabs.items():
        rep[name] = {"structure": structure(law, tb["flow"]), "regressors": list(physical(tb["flow"], 1)[1]),
                     "tau_p": tb["flow"].get("tau_p")}
        s = rep[name]["structure"]
        pf.log(f"{name}: " + ", ".join(f"{b} H {s[b]['hermitian_share']:.2f} u1 {s[b]['u1_share']:.2f} stim "
                                       f"{s[b]['stimulated_share']:.2f} growth {s[b]['max_growth']:+.2f}" for b in BANDS if b in s))
        if "metric_hermitian_share" in s["total"]:
            pf.log(f"{name} metric part M − 1: " + ", ".join(
                f"{b} hermitian {s[b]['metric_hermitian_share']:.2f} range [{s[b]['metric_min']:+.2f}, "
                f"{s[b]['metric_max']:+.2f}] reversed {s[b]['metric_reversed']}/{s[b]['metric_dirs']}"
                for b in BANDS if b in s))
    if a.samples:
        smp = torch.load(os.path.join(a.samples, "samples.pt"), weights_only=False)
        X, D, F, t = torch.cat(smp["X"]), torch.cat(smp["D"]), torch.cat(smp["F"]), torch.cat(smp["t"])
        doy = pf.day_of_year(t)
        S = (X + F) / 2
        lags = None
        ns = argparse.Namespace(out=a.samples, data=a.data, world=None)
        for name, tb in tabs.items():
            T = tb["flow"]
            _, kinds = physical(T, 1)
            v = None
            if "v" in kinds or "dv" in kinds:
                lags = lags or pf.past_states(ns, smp["dates"], tuple(first.get("fields", FIELDS)))
                v = law.momentum(X, F, lags, doy, tb["xbar"], float(T["tau_p"]))
            cc = None
            if "c" in kinds or "dc" in kinds:  # the anomaly of the core's own one-day change (the metric part)
                cc = (F - X) - pf.seasonal(tb["drift"].to(X), doy)
            reg, _ = law.anomalies(S, D, doy, tb["xbar"], tb["src"], kinds, v, cc)
            ones = torch.ones(reg.shape[1], dtype=torch.float64)
            xh = law.modes(reg, ones)  # physical regressors in modes [T, R, M]
            del reg, v, cc
            amp = noise.get(name, 1.0)
            q = lambda n, T=T, amp=amp: amp**2 * T["Q"][n].double().diagonal() * T["sd"].double() ** 2  # noqa: E731
            rep[name]["budget"] = budget(law, lambda n, T=T: physical(T, n)[0], kinds,
                                         lambda n, xh=xh: xh[:, :, law.deg == n].double(), q)
            pf.log(f"{name} budget (W/m²): " + json.dumps({b: rep[name]["budget"][b] for b in ("n1-5", "n6-12", "total")}))
            del xh
        # the core's own one-day linear law and the whole one-day change, on (x′, ∂_λx′) of the same mid-day state
        kinds = ("x", "dx")
        xbar, _ = law.mean_fields(S, D, doy)
        xa = S - pf.seasonal(xbar, doy)
        reg = law.pieces(xa, kinds)
        sx = ((reg.double() ** 2 * (core.ops.mass / core.ops.mass.sum()).double()).sum(-1).mean(0)).sqrt()
        xh = law.modes(reg, sx)
        del reg, xa
        rep["linear_laws"] = {}
        for name, target in (("core", F - X), ("residual", D), ("atmosphere", F - X + D)):
            da = target - pf.seasonal(pf.fit_seasonal(target, doy), doy)
            sd = ((da.double() ** 2 * (core.ops.mass / core.ops.mass.sum()).double()).sum(-1).mean(0)).sqrt()
            dh = law.modes(da, sd)
            B, Q, r2 = fit_operator(xh, dh, law.deg, law.n_max, 0.05)
            T = {"B": B, "Q": Q, "sx": sx, "sd": sd, "regressors": list(kinds)}
            q = lambda n, T=T: T["Q"][n].double().diagonal() * T["sd"].double() ** 2  # noqa: E731
            rep["linear_laws"][name] = {
                "structure": {k: v for k, v in structure(law, T).items() if k != "per_degree"},
                "budget": budget(law, lambda n, T=T: physical(T, n)[0], kinds,
                                 lambda n: xh[:, :, law.deg == n].double() * sx[None, :, None], q),
                "explained": {g: round(float(r2[1:, r].mean()), 4) for g, r in law.rows.items()}}
            pf.log(f"one-day linear law of the {name}: " + json.dumps({b: rep['linear_laws'][name]['budget'][b]
                                                                        for b in ("n1-5", "n6-12", "total")}))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    pf.log(f"→ {a.out}")


if __name__ == "__main__":
    main()
