"""Contact-geometry check of the Π law (design.md §27): does its temperature–water exchange move along dm = 0?

The latent conversion is a move on the contact manifold of moist thermodynamics: condensation takes water q and gives
heat T at fixed moist enthalpy m = c_p T + L q, so c_p δT + L δq = 0 (the model's own condensation does this exactly).
For each part of the one-day correction we compare a = c_p δT and b = L δq level by level (mass-weighted, per degree
band, on the spherical-harmonic-like modes of the mesh):

    ρ = ⟨a, b⟩ / (|a| |b|)                 −1: all of it moves along dm = 0 (latent conversion)
    m-ratio = |a + b|² / (|a|² + |b|²)       0: m untouched, 1: T and q independent, 2: m changed with T and q together

Parts: the observed one-day residual D (analysis − core), its anomaly D − J, the source J (seasonal external field),
the law's state-dependent part B x, its T–q block (only T and q regressors driving T and q) and the cross terms alone
(T driven by q, q driven by T).

    python scripts/contact_check.py --samples /home/user/runs/pifield_v8 --tables docs/results/pifield/pi_field_v8.pt \
        --out docs/results/lagrangian/contact_v8.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pi_field_fit as pf  # noqa: E402

from ncore.dynamics.moisture import LATENT_HEAT  # noqa: E402
from ncore.dynamics.primitive import CP_DRY  # noqa: E402
from ncore.forecast import Forecaster  # noqa: E402

BANDS = {**pf.BANDS, "n1-24": (1, 24), "total": (1, 99)}
LAYERS = {"lower (σ > 0.7)": (0.7, 1.01), "middle (0.4–0.7)": (0.4, 0.7), "upper (σ < 0.4)": (0.0, 0.4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/home/user/data/era5_5p625_daily")
    ap.add_argument("--samples", required=True, help="collection folder with samples.pt")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    smp = torch.load(os.path.join(a.samples, "samples.pt"), weights_only=False)
    X, D, F, t = (torch.cat(smp[k])[::a.every] for k in ("X", "D", "F", "t"))
    tb = torch.load(a.tables, weights_only=False)
    fields = tuple(tb["fields"])
    assert "temp" in fields and "q" in fields, "the law has no water field"
    core = Forecaster(a.data, {"base": pf.core_spec()}).models["base"].core
    law = pf.Law(core, tb["n_max"], fields)
    rT, rq, P = law.rows["temp"], law.rows["q"], law.P
    doy = pf.day_of_year(t)
    xbar, src = tb["xbar"].double(), tb["src"].double()
    ds = core.dsigma.double()
    sig = core.sigma.double().reshape(-1)

    def metrics(f):  # f: [T, P, modes] physical, mode space
        out = {}
        a_, b_ = CP_DRY * f[:, rT], LATENT_HEAT * f[:, rq]  # J/kg per day
        for bn, (lo, hi) in BANDS.items():
            ms = (law.deg >= lo) & (law.deg <= hi)
            if not bool(ms.any()):
                continue
            row = {}
            for ln, (s0, s1) in {"all levels": (0.0, 1.01), **LAYERS}.items():
                lw = ds * ((sig >= s0) & (sig < s1)).double()
                aa, bb = a_[..., ms], b_[..., ms]
                w = lw[None, :, None]
                sab, saa, sbb = (w * aa * bb).sum(), (w * aa * aa).sum(), (w * bb * bb).sum()
                if float(saa * sbb) <= 0:
                    continue
                row[ln] = {"rho": round(float(sab / (saa * sbb).sqrt()), 4),
                           "m_ratio": round(float((saa + sbb + 2 * sab) / (saa + sbb)), 4),
                           "T_share_of_enthalpy": round(float(saa / (saa + sbb)), 4)}
            out[bn] = row
        return out

    rep = {"samples": int(len(X)), "every": a.every, "tables": a.tables, "fields": list(fields),
           "note": "rho = corr(c_p dT, L dq), mass-weighted over levels; -1 = along dm = 0 (latent conversion); "
                   "m_ratio = |c_p dT + L dq|^2 / (|c_p dT|^2 + |L dq|^2): 0 = moist enthalpy untouched, 1 = independent"}
    jm = pf.seasonal(src, doy).double()
    dh = torch.cat([D[i:i + 128].double() @ law.fwd for i in range(0, len(D), 128)])
    jh = torch.cat([jm[i:i + 128] @ law.fwd for i in range(0, len(jm), 128)])
    rep["observed residual D"] = metrics(dh)
    rep["residual anomaly D - J"] = metrics(dh - jh)
    rep["source J"] = metrics(jh)
    del dh, jm
    tq_cols = torch.zeros(2 * P, dtype=torch.bool)
    for r in (rT, rq):
        tq_cols[r] = True
        tq_cols[P + r.start:P + r.stop] = True
    for form in ("day", "flow"):
        if form not in tb:
            continue
        T = tb[form]
        S = X if form == "day" else (X + F) / 2
        reg, _ = law.anomalies(S, D, doy, xbar.float(), src.float(), T["rotation"])
        xh = law.modes(reg, T["sx"]).double()
        del reg
        R = xh.shape[1]
        cols = tq_cols[:R]
        cross = torch.zeros(P, R, dtype=torch.bool)
        cross[rT, rq.start:rq.stop] = True
        cross[rq, rT.start:rT.stop] = True
        if R == 2 * P:
            cross[rT, P + rq.start:P + rq.stop] = True
            cross[rq, P + rT.start:P + rT.stop] = True
        parts = {"state law B x": torch.ones(P, R, dtype=torch.bool), "T-q block": cols[None, :].expand(P, R),
                 "cross terms (T<-q, q<-T)": cross}
        for name, mask in parts.items():
            bx = torch.zeros(len(xh), P, xh.shape[-1], dtype=torch.float64)
            for n in range(1, law.n_max + 1):
                sel = law.deg == n
                Bn = T["B"][n].double() * mask
                bx[:, :, sel] = torch.einsum("pr,trm->tpm", Bn, xh[:, :, sel]) * T["sd"].double()[None, :, None]
            rep[f"{form}: {name}"] = metrics(bx)
        del xh
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    for k, v in rep.items():
        if isinstance(v, dict) and "total" in v:
            print(k, {b: (v[b]["all levels"]["rho"], v[b]["all levels"]["m_ratio"]) for b in v if "all levels" in v[b]})


if __name__ == "__main__":
    main()
