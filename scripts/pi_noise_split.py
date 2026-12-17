#!/usr/bin/env python
"""Split the Π field's random force into its two physical sources (design.md §54).

The one-day residual of the fitted law, ε = d − B_n[x′, ∂_λx′], is the Itô part of the Π field. In the energy metric
of degree n its mean power E|ε|²_W is compared with the energy the law's own annihilation removes per day,
2·A_n = −2 E⟨x′, B_ann x′⟩_W (the Kähler part "annihilation", design.md §28):

  α_n = min(1, 2 Ā_n / N̄_n)   the share of the random force that gives back what the law annihilates
                               (fluctuation–dissipation in the mean-power sense);
  1 − α_n                      the share the law does not annihilate: energy the core itself removes (∇⁴, drag,
                               the APE the column loses), i.e. the Itô reservoir's share.

Written next to the tables (``--out``) for PiField(noise_drive=...): at run time the random force of degree n has the
covariance Q_n · [α_n ((1 − κ) + κ A_n(t)/Ā_n) + (1 − α_n) R(t)/R̄], with A_n(t) the annihilation power of the
forecast state and R(t) the release of the Itô reservoir (DualItoExchange(route="pi")).

  python scripts/pi_noise_split.py --tables docs/results/pifield/pi_field_v6do.pt \
      --modes /home/user/runs/pinn/modes.pt --out docs/results/pifield/noise_split_v6do.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--modes", required=True, help="mode-space samples written by scripts/pinn_pi_fit.py prep")
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kappa", type=float, default=0.3, help="default κ stored with the split")
    ap.add_argument("--rbar", type=float, default=0.985, help="climatological Itô release R̄ (W/m²) stored with the split "
                    "(default: the §50 v6do mean release on 2018)")
    a = ap.parse_args()
    from ncore.forecast import Forecaster
    from ncore.stochastic.kahler import PARTS
    from ncore.stochastic.pifield import PiField

    m = torch.load(a.modes, weights_only=False)
    fc = Forecaster(a.data, {"base": m["world"]})
    core = fc.models["base"].core
    pi = PiField(core, a.tables, evolution="flow", noise=1.0)
    if tuple(pi.kinds) != ("x", "dx"):
        raise SystemExit(f"the law reads {pi.kinds}; this split is written for ('x', 'dx')")
    deg = pi.deg.long()
    sel = torch.ones_like(deg, dtype=torch.bool)  # the samples hold every mode of n ≤ n_max (n = 0 included)
    if int(sel.sum()) != m["x"].shape[-1] or not torch.equal(deg.cpu(), m["deg"].long()):
        raise SystemExit("the modes of the samples are not the modes of the Π field")
    x, r, d = m["x"].double(), m["r"].double(), m["d"].double()  # [T, P, M′]
    reg = torch.cat([x, r], 1)  # [T, 2P, M′]
    Bm = pi.Bm[sel].double()  # [M′, P, 2P]
    Ba = pi.Bparts[PARTS.index("annihilation")][sel].double()
    W = (pi.hm[:, sel].double() ** 2)  # [P, M′] energy weights
    mu = torch.einsum("mpr,trm->tpm", Bm, reg)
    eps = d - mu
    expl = 1 - float((W * eps**2).sum()) / float((W * d**2).sum())
    ann = -(W * x * torch.einsum("mpr,trm->tpm", Ba, reg)).sum(1)  # [T, M′]: energy removed per day
    noise = (W * eps**2).sum(1)  # [T, M′]
    N = pi.n_max
    dsel = deg[sel]
    A = torch.zeros(len(x), N + 1, dtype=torch.float64).index_add_(1, dsel, ann)
    E = torch.zeros(len(x), N + 1, dtype=torch.float64).index_add_(1, dsel, noise)
    abar, nbar = A.mean(0), E.mean(0)
    share = (2 * abar / nbar.clamp_min(1e-300)).clamp(0.0, 1.0)
    share[0] = 0.0
    out = {"abar": abar, "nbar": nbar, "share": share, "tables": a.tables, "samples": len(x),
           "explained_energy": expl, "a_cv": (A.std(0) / A.mean(0).abs().clamp_min(1e-300)),
           "kappa": a.kappa, "rbar": a.rbar}
    torch.save(out, a.out)
    rows = {int(n): {"share": round(float(share[n]), 3), "2A/N": round(float(2 * abar[n] / nbar[n]), 3),
                     "A_cv": round(float(out["a_cv"][n]), 3)} for n in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30)}
    print(json.dumps({"explained_energy": round(expl, 4), "share_mean_energy_weighted":
                      round(float((share * nbar).sum() / nbar.sum()), 4), "by_degree": rows}, indent=1))


if __name__ == "__main__":
    main()
