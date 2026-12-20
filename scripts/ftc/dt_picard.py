"""One Picard step of learning the Π generator through its one-day integral (design.md §57).

``dt_transfer.py --fit-sums`` runs the law along the core's own flow and keeps the regression sums of what it leaves,
L = D − R (D the one-day residual of the core without Π, R the increment the law realised), on the law's
regressors at the mean state and on the season. This step fits L as the law itself was fitted (ridge regression per
degree, the season as mode-wise intercepts, Frisch–Waugh) and adds it: B ← B + ω ΔB, J ← J + ω ΔJ. Repeated, the
fixed point is a generator whose realised day leaves nothing its regressors can explain (a Galerkin condition on
the integral, not on the midpoint tendency).

    python -I scripts/ftc/dt_picard.py --sums DIR/sums.pt --tables IN.pt --out OUT.pt --world WORLD.json [--omega 1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sums", required=True)
    p.add_argument("--tables", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--world", required=True, help="the world JSON of dt_transfer.py (for the law's mode maps)")
    p.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    p.add_argument("--omega", type=float, default=1.0)
    p.add_argument("--ridge", type=float, default=0.01)
    a = p.parse_args()
    from ncore.forecast import Forecaster

    acc = torch.load(a.sums, weights_only=False)["acc"]
    tab = torch.load(a.tables, weights_only=False)
    law = tab["flow"]
    sx, sd = torch.as_tensor(law["sx"]).double(), torch.as_tensor(law["sd"]).double()
    kw = json.load(open(a.world))
    kw = {k: v for k, v in kw.items() if k not in ("energy_exchange", "warm_start")}
    kw["pi_field"] = {**kw["pi_field"], "tables": a.tables, "noise": 0.0, "members": 1}
    pi = Forecaster(a.data, {"w": "core:" + json.dumps(kw)}).models["w"].core.pi
    deg, inv = pi.deg.long(), pi.inv.double()
    Sss_i = torch.linalg.inv(acc["Sss"])
    # Frisch–Waugh: remove the season (mode-wise intercepts) from the regressors and from L
    proj_rr = torch.einsum("msr,st,mtq->mrq", acc["Ssr"], Sss_i, acc["Ssr"])
    proj_Lr = torch.einsum("msp,st,mtr->mpr", acc["SsL"], Sss_i, acc["Ssr"])
    N = acc["Srr"].shape[0]
    Rrr = acc["Srr"] - torch.zeros_like(acc["Srr"]).index_add_(0, deg, proj_rr)
    RLr = acc["SLr"] - torch.zeros_like(acc["SLr"]).index_add_(0, deg, proj_Lr)
    B = law["B"].double()
    dB = torch.zeros_like(B)
    dBp = torch.zeros(N, B.shape[1], B.shape[2], dtype=torch.float64)
    for n in range(1, min(N, B.shape[0])):
        C = Rrr[n] / torch.outer(sx, sx)  # in the law's scaled regressors
        C = C + a.ridge * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0], dtype=C.dtype)
        Bh = torch.linalg.solve(C, (RLr[n] / sx[None, :]).T).T  # physical rows, scaled regressors
        dBp[n] = Bh / sx[None, :]
        dB[n] = Bh / sd[:, None]  # stored: Bp = sd B / sx
    # the season of what is left after the new part: ΔJ per mode = Sss⁻¹ (SsL − Ssr ΔBpᵀ)
    dBm = dBp[deg]  # [M, P, R]
    dJm = torch.einsum("st,mtp->msp", Sss_i, acc["SsL"] - torch.einsum("msr,mpr->msp", acc["Ssr"], dBm))
    dJ = torch.einsum("msp,mv->spv", dJm, inv)  # [3, P, V]
    law2 = {**law, "B": (B + a.omega * dB).to(law["B"].dtype),
            "dt_picard": {"omega": a.omega, "ridge": a.ridge, "sums": a.sums, "from": a.tables}}
    tab2 = {**tab, "flow": law2, "src": (tab["src"].double() + a.omega * dJ).to(tab["src"].dtype)}
    torch.save(tab2, a.out)
    rep = {"|ΔB|/|B| by degree": {int(n): round(float(dB[n].norm() / B[n].norm()), 3) for n in range(1, B.shape[0])
                                   if B[n].norm() > 0},
           "|ΔJ|/|J|": round(float(dJ.norm() / tab["src"].double().norm()), 3)}
    json.dump(rep, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
