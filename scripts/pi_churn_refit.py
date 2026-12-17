#!/usr/bin/env python
"""Least-dissipation refit of the Π law (design.md §54, Onsager's variational principle as a physics loss).

The free law of §22 explains the one-day residual with a Hermitian part (annihilation and stimulated creation,
design.md §28) that churns ~1 W/m² each way while the net is ~0.1 W/m². Here the law of each degree is fitted again in
the energy metric (z = W_n^½ x′, the complex zonal basis of scripts/pinn_pi_fit.py) as

    min Σ |d − (B_x + i m B_r) z|² + ρ‖B‖² + λ (‖sym B_x‖² + ⟨m²⟩ ‖anti B_r‖²),

i.e. the energy-exchanging (Hermitian) part pays a price and the conversion part (skew-Hermitian) is free. The result
is written as Π tables in the layout of scripts/pi_field_fit.py (B in fit units, Q, Q_residual from the new residual,
the rest copied), so PiField and the world specs read it unchanged.

  python scripts/pi_churn_refit.py --tables docs/results/pifield/pi_field_v6do.pt --modes /home/user/runs/pinn/modes.pt \
      --lam 0.03 --out docs/results/pifield/pi_field_v6do_onsager.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DAY, AREA = 86400.0, 5.10064e14


def commutation(n: int) -> torch.Tensor:
    K = torch.zeros(n * n, n * n, dtype=torch.float64)
    i, j = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    K[(i * n + j).reshape(-1), (j * n + i).reshape(-1)] = 1
    return K


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--modes", required=True)
    ap.add_argument("--lam", type=float, default=0.03, help="price of the Hermitian part, × the mean diagonal of the Gram")
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--members", type=int, default=4, help="members of the sampled runs (for Q = Q_res − (1+1/M) C_ens)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pinn_pi_fit as pp

    m = torch.load(a.modes, weights_only=False)
    tb = torch.load(a.tables, map_location="cpu", weights_only=False)
    law = tb["flow"]
    if tuple(law.get("regressors", ())) != ("x", "dx"):
        raise SystemExit("written for a flow law on (x, dx)")
    data = pp.Data(m, "energy")
    P, N = data.P, data.n_max
    if N != int(tb["n_max"]):
        raise SystemExit("n_max of the samples and the tables differ")
    allt = torch.arange(len(data.year))
    sx, sd = torch.as_tensor(law["sx"]).double(), torch.as_tensor(law["sd"]).double()
    C = torch.complex128
    K = commutation(P)
    I = torch.eye(P * P, dtype=torch.float64)
    ii, jj = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
    px, pr = (ii * 2 * P + jj).reshape(-1), (ii * 2 * P + P + jj).reshape(-1)
    Bnew = torch.zeros_like(torch.as_tensor(law["B"]).double())
    Qres = torch.zeros_like(torch.as_tensor(law["Q_residual"]).double())
    report = {"lam": a.lam, "ridge": a.ridge, "by_degree": {}}
    churn = {"annihilation": 0.0, "stimulated": 0.0}
    for n in range(1, N + 1):
        rx, rd = [], []
        for kind, z, d, f, mm in pp._parts(data, n, allt):
            w = 2.0 if kind == "c" else 1.0
            im = (1j * mm.to(C))[None, :, None]
            rx.append(torch.cat([z, im * z], -1).reshape(-1, 2 * P) * math.sqrt(w))
            rd.append(d.reshape(-1, P) * math.sqrt(w))
        X, D = torch.cat(rx), torch.cat(rd)
        X, D = torch.cat([X.real, X.imag]), torch.cat([D.real, D.imag])
        G = X.T @ X
        sc = float(G.diagonal().mean())
        c = float((data.mc[n] ** 2).mean()) if data.mc[n].numel() else 1.0
        E = torch.zeros(2 * P * P, 2 * P * P, dtype=torch.float64)
        E[px[:, None], px[None, :]] = 0.5 * (I + K)
        E[pr[:, None], pr[None, :]] = 0.5 * (I - K) * c
        Gb = torch.block_diag(*[G] * P) + a.ridge * sc * torch.eye(2 * P * P, dtype=torch.float64) + a.lam * sc * E
        B = torch.linalg.solve(Gb, (X.T @ D).T.reshape(-1)).reshape(P, 2 * P)
        expl = 1 - float(((D - X @ B.T) ** 2).sum() / (D**2).sum())
        Bx, Br = B[:, :P], B[:, P:]
        # back to physical mode coordinates (z = T x′, T = diag W_n^½) and to the fit units of the tables
        T = data.T[n]
        Ti = torch.linalg.inv(T)
        Bp = torch.cat([Ti @ Bx @ T, Ti @ Br @ T], 1)  # [P, 2P] physical
        Bnew[n] = Bp * sx[None, :] / sd[:, None]
        # the residual covariance per mode of the degree, physical → fit units
        sel = data.deg == n
        x = m["x"][:, :, sel].double()
        r = m["r"][:, :, sel].double()
        dd = m["d"][:, :, sel].double()
        eps = dd - torch.einsum("pr,trk->tpk", Bp, torch.cat([x, r], 1))
        Qp = torch.einsum("tpk,tqk->pq", eps, eps) / (eps.shape[0] * eps.shape[2])
        Qres[n] = Qp / torch.outer(sd, sd)
        # the energy the Hermitian part churns (W/m², all samples)
        for kind, z, d, f, mm in pp._parts(data, n, allt):
            w = 2.0 if kind == "c" else 1.0
            for j in range(z.shape[1]):
                H = ((Bx + Bx.T) / 2).to(C) + 1j * float(mm[j]) * ((Br - Br.T) / 2).to(C)
                lam, V = torch.linalg.eigh(H)
                y = (z[:, j] @ V.conj()).abs() ** 2
                churn["annihilation"] += w * float((y * torch.relu(-lam)).sum(-1).mean()) / DAY / AREA
                churn["stimulated"] += w * float((y * torch.relu(lam)).sum(-1).mean()) / DAY / AREA
        report["by_degree"][n] = {"explained_energy": round(expl, 4)}
    out = dict(tb)
    new = dict(law)
    Cens = torch.as_tensor(law["C_ensemble"]).double() if "C_ensemble" in law else None
    Q = Qres.clone()
    if Cens is not None:
        for n in range(1, N + 1):
            ev, U = torch.linalg.eigh(Qres[n] - (1 + 1 / a.members) * Cens[n])
            Q[n] = (U * ev.clamp_min(0.02 * float(ev.clamp_min(0).mean()) if bool((ev > 0).any()) else 0.0)) @ U.T
    new.update(B=Bnew, Q=Q, Q_residual=Qres, onsager={"lam": a.lam, "ridge": a.ridge})
    out["flow"] = new
    torch.save(out, a.out)
    report["churn_wm2"] = {k: round(v, 3) for k, v in churn.items()}
    report["explained_energy_mean"] = round(sum(v["explained_energy"] for v in report["by_degree"].values()) / N, 4)
    json.dump(report, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "by_degree"}))


if __name__ == "__main__":
    main()
