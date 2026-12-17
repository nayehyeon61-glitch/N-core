"""Invert the time integral of the Π flow law (design.md §57): learn the generator from its one-day integral.

``dt_transfer.py`` measures, per degree n, how the core carries the law's forcing over a day: the realised
increment R ≈ T_n P of the intended one P (T_n a [P, P] matrix over the packed rows, the core's one-day response
to a forcing held along its flow). The generator that integrates to the fitted increment is then T_n⁻¹ applied to
the law: B′_n = T_n⁺ B_n, J′ = T⁺ J (mode by mode), with T_n⁺ the inverse whose singular values are clipped from
below at ``--s-min`` (no amplification beyond 1/s_min: what the core cannot hold, e.g. unbalanced pressure at
scales below the Rossby radius, is not forced harder). T_n is estimated on degrees n − w … n + w (``--window``)
with a ridge ``--ridge`` (relative to the trace).

    python -I scripts/ftc/dt_invert.py --sums DIR/sums.pt --tables IN.pt --out OUT.pt [--s-min 0.4]
"""
from __future__ import annotations

import argparse
import json

import torch


def transfer(acc, window: int, ridge: float) -> torch.Tensor:
    """T_n with R ≈ T_n P, in rows scaled by the residual's rms (the rows have different units), shrunk towards the
    identity (regression of R − P on P: a direction the law never forces keeps T = 1)."""
    SRP, SPP = acc["SRP"], acc["SPP"]
    N, P = SRP.shape[0], SRP.shape[1]
    sc = (acc["DD"][1:].sum(0) / acc["count"][1:].sum()).sqrt().clamp_min(1e-30)  # [P]
    S = torch.outer(1 / sc, 1 / sc)
    eye = torch.eye(P, dtype=torch.float64)
    T = eye.repeat(N, 1, 1)
    for n in range(1, N):
        lo, hi = max(1, n - window), min(N - 1, n + window)
        A, C = SRP[lo:hi + 1].sum(0) * S, SPP[lo:hi + 1].sum(0) * S
        if torch.trace(C) <= 0:
            continue
        Cr = C + ridge * torch.trace(C) / P * eye
        That = eye + torch.linalg.solve(Cr, (A - C).T).T  # I + (A − C) Cr⁻¹
        T[n] = torch.diag(sc) @ That @ torch.diag(1 / sc)
    return T


def clipped_inverse(T: torch.Tensor, s_min: float) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(T)
    return Vh.transpose(-1, -2) @ torch.diag_embed(1 / S.clamp_min(s_min)) @ U.transpose(-1, -2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sums", required=True)
    p.add_argument("--tables", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--s-min", type=float, default=0.4)
    p.add_argument("--window", type=int, default=1)
    p.add_argument("--ridge", type=float, default=0.05)
    p.add_argument("--n-min", type=int, default=1, help="invert only degrees n ≥ n_min (the others keep the law as "
                   "fitted: at large scales the realised loss is a change of shape, not of amplitude)")
    p.add_argument("--world", default=None, help="the world JSON of dt_transfer.py: builds the law's mode maps so that "
                   "the source J is inverted too (mode by mode, its part above the law's degrees is kept)")
    p.add_argument("--data", default="data/era5_5p625_daily")
    a = p.parse_args()
    sums = torch.load(a.sums, weights_only=False)
    acc = sums["acc"]
    T = transfer(acc, a.window, a.ridge)
    sc = (acc["DD"][1:].sum(0) / acc["count"][1:].sum()).sqrt().clamp_min(1e-30)  # the rows' scales
    Ti = torch.diag(sc) @ clipped_inverse(torch.diag(1 / sc) @ T @ torch.diag(sc), a.s_min) @ torch.diag(1 / sc)
    Ti[:a.n_min] = torch.eye(Ti.shape[-1], dtype=Ti.dtype)
    tab = torch.load(a.tables, weights_only=False)
    law = tab["flow"]
    B = law["B"].double()  # [N+1, P, R]
    N = min(B.shape[0], T.shape[0])
    B2 = B.clone()
    sd = torch.as_tensor(law["sd"]).double()  # the stored law is in rows scaled by sd (PiField: Bm = sd B / sx)
    B2[1:N] = (Ti[1:N] * sd[None, None, :] / sd[None, :, None]) @ B[1:N]
    law2 = {**law, "B": B2.to(law["B"].dtype), "dt_inverse": {"s_min": a.s_min, "window": a.window, "ridge": a.ridge, "n_min": a.n_min,
                                                                "sums": a.sums}}
    tab2 = {**tab, "flow": law2, "dt_transfer": T.float(), "dt_transfer_inverse": Ti.float()}
    if a.world:
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from ncore.forecast import Forecaster
        kw = json.load(open(a.world))
        kw = {k: v for k, v in kw.items() if k not in ("energy_exchange", "warm_start")}
        kw["pi_field"] = {**kw["pi_field"], "noise": 0.0, "members": 1}
        pi = Forecaster(a.data, {"w": "core:" + json.dumps(kw)}).models["w"].core.pi
        fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg.long()
        src = tab["src"].double()  # [3, P, V] seasonal coefficients
        sm = src @ fwd  # [3, P, M]
        sm2 = torch.einsum("mpq,sqm->spm", Ti[deg], sm)
        tab2["src"] = (src + (sm2 - sm) @ inv).to(tab["src"].dtype)
        tab2["src_dt_gain"] = float((sm2.norm() / sm.norm()))
    torch.save(tab2, a.out)
    S = torch.linalg.svdvals(torch.diag(1 / sc) @ T[1:N] @ torch.diag(sc))
    rep = {"singular values of T_n (min, median, max) by degree":
           {int(n): [round(float(S[n - 1].min()), 3), round(float(S[n - 1].median()), 3), round(float(S[n - 1].max()), 3)]
            for n in range(1, N)},
           "gain of the inverse |T⁺B|/|B| by degree (rows scaled by sd)": {int(n): round(float(B2[n].norm() / B[n].norm()), 3)
                                                       for n in range(1, N) if B[n].norm() > 0}}
    json.dump(rep, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(rep["gain of the inverse |T⁺B|/|B| by degree (rows scaled by sd)"]))
    if a.world:
        print(f"source |T⁺J|/|J| = {tab2['src_dt_gain']:.3f}")


if __name__ == "__main__":
    main()
