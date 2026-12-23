"""How far the members of an initial state are still centred at each lead: two groups of M members of the SAME world
on the same dates with independent random numbers (design.md §65.27 (7)).

Members x_k = μ + d_k, Var d_k = s², Cov(d_k, d_l) = ρ s² within a group. Then

    Var(mean_A − mean_B) = 2 s² (1 + (M − 1) ρ) / M,     E[sample variance within a group] = s² (1 − ρ),

so R = Var(mean_A − mean_B) / (2 × variance within / M) = (1 + (M − 1) ρ) / (1 − ρ): 0 while the members are fully
centred (ρ = −1/(M − 1): their mean has no sampling noise), 1 once they are independent. Two members then stand
sqrt(1 − ρ) times the distance of two independent draws, and the pair term of the CRPS has to be taken times

    c = 1 / sqrt(1 − ρ) = sqrt((R + M − 1) / M)        (sqrt((M − 1)/M) … 1).

    python -I scripts/topo/member_centring.py A.fields.npy B.fields.npy [--out centring.json]

Fields [dates, members, days, variables, lat, lon] (``ito_exchange.py --save-fields``). Writes R and c per day and
variable; ``crps_centred.py --centring`` scores with them.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--vars", nargs="+", default=["z500", "t850", "u250", "q700", "sp"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fa, fb = (np.load(p).astype(np.float64) for p in (a.a, a.b))
    if fa.shape != fb.shape:
        raise SystemExit(f"shapes differ: {fa.shape} and {fb.shape}")
    m = fa.shape[1]
    lat = np.deg2rad(-90.0 + 180.0 * (np.arange(fa.shape[-2]) + 0.5) / fa.shape[-2])
    w = np.cos(lat)[:, None] / np.cos(lat).mean()
    belts = {"globe": np.ones_like(lat, bool), "20S-20N": np.abs(lat) < np.deg2rad(20), "poleward of 20°": np.abs(lat) >= np.deg2rad(20)}
    num = (fa.mean(1) - fb.mean(1)) ** 2  # [dates, days, variables, lat, lon]
    den = (fa.var(1, ddof=1) + fb.var(1, ddof=1)) / m
    out = {"members": m, "dates": int(fa.shape[0]), "vars": a.vars[: fa.shape[3]], "R": {}, "c": {}}
    for name, mask in belts.items():
        ww = w * mask[:, None]
        r = (num * ww).mean((0, -2, -1)) / (den * ww).mean((0, -2, -1))  # [days, variables]
        c = np.sqrt((np.clip(r, 0.0, 1.0) + m - 1) / m)
        print(f"{name}: R (0 = centred, 1 = independent) and the pair factor c per day")
        for vi, v in enumerate(out["vars"]):
            print(f"  {v:5s} R " + " ".join(f"{x:5.2f}" for x in r[:, vi]) + "   c " + " ".join(f"{x:5.3f}" for x in c[:, vi]))
        if name == "globe":
            out["R"] = {v: r[:, vi].round(4).tolist() for vi, v in enumerate(out["vars"])}
            out["c"] = {v: c[:, vi].round(4).tolist() for vi, v in enumerate(out["vars"])}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
