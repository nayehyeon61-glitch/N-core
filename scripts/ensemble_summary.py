"""Two ensemble evaluations of scripts/ito_exchange.py side by side (same dates, same member count M): ensemble-mean
RMSE, fair CRPS, spread, the ensemble-mean RMSE of an infinite ensemble by the formula for independent members,
sqrt(MSE_M − spread²/M), spectra and the Π ledger, plus a paired bootstrap over the initial dates of the z500 CRPS
difference.

The members of a Π ensemble are not independent: their random forces are centred over an initial state
(``PiField._z``). While the members respond linearly their mean carries no sampling noise, so ``rmse_mean_inf`` is
only an upper bound of what more members can gain, and the fair CRPS is too low by (1 − sqrt((M − 1)/M)) × its pair
term (design.md §28.8). Where the results hold the pair term (``crps_pair``), the corrected ``crps_centred`` and its
paired bootstrap are given as well.

  python scripts/ensemble_summary.py --a runs/complex/final/result.json:kp --b runs/pifield_v6/eval/result.json:v6 \
      --out docs/results/complex/eval_2018.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def infinite_mean_rmse(v: dict, c: str, M: int) -> list:
    """RMSE of the mean of an infinite ensemble from the RMSE of the mean of M members and their (unbiased) spread."""
    return [float(np.sqrt(max(r * r - s * s / M, 0.0))) for r, s in zip(v["rmse_mean"][c], v["spread"][c])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, metavar="RESULT.json:NAME")
    ap.add_argument("--b", required=True, metavar="RESULT.json:NAME")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    (fa, na), (fb, nb) = (s.rsplit(":", 1) for s in (args.a, args.b))
    a, b = json.load(open(fa))[na], json.load(open(fb))[nb]
    if a["members"] != b["members"]:
        raise SystemExit(f"member counts differ: {a['members']} and {b['members']}")
    M = a["members"]
    out = {"a": na, "b": nb, "members": M, "failed": {na: a["failed"], nb: b["failed"]}}
    for key in ("rmse_mean", "rmse_member", "spread", "crps", "ke_ratio", "tvar_ratio", "pi_wm2", "budget_wm2"):
        out[key] = {na: a.get(key), nb: b.get(key)}
    out["rmse_mean_inf"] = {k: {c: [round(x, 5) for x in infinite_mean_rmse(v, c, M)] for c in v["rmse_mean"]}
                            for k, v in ((na, a), (nb, b))}
    ca, cb = np.array(a["z500_crps_ic"]), np.array(b["z500_crps_ic"])
    n = min(len(ca), len(cb))
    d = ca[:n] - cb[:n]
    boot = d[np.random.default_rng(0).integers(0, n, (args.boot, n))].mean(1)
    out["z500_crps_paired"] = {"dates": n, "diff": d.mean(0).round(3).tolist(),
                               "lo": np.percentile(boot, 2.5, 0).round(3).tolist(),
                               "hi": np.percentile(boot, 97.5, 0).round(3).tolist()}
    if "z500_crps_centred_ic" in a and "z500_crps_centred_ic" in b:  # the centring of the members taken off
        out["crps_pair"] = {na: a["crps_pair"], nb: b["crps_pair"]}
        out["crps_centred"] = {na: a["crps_centred"], nb: b["crps_centred"]}
        da = np.array(a["z500_crps_centred_ic"])[:n] - np.array(b["z500_crps_centred_ic"])[:n]
        boot = da[np.random.default_rng(0).integers(0, n, (args.boot, n))].mean(1)
        out["z500_crps_centred_paired"] = {"dates": n, "diff": da.mean(0).round(3).tolist(),
                                           "lo": np.percentile(boot, 2.5, 0).round(3).tolist(),
                                           "hi": np.percentile(boot, 97.5, 0).round(3).tolist()}
    json.dump(out, open(args.out, "w"), indent=1)
    f = lambda x, nd=0: " / ".join(f"{v:.{nd}f}" for v in x)  # noqa: E731
    for c, nd in (("z500", 0), ("t850", 2), ("t500", 2), ("u250", 2), ("u850", 2), ("q700", 5)):
        if c not in a["rmse_mean"] or c not in b["rmse_mean"]:
            continue
        for lab, key, src in (("mean RMSE", "rmse_mean", None), ("M→∞", None, out["rmse_mean_inf"]), ("CRPS", "crps", None),
                              ("spread", "spread", None)):
            for k, v in ((na, a), (nb, b)):
                print(f"{c:5s} {lab:9s} {k:>6s} {f(v[key][c] if src is None else src[k][c], nd)}")
    print("z500 CRPS paired", out["z500_crps_paired"])
    if "z500_crps_centred_paired" in out:
        print("z500 CRPS (centring taken off) paired", out["z500_crps_centred_paired"])
    print("failed", out["failed"])
    for k, v in ((na, a), (nb, b)):
        for lev in ("500", "850"):
            print("ke", lev, k, {bb: [round(x, 2) for x in v["ke_ratio"][lev][bb]][::3] for bb in v["ke_ratio"][lev]})
        print("tvar850", k, {bb: [round(x, 2) for x in v["tvar_ratio"]["850"][bb]][::3] for bb in v["tvar_ratio"]["850"]})
        pw = v.get("pi_wm2") or {}
        print("ledger", k, {kk: round(pw[kk], 3) for kk in sorted(pw)
                            if kk.startswith("law_") or kk in ("kinetic", "kinetic_random", "energy", "energy_random")})
    print("→", args.out)


if __name__ == "__main__":
    main()
