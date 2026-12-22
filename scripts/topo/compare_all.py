"""Paired comparison of two runs of scripts/ito_exchange.py on the same dates, for EVERY scored variable (design.md
§65.22 (12)): the rmse of the (ensemble) mean and, for ensembles, the fair CRPS per lead, each with a paired bootstrap
over the dates (90 %) and the number of dates on which the new run is better; then spread and activity.

    python -I scripts/topo/compare_all.py NEW/result.json:world REF/result.json:world [--leads 1 2 3 5 7 10] [--json out]

Written after an adoption rule that looked at z500 and t850 alone overlooked that the standing source of the Π law
makes the upper wind and the moisture worse: a world is compared on all the variables the run scores.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load(spec: str):
    path, key = spec.rsplit(":", 1)
    r = json.load(open(path))
    return r["meta"], r[key]


def paired(new, ref, n_dates: int, lead: int, root: bool, rng) -> dict:
    """Relative change of the date-mean score at one lead (of its root for an MSE), bootstrap over the dates."""
    a, b = np.asarray(new, float), np.asarray(ref, float)
    if a.shape[0] != n_dates:  # [leads, dates]
        a, b = a.T, b.T
    x, y = a[:, lead - 1], b[:, lead - 1]
    f = np.sqrt if root else (lambda v: v)
    idx = rng.integers(0, len(x), (4000, len(x)))
    d = f(x[idx].mean(1)) / f(y[idx].mean(1)) - 1.0
    lo, hi = np.percentile(d, [5, 95])
    return {
        "ref": float(f(y.mean())), "new": float(f(x.mean())), "change": float(f(x.mean()) / f(y.mean()) - 1.0),
        "lo": float(lo), "hi": float(hi), "better": int((x < y).sum()), "dates": int(len(x)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", help="result.json:world of the new run")
    ap.add_argument("ref", help="result.json:world of the reference run")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5, 7, 10])
    ap.add_argument("--json", default=None, help="also write the table here")
    a = ap.parse_args()
    (mn, rn), (mr, rr) = load(a.new), load(a.ref)
    if mn["dates"] != mr["dates"]:
        raise SystemExit("the two runs are not on the same dates")
    n = len(mn["dates"])
    leads = [L for L in a.leads if L <= mn["days"]]
    rng = np.random.default_rng(0)
    out: dict = {"leads": leads, "dates": n, "failed": {"new": rn.get("failed"), "ref": rr.get("failed")}, "scores": {}}
    print(f"{n} dates, leads {leads} | failed: new {rn.get('failed')}, ref {rr.get('failed')} | * = 90 % interval off 0")
    scores = [("mse_mean_ic", "rmse(mean)", True)]
    if min(mn["members"], mr["members"]) > 1:
        scores.insert(0, ("crps_ic", "fair CRPS", False))
    for key, name, root in scores:
        out["scores"][name] = {}
        for var in rn[key]:
            if var not in rr[key]:
                continue
            row = [paired(rn[key][var], rr[key][var], n, L, root, rng) for L in leads]
            out["scores"][name][var] = row
            cells = [
                f"{100 * c['change']:+5.1f}%{'*' if c['lo'] * c['hi'] > 0 else ' '} {c['better']:2d}/{c['dates']}"
                for c in row
            ]
            print(f"{name:10s} {var:5s} " + " | ".join(cells) + f"   (ref d{leads[0]} {row[0]['ref']:.4g})")
    for k in ("spread", "rmse_mean"):
        for var in rn.get(k, {}):
            if var in rr.get(k, {}):
                new, ref = ([round(float(r[k][var][L - 1]), 4) for L in leads] for r in (rn, rr))
                out.setdefault(k, {})[var] = {"new": new, "ref": ref}
                if var in ("z500", "t850") and (k != "spread" or mn["members"] > 1):
                    print(f"{k:9s} {var:5s} new {new}  ref {ref}")
    for k in ("ke_ratio", "tvar_ratio"):
        for lev in rn.get(k, {}):
            for band in rn[k][lev]:
                new, ref = ([round(float(r[k][lev][band][L - 1]), 3) for L in leads] for r in (rn, rr))
                out.setdefault(k, {}).setdefault(lev, {})[band] = {"new": new, "ref": ref}
                if lev == "500" and k == "ke_ratio":
                    print(f"{k} {lev} {band:7s} new {new}  ref {ref}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
