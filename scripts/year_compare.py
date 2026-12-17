"""Did the core hold out of sample? Ratio of the core's RMSE to a reference model's RMSE (same dates, same truth) in
two years, with a bootstrap over dates (dates resampled independently in each year; the core and the reference share
the resample, so the date-to-date difficulty cancels in the ratio).
usage: year_compare.py TABLE_A.json TABLE_B.json CORE [REF ...] [--out OUT.json]"""
import json
import sys

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
if out in args:
    args.remove(out)
ta, tb, core, *refs = args
refs = refs or ["hres", "climatology", "persistence"]
A, B = json.load(open(ta)), json.load(open(tb))
rng = np.random.default_rng(0)
NB = 4000
res = {"years": [A["year"], B["year"]], "core": core, "n_dates": [len(A["dates"]), len(B["dates"])], "by_ref": {}}
for v in ("z500", "t850"):
    for ref in refs:
        if ref not in A["models"] or ref not in B["models"]:
            continue
        rows = []
        for k in range(10):
            ca, ra = np.array(A["models"][core]["mse_by_date"][v][k]), np.array(A["models"][ref]["mse_by_date"][v][k])
            cb, rb = np.array(B["models"][core]["mse_by_date"][v][k]), np.array(B["models"][ref]["mse_by_date"][v][k])
            qa, qb = np.sqrt(ca.mean() / ra.mean()), np.sqrt(cb.mean() / rb.mean())
            ia = rng.integers(0, len(ca), (NB, len(ca)))
            ib = rng.integers(0, len(cb), (NB, len(cb)))
            d = np.sqrt(cb[ib].mean(1) / rb[ib].mean(1)) - np.sqrt(ca[ia].mean(1) / ra[ia].mean(1))
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"lead": k + 1, "ratio_a": round(float(qa), 4), "ratio_b": round(float(qb), 4),
                         "diff": round(float(qb - qa), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                         "rmse_core": [round(float(np.sqrt(ca.mean())), 2), round(float(np.sqrt(cb.mean())), 2)],
                         "rmse_ref": [round(float(np.sqrt(ra.mean())), 2), round(float(np.sqrt(rb.mean())), 2)]})
        res["by_ref"][f"{v}/{ref}"] = rows
        print(f"{v} core/{ref}: " + "  ".join(
            f"d{r['lead']} {r['ratio_a']:.3f}→{r['ratio_b']:.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]"
            for r in rows if r["lead"] in (1, 3, 5, 7, 10)))
if out:
    json.dump(res, open(out, "w"), indent=1)
