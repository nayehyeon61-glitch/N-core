"""Tables of experiment I (design §07) from the summary.json of each task directory."""
import argparse
import json
import os

import numpy as np
import torch

from ncore.discovery import grammar as G

# the equivalence judge is algebraic: synthetic states with the real magnitudes are enough (grammar.equivalent, fixed
# 12-19 for coefficient pairs that cancel at equal values, e.g. 2T(c₁ω − c₂ω))
_g = torch.Generator().manual_seed(0)
_L, _V = 13, 64
CTX = [{"T": 230 + 50 * torch.rand(2, _L, _V, generator=_g, dtype=torch.float64),
        "q": 1e-2 * torch.rand(2, _L, _V, generator=_g, dtype=torch.float64),
        "omega_p": 1e-5 * torch.randn(2, _L, _V, generator=_g, dtype=torch.float64),
        "p": 1e4 + 9e4 * torch.rand(2, _L, _V, generator=_g, dtype=torch.float64)}]


def judge(expr, answer):
    try:
        return bool(G.equivalent(G.parse(G.from_text(expr)), G.parse(G.from_text(answer)), CTX))
    except Exception:  # noqa: BLE001
        return False

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--out", default=None)
a = ap.parse_args()
lines = []
for d in a.dirs:
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p):
        continue
    S = json.load(open(p))
    for sd in S["seeds"].values():  # re-judge rank 1 with the fixed judge
        for r in sd.values():
            if "selected" in r:
                r["rank1_equiv"] = judge(r["selected"], S["answer"])
    seeds = list(S["seeds"])
    methods = list(next(iter(S["seeds"].values())).keys()) if seeds else []
    lines.append(f"## task {S['task']}  (answer {S['answer']}, true coefficients {S['true_coef']})\n")
    lines.append("| method | answer in 32 | rank 1 ≡ answer | valid / 32 | coef. error % (median) | "
                 "test T loss 24 h (mean) | 72 h finite | recovery 3 h % | gain vs A 24 h % |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        R = [S["seeds"][s].get(m, {}) for s in seeds]
        def cnt(k):
            return f"{sum(bool(r.get(k)) for r in R)}/{len(R)}"
        def med(k, f="{:.3g}"):
            v = [r[k] for r in R if k in r and r[k] is not None and np.isfinite(r[k])]
            return f.format(float(np.median(v))) if v else "–"
        lines.append(f"| {m} | {cnt('answer_in_32')} | {cnt('rank1_equiv')} | "
                     f"{'/'.join(str(r.get('n_valid', 0)) for r in R)} | {med('coef_rel_err_pct')} | {med('test_T24')} | "
                     f"{'/'.join(str(r.get('test_finite72', '–')) for r in R)} | {med('recovery_3h_pct', '{:.1f}')} | "
                     f"{med('gain_vs_A_24h_pct', '{:.1f}')} |")
    lines.append("")
    for s in seeds:
        for m in methods:
            r = S["seeds"][s].get(m, {})
            if "selected" in r:
                lines.append(f"- seed {s} {m}: `{r['selected']}` c = {np.round(r['coef'], 5).tolist()}, "
                             f"κ_eff = {r.get('kappa_eff', float('nan')):.5f}")
            else:
                lines.append(f"- seed {s} {m}: no valid candidate (failed); rejections {r.get('rejections')}")
    if "pass" in S:
        lines.append(f"\npilot criterion (rank 1 ≡ answer and coefficient ≤ 5 %, of {len(seeds)} seeds): "
                     + ", ".join(f"{m} {v['seeds_rank1_and_coef5']}" for m, v in S["pass"].items()))
    lines.append("")
txt = "\n".join(lines)
print(txt)
if a.out:
    open(a.out, "w").write(txt)
