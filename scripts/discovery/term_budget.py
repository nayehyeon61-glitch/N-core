"""The variance budget of drift terms: what a term gains in one-day error and what it removes in variability (§62.19).

A squared one-day loss rewards a term that shrinks the temperature anomalies (the conditional mean): the error gain is
second order, the loss of variability first order, and the core's error growth slows because the flow is calmer, not
because the model is better (§62.18). This script reads the stored one-day residuals of a world
(``noise_data.py --ref``: ``e0`` is the residual of the world WITHOUT the equation) and prints for every term of a pool

    gain      the share of the squared residual a per-layer coefficient on the term explains (fit year, held-out year)
    neutral   the same with the part of the term proportional to T′ taken out (per day and layer)
    damping   1 − neutral / gain: how much of the gain was a shrinkage of the anomalies
    dVar      the change of the anomaly variance the fitted term causes (K² in a day; negative: removes variability)

and writes OUT (JSON: the rows and the feedback text for the LLM that proposes drift terms, ``exp2.py --budget-file``).
It is the quick, grid-space form of the selection ``eq_select.py --neutral`` makes through the core. Lap / Dl terms need
the mesh operators: saved in the data file by ``noise_data.py`` (keys lap, dlam), or ``--world`` builds a world.

    python -I scripts/discovery/term_budget.py --data-file runs/noise/data.pt \
        --formula-json runs/eqipinn/pool.json:POOL26 --out runs/noise/budget.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery.eq_integral import split_terms  # noqa: E402
from ncore.discovery.noise_score import NoiseFit, budget_text, drift_budget  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", default="runs/noise/data.pt")
ap.add_argument("--formula-json", default=None, help="PATH:KEY of a pool (formulas[KEY].expr); its terms are scored")
ap.add_argument("--bodies", nargs="*", default=[], help="further terms in the grammar's text form (no coefficient)")
ap.add_argument("--ref", default="e0", help="the residual the terms are fitted to: e0 (world without the equation) or e")
ap.add_argument("--world", action="store_true", help="build a world for Lap / Dl (when the data file has no matrices)")
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--out", default=None)
a = ap.parse_args()

D = torch.load(a.data_file, weights_only=False)
ops = None
if a.world and "lap" not in D:
    from ncore.discovery.pi_target import PiTarget  # noqa: E402

    ops = PiTarget(a.data).ops
NF = NoiseFit(D, ops=ops)
bodies = list(a.bodies)
if a.formula_json:
    path, key = a.formula_json.rsplit(":", 1)
    expr = json.load(open(path))["formulas"][key]["expr"]
    bodies += [b for b in (G.to_text(n) for n in split_terms(G.parse(G.from_text(expr)))) if b not in bodies]
# the two parts of the equation attached to the data's world, as the core realised them (K/s; with their transfers)
fields = {"[attached: ω part]": {k: d["g_om"] for k, d in NF.sets.items()},
          "[attached: rest]": {k: d["g_rest"] for k, d in NF.sets.items()}}
rows = drift_budget(NF, bodies, ref=a.ref, fields=fields)
skipped = [b for b in bodies if b not in {r["body"] for r in rows}]
e2 = rows[0]["e2"] if rows else float("nan")
print(f"residual {a.ref}: mean square {e2:.4f} K² (layer means left out); {len(rows)} terms"
      + (f"; not evaluated (Lap / Dl need the mesh operators): {skipped}" if skipped else ""))
print(f"{'term':34s} {'gain fit':>9s} {'val':>7s} {'neutral fit':>12s} {'val':>7s} {'damping':>8s} {'dVar K²/d':>10s}")
for r in sorted(rows, key=lambda r: -r["gain_fit"]):
    print(f"{r['body'][:34]:34s} {100 * r['gain_fit'] / e2:8.2f}% {100 * r['gain_val'] / e2:6.2f}% "
          f"{100 * r['neutral_fit'] / e2:11.2f}% {100 * r['neutral_val'] / e2:6.2f}% "
          f"{100 * r['damping_share']:7.0f}% {r['var_rate']:+10.3f}")
text = budget_text([r for r in rows if not r["body"].startswith("[")])
print(text)
if a.out:
    json.dump({"data": a.data_file, "ref": a.ref, "rows": rows, "skipped": skipped, "feedback": text},
              open(a.out, "w"), indent=1)
