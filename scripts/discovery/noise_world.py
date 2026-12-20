"""From a selected noise structure to an ensemble world (design.md §62.16).

Takes a structure of scripts/discovery/noise_loop.py (summary.json: ``sppt`` or a run such as ``LLM:7``) and a variant
of scripts/ito_exchange.py that already holds the equation, and writes the variant with the equation's noise:

  * the state-dependent amplitudes: the equation's own parts as α (EQ_OM, EQ_REST) and the further amplitudes g_j(x)
    with their fitted size;
  * the stationary noise re-fitted: the temperature rows of the Π field's random force are scaled by
    sqrt(β₀ · var(e) / var(e₀)) per layer: β₀ is the share of the residual's variance the fit leaves to the stationary
    part, var(e)/var(e₀) what the equation has already taken off the residual the Π noise was fitted to (--no-ref-ratio
    leaves that factor out).

    python -I scripts/discovery/noise_world.py --summary runs/noise/loop/summary.json --key LLM:7 \
        --variant runs/ens/eq.arg --data-file runs/noise/data.pt --out runs/noise/w_llm
"""
import argparse
import json
import os

import torch
from ncore.device import save_host

ap = argparse.ArgumentParser()
ap.add_argument("--summary", required=True)
ap.add_argument("--key", default="sppt", help="'sppt', 'backscatter' or a run of the loop, e.g. LLM:7")
ap.add_argument("--variant", required=True, help="NAME=JSON file of an ito_exchange.py variant with an equation")
ap.add_argument("--data-file", default="runs/noise/data.pt")
ap.add_argument("--name", default=None)
ap.add_argument("--tau-days", type=float, default=1.0)
ap.add_argument("--n-c", type=int, default=8)
ap.add_argument("--no-ref-ratio", action="store_true")
ap.add_argument("--stationary-only", action="store_true", help="only the re-fitted stationary noise (a control)")
ap.add_argument("--fields", default=None,
                help="§62.22: the .pt of scripts/discovery/regime_noise.py with the regimes' own stationary noise "
                     "(the structure's names that start with S* are these fields, not expressions)")
ap.add_argument("--out", required=True, help="prefix: OUT.arg (the variant) and OUT_gain.pt (the Π noise gain)")
a = ap.parse_args()

S = json.load(open(a.summary))
fit = S[a.key] if a.key in ("sppt", "backscatter") else S["runs"][a.key]["structure"]
data = torch.load(a.data_file, weights_only=False)
name, _, js = open(a.variant).read().partition("=")
v = json.loads(js)
rows, P, n_max = data["rows_temp"], data["P"], data["n_max"]
ratio = torch.ones(len(rows), dtype=torch.float64)
if "e0" in data["fit"] and not a.no_ref_ratio:
    w = data["area"].double()
    var = lambda e: (e.double().square().mean(0) * w).sum(-1)  # noqa: E731  [L]
    ratio = (var(data["fit"]["e"]) / var(data["fit"]["e0"])).clamp(max=1.0)
beta0 = 1.0 if a.stationary_only else fit["beta0"] / (fit["beta0"] + sum(fit["beta"]))  # shares that sum to one
gain = torch.ones(n_max + 1, P, dtype=torch.float64)
gain[:, rows] = (beta0 * ratio).sqrt()[None]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
save_host({"gain": gain, "from": "noise_world", "structure": fit, "ratio": ratio.tolist(), "beta0": beta0},
           a.out + "_gain.pt")
v["pi_field"]["noise_gain"] = a.out + "_gain.pt"
noise = {"tau_days": a.tau_days, "n_c": a.n_c, "extra": []}
if not a.stationary_only:
    for n, amp in zip(fit["names"], fit["amp"]):
        if n.startswith("S*"):  # a regime's stationary field: in --fields
            continue
        if n == "EQ_OM":
            noise["alpha_om"] = amp
        elif n == "EQ_REST":
            noise["alpha_rest"] = amp
        elif n == "EQ_BACK":
            noise["backscatter"] = amp
        else:
            noise["extra"].append([n, amp])
    if a.fields:
        noise["fields"] = a.fields
    if S.get("patterns"):  # weakness 17: the measured scale and depth of the residual, not the 1500 km SPPT pattern
        noise["n_c"], noise["rho_v"] = S["patterns"]["n_c"], S["patterns"]["rho_v"]
        if S["patterns"].get("spectrum"):  # weakness 18: the residual's power per degree in place of the one length
            noise["spectrum"] = S["patterns"]["spectrum"]
    v["equation"]["noise"] = noise
name = a.name or os.path.basename(a.out)
open(a.out + ".arg", "w").write(f"{name}=" + json.dumps(v))
print(f"{name}: stationary T gain {[round(float(x), 3) for x in gain[0, rows]]}")
print(f"   structure {fit['names']} amp {[round(x, 4) for x in fit['amp']]} β₀ share {beta0:.3f} "
      f"gain val {fit['gain_val']:.2f} milli-nats; equation took {[round(float(1 - r), 3) for r in ratio]} of var(e₀)")
