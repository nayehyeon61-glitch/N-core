"""The feedback loop of the equation's noise structure (design.md §62.16).

    LLM proposes noise amplitudes g(x)  →  fast score (variance of the one-day residual, ncore/discovery/noise_score.py)
      →  the fit's feedback as text (the structure so far, where the error is still larger than the noise, the best
         candidates)  →  LLM proposes again  …  →  the selected structure goes to the ensemble forecasts.

Methods: LLM (with the feedback), LLM_NOFB (the same prompt without the feedback lines: what the loop adds), LLM_HINT
(feedback and the two textbooks' hints, §62.17), RANDOM (typed random expressions of the grammar: what the LLM adds),
TEXTBOOK (the hand-written amplitudes of noise_score.TEXTBOOK after Pope and Strogatz, no search). The equation's own
two parts (EQ_OM = change of the static stability × ω/p, EQ_REST = its other terms: the SPPT form of §62.15) are
always in the pool.

    python -I scripts/discovery/noise_data.py --run runs/eqipinn/kcomp2/best --q-cap --out runs/noise/data.pt
    python -I scripts/discovery/noise_loop.py --data-file runs/noise/data.pt --out runs/noise/loop
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery.eq_integral import split_terms  # noqa: E402
from ncore.discovery.noise_score import (EQ_ALWAYS, EQ_BACK, EQ_PARTS, EXAMPLES, TEXTBOOK, NoiseFit,  # noqa: E402
                                         prompt, strip_coefficient)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--data-file", default="runs/noise/data.pt")
ap.add_argument("--out", default="runs/noise/loop")
ap.add_argument("--llm", default="/home/user/hf/Qwen3-0.6B")
ap.add_argument("--lora", default=None)
ap.add_argument("--methods", nargs="+", default=["TEXTBOOK", "RANDOM", "LLM", "LLM_NOFB", "LLM_HINT"])
ap.add_argument("--seeds", type=int, nargs="+", default=[7])
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--per-round", type=int, default=24)
ap.add_argument("--kmax", type=int, default=3, help="most amplitudes in the selected structure")
ap.add_argument("--min-gain", type=float, default=0.5, help="milli-nats a further amplitude must add on the fit year")
ap.add_argument("--pool-top", type=int, default=8, help="the selection looks at the best single amplitudes only")
ap.add_argument("--no-world", action="store_true", help="pointwise candidates only (no Lap / Dl: the core is not built)")
ap.add_argument("--gates", action="store_true",
                help="§62.22: the regimes' gates (Gl land, Gt tropics) are part of the candidates' context and of the "
                     "prompt, with the excess error by regime as feedback: the LLM may propose Mul(Gl, …) amplitudes")
ap.add_argument("--core-feedback", default=None,
                help="ens_centre.py's JSON (its 'feedback' text) or a text file: the ensemble check of the current "
                     "noise structure through the core (spread / centre by lead, activity by band), added to the "
                     "feedback of every prompt (not to LLM_NOFB's)")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
os.makedirs(a.out, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


CORE_FB = None
if a.core_feedback:  # the in-core check of the current structure (ens_centre.py --feedback), as text
    CORE_FB = open(a.core_feedback).read()
    try:
        CORE_FB = json.loads(CORE_FB)["feedback"]
    except ValueError:
        pass
DATA = torch.load(a.data_file, weights_only=False)
ops = None
if not a.no_world and "lap" not in DATA:  # a file of noise_data.py from 12-20 on carries the mesh operators itself
    from ncore.discovery.pi_target import PiTarget
    ops = PiTarget(a.data).ops
GATES = None
if a.gates:
    from ncore.discovery.regimes import gates_from_static
    GATES = gates_from_static(DATA["lat"].double().numpy(), a.data)
NF = NoiseFit(DATA, ops=ops, gates=GATES)
CTX0 = [{k: (v[:2] if torch.is_tensor(v) else v) for k, v in NF.ctx("fit").items()}] if NF.ops is not None else None
log(f"data {a.data_file}: fit {tuple(NF.z2['fit'].shape)}, val {tuple(NF.z2['val'].shape)}")
SPPT = NF.fit(list(EQ_PARTS))
log(f"SPPT form (the equation's own parts): gain fit {SPPT['gain_fit']:.2f} val {SPPT['gain_val']:.2f} milli-nats, "
    f"share {SPPT['share']:.3f}, alpha {[round(x, 3) for x in SPPT['amp']]}")
BACK = NF.fit([EQ_BACK])
log(f"backscatter partner alone: gain fit {BACK['gain_fit']:.2f} val {BACK['gain_val']:.2f} milli-nats, share "
    f"{BACK['share']:.3f}, a_b {BACK['amp'][0]:.3f} (backscatter ratio a_b²/2 = {BACK['amp'][0] ** 2 / 2:.3f})")
log(f"fluctuation–dissipation numbers (K² in a day): the equation removes {NF.fdr['removed_gross']:.3f} where it damps "
    f"(net {NF.fdr['removed_net']:.3f}); squared one-day residual {NF.fdr['residual_e2']:.3f}; anomaly variance "
    f"{NF.fdr['anomaly_var']:.2f} K²")
CACHE, SINGLE, cand_f = {}, {}, open(os.path.join(a.out, "candidates.jsonl"), "a")


def score(tokens, method, seed, rnd, k):
    rec = {"method": method, "seed": seed, "round": rnd, "k": k, "raw": " ".join(tokens)}
    node, why = G.check(tokens, CTX0)
    if not why and method.startswith("LLM") and G.to_text(node) in EXAMPLES:
        why = "a copy of the prompt's format example"  # not the LLM's own proposal
    if why:
        rec["rejected"] = why
        cand_f.write(json.dumps(rec) + "\n")
        return None
    try:
        bodies = sorted({G.to_text(strip_coefficient(b)) for b in split_terms(node)})
    except ValueError:  # a coefficient inside an operator: not a sum of amplitudes
        rec["rejected"] = "not a sum of coefficient × amplitude terms"
        cand_f.write(json.dumps(rec) + "\n")
        return None
    key = " + ".join(bodies)
    if key not in CACHE:
        ok = all(NF.add(b) for b in bodies)
        if ok:
            f = NF.fit(bodies)
            for b in bodies:  # the single amplitude's own gain on the fit year ranks the pool
                if b not in SINGLE:
                    SINGLE[b] = f["gain_fit"] if len(bodies) == 1 else NF.fit([b])["gain_fit"]
            CACHE[key] = {"expr": G.to_text(node), "bodies": bodies, "train": f["gain_fit"], "val": f["gain_val"],
                          "share": f["share"], "size": len(tokens)}
        else:
            CACHE[key] = None
    e = CACHE[key]
    if e is None:
        rec["rejected"] = "cannot be evaluated" + ("" if NF.ops is not None else " (Lap / Dl need the core)")
    else:
        rec.update(e)
    cand_f.write(json.dumps(rec) + "\n")
    return e


def pareto(cands):
    front = []
    for c in sorted(cands, key=lambda c: (c["size"], -c["val"])):
        if not front or c["val"] > front[-1]["val"] + 1e-6:
            front.append(c)
    return front


def elites_of(front):
    if not front:
        return []
    out = []
    for e in (max(front, key=lambda c: c["val"]), min(front, key=lambda c: c["size"])):
        if e not in out:
            out.append(e)
    return out


def select(pool):
    """Forward selection of at most --kmax amplitudes on the fit year; the equation's own parts are candidates too."""
    names, best = [], NF.fit([])
    top = sorted(pool, key=lambda b: -SINGLE.get(b, -1e9))[:a.pool_top]
    cands = [c for c in dict.fromkeys(list(EQ_ALWAYS) + top) if c in NF.reg or NF.add(c)]
    while len(names) < a.kmax:
        trials = [(NF.fit(names + [c]), c) for c in cands if c not in names]
        if not trials:
            break
        f, c = max(trials, key=lambda t: t[0]["gain_fit"])
        if f["gain_fit"] < best["gain_fit"] + a.min_gain:
            break
        names, best = names + [c], f
    return best


TOK = MODEL = None
if any(m.startswith("LLM") for m in a.methods):
    from ncore.discovery import llm as LM

    TOK, MODEL = LM.load(a.llm, lora=a.lora if a.lora and os.path.exists(a.lora) else None)
    MODEL.eval()

summary = {"data": a.data_file, "sppt": SPPT, "backscatter": BACK, "fdr": NF.fdr, "runs": {}}
for seed in a.seeds:
    for m in a.methods:
        t_m = time.time()
        rng = np.random.default_rng(seed)
        seen, pool, n_valid, model, front = [], [], 0, None, []
        for rnd in range(1 if m == "TEXTBOOK" else a.rounds):
            if m.startswith("LLM"):
                text = prompt(NF, model, elites_of(front), feedback=m != "LLM_NOFB", hints=m == "LLM_HINT",
                              core=CORE_FB)
                if rnd == 0 or rnd == a.rounds - 1:
                    open(os.path.join(a.out, f"prompt_{m}_{seed}_{rnd}.txt"), "w").write(text)
                props = [G.from_text(t) for t in LM.generate(TOK, MODEL, text, a.per_round, seed=seed * 100 + rnd)]
            elif m == "TEXTBOOK":
                props = [G.from_text(f"Mul(c, {b})") for b in TEXTBOOK]
            else:
                props = [["Mul", "c"] + G.typed_expr(rng, G.TARGET_UNIT, max_depth=int(rng.integers(2, 5)))
                         for _ in range(a.per_round)]
            for k, tk in enumerate(props):
                e = score(tk, m, seed, rnd, k)
                if e is not None:
                    n_valid += 1
                    if e not in seen:
                        seen.append(e)
                    pool += [b for b in e["bodies"] if b not in pool]
            front = pareto(seen)
            model = select(pool)
            # memory: only the regressors the next selection can use stay (the others are computed again if needed)
            NF.forget(set(sorted(pool, key=lambda b: -SINGLE.get(b, -1e9))[:a.pool_top]) | set(model["names"]))
            log(f"seed {seed} {m} round {rnd}: valid {n_valid}/{(rnd + 1) * len(props)}, unique {len(seen)}, "
                f"structure {model['names']} β {[round(b, 3) for b in model['beta']]} β₀ {model['beta0']:.3f} "
                f"gain fit {model['gain_fit']:.2f} val {model['gain_val']:.2f}")
            log(f"   front {[(f['expr'], round(f['val'], 2), f['size']) for f in front][:4]}")
        summary["runs"][f"{m}:{seed}"] = {"valid": n_valid, "unique": len(seen), "budget": a.rounds * a.per_round,
                                          "front": front, "structure": model, "unexplained": NF.unexplained(model),
                                          "pool": pool, "seconds": time.time() - t_m}
        cand_f.flush()
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
log(f"done ({time.time() - T0:.0f} s)")
