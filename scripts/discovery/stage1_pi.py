"""Stage-1 LoRA for experiment II: teach the LLM the grammar on the variables it will actually see (T, Ta, Tm, Tz, Pa,
Z, D, ω/p, q, Dl, Lap), with the experiment-II prompt.

The first stage-1 LoRA (exp I) was trained before Ta/Pa/Tm/Tz/Z/Dl existed; in 576 exp-II proposals it never wrote Ta
or Pa, although Dl(Pa) is the best single term. Here each training task is a random unit-correct K/s term with random
(per-layer) coefficients, evaluated on real 2016 states; the prompt carries that term's own correlations (the same
``piprompt.correlations`` the search uses), the answer is the term.

    python -I scripts/discovery/stage1_pi.py --llm /home/user/hf/Qwen3-0.6B --out runs/discovery/stage1_pi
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
from ncore.discovery import llm as LM  # noqa: E402
from ncore.discovery import piprompt as PP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="/home/user/hf/Qwen3-0.6B")
ap.add_argument("--data-file", default="runs/discovery/pi_data.pt")
ap.add_argument("--out", default="runs/discovery/stage1_pi")
ap.add_argument("--n", type=int, default=1000, help="training tasks (10 % more are held out)")
ap.add_argument("--micro", type=int, default=2)
ap.add_argument("--epochs", type=float, default=1.0)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.txt"), "a")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


D = torch.load(a.data_file, weights_only=False)
op = G.LapOp(D["lap"], D["dlam"])
CTX = [{**{k: b[k] for k in G.STATE}, "core": op} for b in D["train"][:2]]  # 2 batches of 2016 states: enough for a summary
L = CTX[0]["T"].shape[-2]

BODY_UNITS = [G.TARGET_UNIT, G.UNIT["Ta"], G.UNIT["D"], G.UNIT["Pa"]]
pool_path = os.path.join(a.out, "pool.json")
if os.path.exists(pool_path):
    pool = json.load(open(pool_path))
else:
    rng = np.random.default_rng(0)
    pool, seen, t0 = [], set(), time.time()
    while len(pool) < int(a.n * 1.1):
        # the free coefficient carries any units, so the body may be K/s, K (Ta), 1/s (D) or dimensionless (Pa)
        u = BODY_UNITS[int(rng.integers(len(BODY_UNITS)))]
        body = G.typed_expr(rng, u, max_depth=int(rng.integers(1, 5)))
        toks = ["Mul", "cz" if rng.random() < 0.6 else "c"] + body
        nd, why = G.check(toks, CTX[:1])
        if why or G.n_coef(nd) > 2 or not any(t in G.STATE for t in G.tokens_of(nd)):
            continue
        try:
            key = G.canonical(nd)
        except Exception:  # noqa: BLE001
            continue
        if key in seen:
            continue
        coef = torch.tensor(rng.uniform(0.2, 2.0, G.n_coef(nd, L)), dtype=torch.float64)
        with torch.no_grad():
            ys = [G.evaluate(nd, c, coef).expand_as(c["T"]) for c in CTX]
        if not all(torch.isfinite(y).all() for y in ys) or float(ys[0].abs().max()) == 0:
            continue
        s = PP.correlations(ys, CTX)
        if any(v != v for v in s.values()):
            continue
        seen.add(key)
        pool.append({"text": G.to_text(nd), "summary": s})
    json.dump(pool, open(pool_path, "w"))
    log(f"pool: {len(pool)} tasks ({time.time() - t0:.0f} s)")
hold, train = pool[a.n:], pool[: a.n]
used = {v for p in train for v in G.tokens_of(G.parse(G.from_text(p["text"]))) if v in G.STATE or v in ("Dl", "Lap")}
log(f"variables and operators in the training answers: {sorted(used)}")

lora_path = os.path.join(a.out, "lora.pt")
if os.path.exists(lora_path):
    tok, model = LM.load(a.llm, lora=lora_path)
else:
    tok, model = LM.load(a.llm)
    LM.sft(tok, model, [(PP.prompt(p["summary"]), p["text"]) for p in train], epochs=a.epochs, lr=1e-4, batch=8,
           log=log, micro=a.micro)
    LM.save_lora(model, lora_path)
model.eval()

# held-out: syntax, K/s units, the same term (span-equivalent), and which variables the model writes at all
res = {"syntax": 0, "units": 0, "structure": 0}
written = {}
for k, p in enumerate(hold):
    tk = G.from_text(LM.generate(tok, model, PP.prompt(p["summary"]), 1, seed=k)[0])
    nd, why = G.check(tk, CTX[:1])
    if nd is not None:
        res["syntax"] += 1
        for v in G.tokens_of(nd):
            if v in G.STATE or v in ("Dl", "Lap"):
                written[v] = written.get(v, 0) + 1
    if nd is not None and why is None:
        res["units"] += 1
        try:
            res["structure"] += bool(G.equivalent(nd, G.parse(G.from_text(p["text"])), CTX[:1], tol=1e-5))
        except Exception:  # noqa: BLE001
            pass
res = {k: v / len(hold) for k, v in res.items()}
res["written"] = dict(sorted(written.items()))
json.dump(res, open(os.path.join(a.out, "holdout.json"), "w"), indent=1)
log(f"held-out (n={len(hold)}): {json.dumps(res)}")
