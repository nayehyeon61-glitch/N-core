"""Stage-1 LoRA for experiment II: teach the LLM the grammar on the variables it will actually see (T, Ta, Tm, Tz, Pa,
Z, D, ω/p, q, Dl, Lap), with the experiment-II prompt.

The first stage-1 LoRA (exp I) was trained before Ta/Pa/Tm/Tz/Z/Dl existed; in 576 exp-II proposals it never wrote Ta
or Pa, although Dl(Pa) is the best single term. Here each training task is a random unit-correct K/s term with random
(per-layer) coefficients, evaluated on real 2016 states; the prompt carries that term's own correlations (the same
``piprompt.correlations`` the search uses), the answer is the term.

    python -I scripts/discovery/stage1_pi.py --llm /home/user/hf/Qwen3-0.6B --out runs/discovery/stage1_pi

``--ef-steps N`` also trains the edit model (Edit Flow over the expression tokens) for experiment II, on the same
tasks and conditioned on the same summary (design.md §63). Until now it was trained and used in experiment I only.
Its training pairs end in the task's answer and start from random tokens, from the answer with random faults, or,
with ``--ef-drafts M``, from what the LoRA-tuned LLM itself wrote for the task: the pair the search then uses
(LLM draft → edit). ``--gates`` adds tasks whose term stands under a regime's gate (the data file must carry Gl, Gt)
and gives the edit model the gates as tokens. ``--ef-size plus`` is the size for a GPU.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.discovery import editflow as EF  # noqa: E402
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
ap.add_argument("--sft-batch", type=int, default=8)
ap.add_argument("--ef-steps", type=int, default=0, help="training steps of the edit model (0: none)")
ap.add_argument("--ef-size", default="base", choices=sorted(EF.SIZES))
ap.add_argument("--ef-batch", type=int, default=32)
ap.add_argument("--ef-lr", type=float, default=3e-4)
ap.add_argument("--ef-drafts", type=int, default=0,
                help="training tasks for which the tuned LLM writes a draft: a third of the edit model's pairs then "
                     "start from the LLM's own answer")
ap.add_argument("--gates", action="store_true", help="a third of the tasks under a gate (Gl, Gt, both)")
ap.add_argument("--device", default=None, help="device of the edit model (default: cuda when there is one)")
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
HAS_GATES = all(g in D["train"][0] for g in G.GATES)
if a.gates and not HAS_GATES:
    raise SystemExit(f"--gates: {a.data_file} has no gate fields {G.GATES} (make it again with pi_data.py)")
KEYS = G.STATE + (G.GATES if HAS_GATES else ())
CTX = [{**{k: b[k] for k in KEYS}, "core": op} for b in D["train"][:2]]  # 2 batches of 2016 states: enough for a summary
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
        if a.gates and rng.random() < 1 / 3:  # the term of one regime: Mul(Gl, body), Mul(Gt, body) or both gates
            for g in (("Gl",), ("Gt",), ("Gl", "Gt"))[int(rng.integers(3))]:
                body = ["Mul", g] + body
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
    LM.sft(tok, model, [(PP.prompt(p["summary"], gates=a.gates), p["text"]) for p in train], epochs=a.epochs, lr=1e-4,
           batch=a.sft_batch, log=log, micro=a.micro)
    LM.save_lora(model, lora_path)
model.eval()



def grade(tokens: list[str], answer: str, res: dict, written: dict | None = None):
    """Syntax, K/s units, the same term (span-equivalent) of one answer; which variables it writes at all."""
    nd, why = G.check(tokens, CTX[:1])
    if nd is not None:
        res["syntax"] += 1
        if written is not None:
            for v in G.tokens_of(nd):
                if v in G.STATE or v in G.GATES or v in ("Dl", "Lap"):
                    written[v] = written.get(v, 0) + 1
    if nd is not None and why is None:
        res["units"] += 1
        try:
            res["structure"] += bool(G.equivalent(nd, G.parse(G.from_text(answer)), CTX[:1], tol=1e-5))
        except Exception:  # noqa: BLE001
            pass


res = {"syntax": 0, "units": 0, "structure": 0}
written, hold_drafts = {}, []
for k, p in enumerate(hold):
    hold_drafts.append(G.from_text(LM.generate(tok, model, PP.prompt(p["summary"], gates=a.gates), 1, seed=k)[0]))
    grade(hold_drafts[-1], p["text"], res, written)
res = {k: v / len(hold) for k, v in res.items()}
res["written"] = dict(sorted(written.items()))
log(f"held-out LLM (n={len(hold)}): {json.dumps(res)}")
out = {**res, "LLM": res}

# ---------------------------------------------------------------- the edit model of experiment II (§63)
if a.ef_steps > 0:
    vocab = EF.VOCAB_PLUS if a.gates else G.VOCAB
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ef_path = os.path.join(a.out, "editflow.pt")

    def known(tokens):  # an LLM answer can hold a word outside the vocabulary: such a draft is not a start
        return all(t in vocab for t in tokens)

    if os.path.exists(ef_path):
        net, _ = EF.load(ef_path, dev)
    else:
        drafts = {}
        if a.ef_drafts:  # the tuned LLM's own answers on training tasks (its mistakes are what the edits repair)
            t0 = time.time()
            for i in range(min(a.ef_drafts, len(train))):
                tk = G.from_text(LM.generate(tok, model, PP.prompt(train[i]["summary"], gates=a.gates), 1, seed=10_000 + i)[0])
                if known(tk) and 0 < len(tk) <= EF.SIZES[a.ef_size]["max_len"]:
                    drafts[i] = EF.ids(tk, vocab)
            log(f"edit model: {len(drafts)} LLM drafts of {min(a.ef_drafts, len(train))} tasks ({time.time() - t0:.0f} s)")
        net = EF.EditFlowNet(n_cond=len(PP.COND_KEYS) + 1, vocab=vocab, **EF.SIZES[a.ef_size]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.ef_lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.ef_lr, total_steps=a.ef_steps, pct_start=0.05)
        answers = [EF.ids(G.from_text(p["text"]), vocab) for p in train]
        conds = torch.stack([PP.feature_vector(p["summary"]) for p in train])
        rng, t0 = np.random.default_rng(1), time.time()
        net.train()
        for step in range(a.ef_steps):
            k = rng.integers(0, len(train), a.ef_batch)
            pairs = [(EF.start_of(answers[i], rng, drafts.get(int(i)), net.nv), answers[i]) for i in k]
            loss = EF.batch_loss(net, pairs, conds[k], rng)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0 or step == a.ef_steps - 1:
                log(f"edit model step {step + 1}/{a.ef_steps} loss {float(loss):.3f} ({time.time() - t0:.0f} s)")
        EF.save(net, ef_path, cond_keys=list(PP.COND_KEYS) + ["log10 rms"], size=a.ef_size, steps=a.ef_steps,
                drafts=len(drafts), gates=bool(a.gates))
        net.eval()
    # held-out: the edit model from random tokens, and the LLM's held-out answers passed through it (from s = 0.5)
    gen, rng = torch.Generator().manual_seed(0), np.random.default_rng(2)
    for name in ("EditFlow", "LLM+EditFlow"):
        r = {"syntax": 0, "units": 0, "structure": 0}
        for k, p in enumerate(hold):
            c = PP.feature_vector(p["summary"])
            if name == "EditFlow":
                x = EF.sample(net, EF.random_tokens(rng, net.nv), c, gen, max_len=net.max_len)
            elif known(hold_drafts[k]) and 0 < len(hold_drafts[k]) <= net.max_len:  # the net has no place beyond
                x = EF.sample(net, EF.ids(hold_drafts[k], vocab), c, gen, s0=0.5, max_len=net.max_len)
            else:
                x = EF.sample(net, EF.random_tokens(rng, net.nv), c, gen, max_len=net.max_len)
            grade(EF.toks(x, vocab), p["text"], r)
        out[name] = {k: v / len(hold) for k, v in r.items()}
        log(f"held-out {name} (n={len(hold)}): {json.dumps(out[name])}")
json.dump(out, open(os.path.join(a.out, "holdout.json"), "w"), indent=1)
