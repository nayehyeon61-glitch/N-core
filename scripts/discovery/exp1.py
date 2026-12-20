"""Experiment I of the equation-discovery design (2026-12-18): recover the masked adiabatic term of N-core's temperature
equation with three generators at equal budget, fit coefficients by the integral loss, select on validation, test on
held-out initial states.

  stage 1   Qwen3 LoRA SFT on synthetic masked-term tasks; Edit Flow trained on (random | corrupted) → answer pairs
  stage 2   per seed: C = LLM alone, D = Edit Flow from random tokens, E = LLM draft + Edit Flow; one second LoRA
            update on candidates scored inside the training ICs (E_noft = E with the first-round LLM)
  stage 3   coefficients by the integral loss (Adam, standardized), selection on validation ICs, test on held-out ICs

Outputs (runs/discovery/<out>/): config.json, candidates.jsonl, metrics.csv, selected_eq.txt, summary.json, log.txt.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from ncore.discovery import editflow as EF
from ncore.discovery import grammar as G
from ncore.discovery import tasks as TK
from ncore.discovery.harness import Harness
from ncore.dynamics.primitive import KAPPA
from ncore.dynamics.sigma_dual import SigmaDualState

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--truth", default="runs/discovery/truth")
ap.add_argument("--task", default="original", choices=["original", "hidden_coef", "hidden_struct"])
ap.add_argument("--out", default="runs/discovery/exp1_original")
ap.add_argument("--llm", default="/home/user/hf/Qwen3-0.6B")
ap.add_argument("--stage1", default="runs/discovery/stage1", help="dir of the stage-1 LoRA and edit model (reused)")
ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 37])
ap.add_argument("--budget", type=int, default=32)
ap.add_argument("--pool", type=int, default=1500)
ap.add_argument("--sft-epochs", type=float, default=1.0)
ap.add_argument("--ef-steps", type=int, default=3000)
ap.add_argument("--adam", type=int, default=30)
ap.add_argument("--n-fit", type=int, default=6, help="training ICs for the integral coefficient fit")
ap.add_argument("--top", type=int, default=4)
ap.add_argument("--micro", type=int, default=2, help="LoRA micro-batch (gradient accumulation to 8)")
ap.add_argument("--methods", nargs="+", default=["C", "D", "E", "E_noft"])
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
os.makedirs(a.out, exist_ok=True)
os.makedirs(a.stage1, exist_ok=True)
LOG = open(os.path.join(a.out, "log.txt"), "a")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


T_START = time.time()
H = Harness(a.data)
core = H.core
truth = torch.load(os.path.join(a.truth, f"{a.task}.pt"))
secret = json.load(open(os.path.join(a.truth, "secret.json")))
splits = np.array(truth["splits"])
idx = {k: np.where(splits == k)[0] for k in ("train", "val", "test")}
dates = truth["dates"]
HOURS = (6, 12, 24, 48, 72)


def st(h, ii):
    p = truth["states"][h]
    return SigmaDualState(*(p[k][ii] for k in ("u", "temp", "q", "lnps")))


# the answer of this task (never shown to a generator; only for scoring and for the simulated tendency)
T0 = secret["T0"]
if a.task == "original":
    ANSWER, TRUE_FN, TRUE_C = "Mul(c, Mul(T, omega_p))", (lambda c: KAPPA * c["T"] * c["omega_p"]), [KAPPA]
elif a.task == "hidden_coef":
    kh = secret["kappa_hidden"]
    ANSWER, TRUE_FN, TRUE_C = "Mul(c, Mul(T, omega_p))", (lambda c: kh * c["T"] * c["omega_p"]), [kh]
else:
    bh = secret["b_hidden"]
    ANSWER = "Mul(c, Mul(Mul(T, omega_p), Add(one, Mul(c, Tanh(Div(Sub(T, T0), T0))))))"
    TRUE_FN = lambda c: KAPPA * c["T"] * c["omega_p"] * (1 + bh * torch.tanh((c["T"] - T0) / T0))  # noqa: E731
    TRUE_C = [KAPPA, bh]
ANS = G.parse(G.from_text(ANSWER))

# ---------------------------------------------------------------- residual of the training states (simulated truth)
H.set_mode("candidate", TRUE_FN)
ctx_tr, res_tr = [], []
for h in (0, 6, 12):
    for i in idx["train"]:
        c, f_rest, term = H.context(st(h, [i]))
        ctx_tr.append(G.numpy_ctx(c))
        res_tr.append(term.double())
H.set_mode("original")
summ = TK.summary(res_tr, ctx_tr)
log(f"task {a.task}: residual summary {json.dumps({k: round(v, 4) for k, v in summ.items()})}")
PROMPT = TK.prompt("K/s", summ)
COND = TK.feature_vector(summ, "K/s")
sig_T = float(torch.stack([truth["states"][h]["temp"][idx["train"]] for h in (0,) + HOURS]).std())

# ---------------------------------------------------------------- integral loss
def mse_w(x, y, s):
    dp = core.layer_dp(torch.exp(s.lnps))
    w = core.area_cell * dp
    return ((x - y) ** 2 * w).sum((-2, -1)) / w.sum((-2, -1))  # per IC


def run_mode(fn, ii, hours, grad=False):
    s0 = st(0, ii)
    bc = boundaries(ii)
    if fn is None:
        H.set_mode("masked")
    elif fn == "original":
        H.set_mode("original")
    else:
        H.set_mode("candidate", fn)
    try:
        return H.run(s0, bc, hours, grad=grad)
    finally:
        H.set_mode("original")


_BC = {}


def boundaries(ii):
    key = tuple(int(i) for i in ii)
    if key not in _BC:
        x0, t0 = H.fc.initial_state([dates[i] for i in ii])
        x0 = {k: v.to(core.dsigma.dtype) for k, v in x0.items()}
        _BC[key] = H.boundary(x0, t0)
    return _BC[key]


def int_loss(out, ii, hours):
    """L_int per IC = Σ_τ w_τ MSE_W(T)/σ_T² (uniform w_τ), and the 'finite' flag."""
    ls = []
    for s, h in zip(out, hours):
        y = st(h, ii)
        ls.append(mse_w(s.temp, y.temp, y) / sig_T**2)
    L = torch.stack(ls).mean(0)
    return L


def cand_fn(node, coef):
    return lambda c: G.evaluate(node, c, coef.to(c["T"].dtype))  # noqa: E731


def regress(node):
    return G.fit_coefficients(node, ctx_tr, res_tr)


fit_ii = idx["train"][: a.n_fit]
screen_ii = idx["train"][a.n_fit: 2 * a.n_fit]


def screen_loss(node, coef):
    """Short integral error (6, 12 h) on the other training ICs with the regressed coefficients."""
    with torch.no_grad():
        out = run_mode(cand_fn(node, coef), screen_ii, (6, 12))
        L = int_loss(out, screen_ii, (6, 12))
    v = float(L.mean())
    return v if np.isfinite(v) else float("inf")


def integral_fit(node, c0):
    """Adam on standardized coefficients c = c0 + θ·max(|c0|, 1e-3), loss at 6 and 12 h on the fit ICs."""
    scale = c0.abs().clamp_min(1e-3)
    th = torch.zeros_like(c0, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.05)
    best = (float("inf"), c0.clone())
    for k in range(a.adam):
        c = c0 + th * scale
        out = run_mode(cand_fn(node, c), fit_ii, (6, 12), grad=True)
        L = int_loss(out, fit_ii, (6, 12)).mean()
        if not torch.isfinite(L):
            break
        if float(L) < best[0]:
            best = (float(L), c.detach().clone())
        opt.zero_grad()
        L.backward()
        opt.step()
    return best[1], best[0]


def eval_split(node, coef, ii, hours=(3, 6, 12, 24, 48, 72)):
    fn = "original" if node == "A" else (None if node == "B" else cand_fn(node, coef))
    with torch.no_grad():
        out = run_mode(fn, ii, hours)
    res = {}
    for s, h in zip(out, hours):
        if h in truth["states"]:
            y = st(h, ii)
        else:  # 3 h: the original core's state (experiment I truth is the original core only for task original)
            y = None
        if y is None:
            continue
        lt = (mse_w(s.temp, y.temp, y) / sig_T**2)
        res[h] = {"T": lt.tolist(),
                  "u_rms": ((s.u - y.u) ** 2).mean((-2, -1)).sqrt().tolist(),
                  "lnps_rms": ((s.lnps - y.lnps) ** 2).mean(-1).sqrt().tolist(),
                  "finite": torch.isfinite(s.temp).flatten(1).all(1).tolist()}
    return res, out


def kappa_equiv(node, coef):
    """Effective κ of a candidate: least-squares ratio of its term to T·ω/p on the training states (the canonical
    form c·T·ω/p); None if the structure is not of that form."""
    with torch.no_grad():
        g = torch.cat([G.evaluate(node, c, coef).flatten() for c in ctx_tr])
        b = torch.cat([(c["T"] * c["omega_p"]).flatten() for c in ctx_tr])
    return float((g * b).sum() / (b * b).sum())


# ---------------------------------------------------------------- stage 1 (shared by all seeds and tasks)
def stage1():
    pool_path = os.path.join(a.stage1, "pool.json")
    if os.path.exists(pool_path):
        pool = json.load(open(pool_path))
    else:
        t = time.time()
        pool = TK.make_pool(ctx_tr[:2], a.pool, seed=0)
        json.dump(pool, open(pool_path, "w"))
        log(f"stage 1 pool: {len(pool)} tasks ({time.time() - t:.0f} s)")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pool))
    hold = set(perm[: len(pool) // 10].tolist())
    train_pool = [p for i, p in enumerate(pool) if i not in hold]
    hold_pool = [p for i, p in enumerate(pool) if i in hold]
    # edit model
    ef_path = os.path.join(a.stage1, "editflow.pt")
    net = EF.EditFlowNet(n_cond=len(COND))
    if os.path.exists(ef_path):
        net.load_state_dict(torch.load(ef_path))
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        t = time.time()
        for step in range(a.ef_steps):
            batch = [train_pool[int(i)] for i in rng.integers(0, len(train_pool), 32)]
            pairs, conds = [], []
            for p in batch:
                x1 = EF.ids(p["tokens"])
                x0 = EF.random_tokens(rng) if rng.random() < 0.5 else EF.corrupt(x1, rng)
                pairs.append((x0, x1))
                conds.append(TK.feature_vector(p["summary"], p["unit"]))
            loss = EF.batch_loss(net, pairs, torch.stack(conds), rng)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if step % 200 == 0 or step == a.ef_steps - 1:
                log(f"edit flow step {step + 1}/{a.ef_steps} loss {float(loss):.3f} ({time.time() - t:.0f} s)")
        torch.save(net.state_dict(), ef_path)
    net.eval()
    # LLM
    from ncore.discovery import llm as LM
    lora_path = os.path.join(a.stage1, "lora.pt")
    if os.path.exists(lora_path):
        tok, model = LM.load(a.llm, lora=lora_path)
        model.eval()
    else:
        tok, model = LM.load(a.llm)
        ex = [(TK.prompt(p["unit"], p["summary"]), p["text"]) for p in train_pool]
        LM.sft(tok, model, ex, epochs=a.sft_epochs, lr=1e-4, batch=8, log=log, micro=a.micro)
        LM.save_lora(model, lora_path)
    # held-out family metrics (syntax, units, structure recovery) for both generators
    hold_eval = os.path.join(a.stage1, "holdout.json")
    if not os.path.exists(hold_eval):
        hm = {"LLM": [0, 0, 0], "EditFlow": [0, 0, 0]}
        gen = torch.Generator().manual_seed(0)
        sub = hold_pool[:40]
        for k, p in enumerate(sub):
            tgt = G.parse(p["tokens"])
            outs = {"LLM": G.from_text(LM.generate(tok, model, TK.prompt(p["unit"], p["summary"]), 1, seed=k)[0]),
                    "EditFlow": EF.toks(EF.sample(net, EF.random_tokens(rng), TK.feature_vector(p["summary"], p["unit"]),
                                                  gen))}
            for name, tk in outs.items():
                try:
                    nd = G.parse(tk)
                    hm[name][0] += 1
                    if G.unit(nd) == TK.UNITS[p["unit"]]:
                        hm[name][1] += 1
                        if G.n_coef(nd) == G.n_coef(tgt) and G.equivalent(nd, tgt, ctx_tr[:1], tol=1e-5):
                            hm[name][2] += 1
                except (G.ParseError, G.UnitError, Exception):  # noqa: BLE001
                    pass
        res = {k: {"syntax": v[0] / len(sub), "units": v[1] / len(sub), "structure": v[2] / len(sub)}
               for k, v in hm.items()}
        json.dump(res, open(hold_eval, "w"), indent=1)
        log(f"stage 1 held-out tasks (n={len(sub)}): {res}")
    return pool, train_pool, net, tok, model, LM


pool, train_pool, NET, TOK, MODEL, LM = stage1()
from peft import get_peft_model_state_dict  # noqa: E402

STAGE1 = {k: v.detach().clone() for k, v in get_peft_model_state_dict(MODEL).items()}
CFG = {"task": a.task, "commit": os.popen("git rev-parse HEAD").read().strip(), "llm": a.llm, "lora_rank": 16,
       "lora_alpha": 32, "lr": 1e-4, "sft_epochs": a.sft_epochs, "edit_steps": a.ef_steps, "seeds": a.seeds,
       "budget": a.budget, "adam": a.adam, "world": "c3 (Π, Itô off)", "substeps_per_day": 16, "mesh": "dual icosahedral",
       "hours": HOURS, "splits": {k: [dates[i] for i in v] for k, v in idx.items()}, "methods": a.methods}
json.dump(CFG, open(os.path.join(a.out, "config.json"), "w"), indent=1)

# ---------------------------------------------------------------- stage 2–3 per seed
CACHE = {}  # canonical → (coef_reg, screen, coef_int, fit_loss, val)
cand_f = open(os.path.join(a.out, "candidates.jsonl"), "a")


def score(tokens: list[str], method: str, seed: int, k: int):
    rec = {"method": method, "seed": seed, "k": k, "raw": " ".join(tokens)}
    node, why = G.check(tokens, ctx_tr[:2])
    if why:
        rec["rejected"] = why
        return rec, None
    rec["expr"] = G.to_text(node)
    try:
        key = G.canonical(node)
    except Exception:  # noqa: BLE001
        key = G.to_text(node)
    rec["canonical"] = key
    if key not in CACHE:
        c_reg, l_reg = regress(node)
        CACHE[key] = {"node": node, "c_reg": c_reg, "reg_loss": l_reg, "screen": screen_loss(node, c_reg)}
    e = CACHE[key]
    rec.update(c_reg=e["c_reg"].tolist(), reg_loss=e["reg_loss"], screen=e["screen"])
    rec["equiv_answer"] = bool(G.n_coef(node) >= G.n_coef(ANS) and G.equivalent(node, ANS, ctx_tr[:1], tol=1e-5))
    return rec, key


def propose(method: str, seed: int, model) -> list[list[str]]:
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = a.budget
    if method == "D":
        return [EF.toks(EF.sample(NET, EF.random_tokens(rng), COND, gen)) for _ in range(n)]
    texts = LM.generate(TOK, model, PROMPT, n, seed=seed)
    drafts = [G.from_text(t) for t in texts]
    if method == "C":
        return drafts
    out = []
    for d in drafts:  # E: the edit model refines each LLM draft from the middle of the path
        x0 = [EF.ids([t])[0] for t in d if t in G.VOCAB]
        out.append(EF.toks(EF.sample(NET, x0, COND, gen, s0=0.5, steps=20)))
    return out


def second_ft(seed: int):
    """One LoRA update on candidates scored inside the training ICs (stable, short integral error small, simple),
    mixed with grammar examples; returns the updated model (the first-round adapter is restored for E_noft)."""
    set_lora(STAGE1)
    first = []
    for m in ("C", "E"):
        for k, tk in enumerate(propose(m, seed + 1000, MODEL)):
            rec, key = score(tk, f"{m}_round1", seed, k)
            cand_f.write(json.dumps(rec) + "\n")
            if key is not None and np.isfinite(CACHE[key]["screen"]):
                first.append((CACHE[key]["screen"], G.n_ops(CACHE[key]["node"]), key))
    first = sorted(set(first))[:4]
    log(f"seed {seed}: second fine-tune on {[(round(s, 5), CACHE[k]['node'] and G.to_text(CACHE[k]['node'])) for s, _, k in first]}")
    if not first:
        return None
    rng = np.random.default_rng(seed)
    ex = [(PROMPT, G.to_text(CACHE[k]["node"])) for _, _, k in first for _ in range(4)]
    ex += [(TK.prompt(p["unit"], p["summary"]), p["text"]) for p in
           [train_pool[int(i)] for i in rng.integers(0, len(train_pool), 32)]]
    # the LoRA weights are swapped in place (no second copy of the base model): STAGE1 = the first-round adapter
    from peft import get_peft_model_state_dict
    set_lora(STAGE1)
    LM.sft(TOK, MODEL, ex, epochs=1.0, lr=1e-4, batch=8, log=log, seed=seed, micro=a.micro)
    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(MODEL).items()}


def set_lora(sd):
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(MODEL, sd)
    MODEL.eval()


rows = []
met_f = open(os.path.join(a.out, "metrics.csv"), "a")
if os.path.getsize(os.path.join(a.out, "metrics.csv")) == 0:
    met_f.write("group,seed,date,lead_h,var,value\n")

# reference groups A (original core) and B (masked) on the test ICs
ref = {}
for g in ("A", "B"):
    r, _ = eval_split(g, None, idx["test"])
    ref[g] = r
    for h, v in r.items():
        for j, i in enumerate(idx["test"]):
            met_f.write(f"{g},-,{dates[i]},{h},T_int,{v['T'][j]}\n")
log("reference test T loss (A, B) by lead: " + json.dumps(
    {g: {h: (float(np.nanmean(v["T"])), sum(v["finite"])) for h, v in r.items()} for g, r in ref.items()}))
# B at 3 h against the original core (B is NaN within hours, design §06 needs a finite L_B)
with torch.no_grad():
    sA3 = run_mode("original", idx["test"], (3,))[0]
    sB3 = run_mode(None, idx["test"], (3,))[0]
    LB3 = (mse_w(sB3.temp, sA3.temp, sA3) / sig_T**2)

summary = {"task": a.task, "answer": ANSWER, "true_coef": TRUE_C, "seeds": {}}
for seed in a.seeds:
    model2 = second_ft(seed) if any(m in a.methods for m in ("C", "E")) else None
    summary["seeds"][seed] = {}
    for m in a.methods:
        t_m = time.time()
        set_lora(STAGE1 if (m == "E_noft" or model2 is None) else model2)
        props = propose("E" if m == "E_noft" else m, seed, MODEL)
        gen_s = time.time() - t_m
        recs, keys = [], []
        for k, tk in enumerate(props):
            rec, key = score(tk, m, seed, k)
            recs.append(rec)
            if key is not None:
                keys.append(key)
        valid = sorted({k for k in keys if np.isfinite(CACHE[k]["screen"])}, key=lambda k: CACHE[k]["screen"])
        top = valid[: a.top]
        sel = []
        for key in top:
            e = CACHE[key]
            if "c_int" not in e:
                e["c_int"], e["fit_loss"] = integral_fit(e["node"], e["c_reg"])
                r, _ = eval_split(e["node"], e["c_int"], idx["val"], hours=(24,))
                e["val"] = float(np.mean(r[24]["T"])) if all(r[24]["finite"]) else float("inf")
            sel.append(key)
        best = None
        if sel:
            vmin = min(CACHE[k]["val"] for k in sel)
            near = [k for k in sel if CACHE[k]["val"] <= vmin * 1.01 + 1e-12]
            best = min(near, key=lambda k: (G.n_ops(CACHE[k]["node"]), CACHE[k]["val"]))
        for rec in recs:
            key = rec.get("canonical")
            if key in CACHE and "c_int" in CACHE[key]:
                rec.update(c_int=CACHE[key]["c_int"].tolist(), fit_loss=CACHE[key]["fit_loss"], val=CACHE[key]["val"])
            rec["selected"] = key == best and best is not None
            cand_f.write(json.dumps(rec) + "\n")
        cand_f.flush()
        res = {"n_valid": len(valid), "n_unique_valid": len(set(valid)), "gen_seconds": gen_s,
               "rejections": {}, "answer_in_32": any(r.get("equiv_answer") for r in recs)}
        for r in recs:
            if "rejected" in r:
                why = r["rejected"].split(":")[0]
                res["rejections"][why] = res["rejections"].get(why, 0) + 1
        if best is None:
            res["failed"] = True
        else:
            e = CACHE[best]
            r, outs = eval_split(e["node"], e["c_int"], idx["test"])
            with torch.no_grad():
                sE3 = run_mode(cand_fn(e["node"], e["c_int"]), idx["test"], (3,))[0]
                LE3 = (mse_w(sE3.temp, sA3.temp, sA3) / sig_T**2) if a.task == "original" else None
            for h, v in r.items():
                for j, i in enumerate(idx["test"]):
                    met_f.write(f"{m},{seed},{dates[i]},{h},T_int,{v['T'][j]}\n")
            met_f.flush()
            LA = np.array(ref["A"][24]["T"])
            LE = np.array(r[24]["T"])
            res.update(selected=G.to_text(e["node"]), coef=e["c_int"].tolist(),
                       rank1_equiv=bool(G.equivalent(e["node"], ANS, ctx_tr[:1], tol=1e-5)),
                       kappa_eff=kappa_equiv(e["node"], e["c_int"]),
                       test_T24=float(LE.mean()), test_T72=float(np.mean(r[72]["T"])),
                       test_finite72=int(sum(r[72]["finite"])),
                       A_T24=float(LA.mean()))
            if a.task in ("original", "hidden_coef"):
                res["coef_rel_err_pct"] = 100 * abs(res["kappa_eff"] - TRUE_C[0]) / TRUE_C[0]
            if LE3 is not None:
                res["recovery_3h_pct"] = float(100 * (LB3 - LE3).mean() / LB3.mean())
            if a.task != "original":  # the original core A is itself the wrong model here: gain over A at 24 h
                res["gain_vs_A_24h_pct"] = float(100 * (LA.mean() - LE.mean()) / LA.mean())
            log(f"seed {seed} {m}: selected {res['selected']} coef {np.round(res['coef'], 5).tolist()} "
                f"T24 test {res['test_T24']:.3e} (A {res['A_T24']:.3e}) rank1≡answer {res['rank1_equiv']}")
        res["core_calls"] = None
        summary["seeds"][seed][m] = res
        log(f"seed {seed} {m}: {json.dumps({k: v for k, v in res.items() if k not in ('coef',)})}")
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)

# pilot pass criterion (design §07) per method
for m in a.methods:
    ok = [s for s in a.seeds if summary["seeds"][s][m].get("rank1_equiv")
          and summary["seeds"][s][m].get("coef_rel_err_pct", 0) <= 5]
    summary.setdefault("pass", {})[m] = {"seeds_rank1_and_coef5": len(ok)}
best_lines = []
for m in a.methods:
    for s in a.seeds:
        r = summary["seeds"][s][m]
        if "selected" in r:
            best_lines.append(f"{m} seed {s}: dT/dt += {r['selected']}  c = {r['coef']}  (K/s on A cells, temperature "
                              f"equation, every IMEX stage; valid for the c3 dual core at 1.5 h sub-steps)")
open(os.path.join(a.out, "selected_eq.txt"), "w").write("\n".join(best_lines) + "\n")
summary["seconds"] = time.time() - T_START
json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
log(f"done in {summary['seconds']:.0f} s")
