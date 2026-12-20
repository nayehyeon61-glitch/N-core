"""Experiment II, T equation: write the integral PINN's state-dependent temperature forcing (Π_T law part) as a formula.

One loop, after LLM-PDESR (arXiv 2607.10546) and EqGPT (Nat. Commun. 2025): the LLM proposes skeletons, every
skeleton gets its coefficients by weighted least squares on 2016 states (exact when linear in them), it is scored on
2017 states (explained fraction of Π_T, area × layer-mass weighted), and the Pareto front (explained vs. tokens) is fed
back into the next prompt. RANDOM = type-directed random skeletons with the same budget (the no-knowledge control);
LIBRARY = least squares on a fixed 10-term library (what local terms can explain at all).

    python -I scripts/discovery/exp2.py --data-file runs/discovery/pi_data.pt --out runs/discovery/exp2_T
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ncore.discovery import grammar as G
from ncore.discovery import piprompt as PP
from ncore.discovery.noise_score import neutral_part

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", default="runs/discovery/pi_data.pt")
ap.add_argument("--out", default="runs/discovery/exp2_T")
ap.add_argument("--llm", default="/home/user/hf/Qwen3-0.6B")
ap.add_argument("--lora", default="runs/discovery/stage1/lora.pt")
ap.add_argument("--pool-max", type=int, default=60, help="most terms kept in the pool (memory)")
ap.add_argument("--residual-prompt", action="store_true",
                help="each round, tell the LLM how the residual LEFT by the current best pool correlates with x and Dl(x)")
ap.add_argument("--base", nargs="*", default=[], help="terms already in the model (e.g. a larger LLM's library pick); "
                "the search only adds terms on top of them")
ap.add_argument("--target", default="y_law", choices=["y_law", "y_all", "y_res", "y_res_pi"],
                help="y_res: the core's own one-day temperature residual (the equation-first order of design.md §62); "
                     "y_res_pi: what the core with its integral PINN still leaves; y_law / y_all: the trained "
                     "integral PINN's forcing (the 12-19 order)")
ap.add_argument("--neutral-score", action="store_true",
                help="score a candidate (val) by what it explains WITHOUT its part proportional to the anomaly Ta, per "
                     "sample and layer (design.md §62.19): a term that only rescales the anomalies scores zero; the "
                     "raw score is kept as val_raw")
ap.add_argument("--budget-file", default=None,
                help="term_budget.py's JSON (its feedback text) or a text file: the variance budget of the terms tried "
                     "so far, added to the LLM's prompt")
ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 37])
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--per-round", type=int, default=32)
ap.add_argument("--nmax", type=int, default=0, help="score in the band n ≤ nmax only (0 = all scales)")
ap.add_argument("--library", default="local", choices=["local", "ext", "rot"])
ap.add_argument("--methods", nargs="+", default=["LLM", "RANDOM"],
                help="LLM, RANDOM, and with --editflow: EF (the edit model from random tokens) and LLM+EF (the LLM's "
                     "proposals of the round and each one passed through the edit model: draft → edit, §63)")
ap.add_argument("--editflow", default=None, help="the edit model of stage1_pi.py --ef-steps (editflow.pt)")
ap.add_argument("--ef-s0", type=float, default=0.5, help="generation time an LLM draft enters the edit chain at")
ap.add_argument("--rl-steps", type=int, default=10, help="methods EF-RL / LLM+EF-RL: updates of the edit model per round")
ap.add_argument("--rl-lr", type=float, default=1e-4)
ap.add_argument("--rl-top", type=float, default=0.1, help="share of a round's candidates that is reinforced")
ap.add_argument("--rl-queue", type=int, default=32, help="best distinct candidates kept for the updates")
ap.add_argument("--rl-anchor", type=float, default=1.0, help="weight of the distance from the supervised edit model")
ap.add_argument("--core-reward", type=int, default=0, metavar="K",
                help="the K best candidates of a round (by the offline reward) also run inside the core (core_reward.py)")
ap.add_argument("--core-dates", type=int, default=4)
ap.add_argument("--core-days", type=int, default=1)
ap.add_argument("--core-weight", type=float, default=1.0, help="reward = offline + this × core reward")
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"), help="for --core-reward")
ap.add_argument("--env", default="ncore", choices=("ncore", "dinosaur", "both", "ngcm", "ncore+ngcm"),
                help="where a term is tried for --core-reward: N-core, the bare Dinosaur core, both (the mean), or a "
                     "trained NeuralGCM as the host (ngcm; needs --ngcm-checkpoint), alone or with N-core")
ap.add_argument("--ngcm-checkpoint", default=os.environ.get("NGCM_CHECKPOINT"), help="a released NeuralGCM .pkl")
ap.add_argument("--ngcm-mode", default="replace", choices=("replace", "add"),
                help="replace: the term takes the place of the learned temperature tendency's share along it")
ap.add_argument("--env-grid", default="T21", help="Dinosaur's grid (T21, TL63, T85, TL127 …)")
ap.add_argument("--dist-days", type=int, default=0, metavar="D",
                help="with a Dinosaur environment and D > 0: the round's best K written terms run D days as ONE "
                     "ensemble, a member per term from a perturbed start, and each term's reward is its part of that "
                     "ensemble's score (CRPS, what the set loses without it, the growth rate it keeps; §63.10)")
ap.add_argument("--long-days", type=int, default=0, metavar="N",
                help="with a Dinosaur environment and N > 0: the best --long-top terms also run N days; −1 for a "
                     "blow-up, else the drift of the mean state against the run without the term")
ap.add_argument("--long-top", type=int, default=2)
ap.add_argument("--gates", action="store_true", help="tell the LLM about the regimes' gates Gl, Gt (the data file "
                                                     "must carry them)")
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
lap = G.LapOp(D["lap"], D.get("dlam"))
VARS = G.STATE + tuple(g for g in G.GATES if g in D["train"][0])  # the regimes' gates when the file has them
if a.gates and len(VARS) == len(G.STATE):
    raise SystemExit(f"--gates: {a.data_file} has no gate fields {G.GATES} (make it again with pi_data.py)")


LOWPASS = None
if a.nmax:  # the subdomain-weighted residual of LLM-PDESR, on the sphere: compare in the band n ≤ nmax
    sel = D["deg"] <= a.nmax
    LOWPASS = D["fwd"][:, sel] @ D["inv"][sel]  # [V, V], x @ LOWPASS = band-limited x


def band(x):
    return x if LOWPASS is None else x @ LOWPASS


def split(name):
    ctx = [{**{k: b[k] for k in VARS}, "core": lap} for b in D[name]]
    # weights: the layer mass only once band-limited (the area weight is inside the harmonic projection)
    return ctx, [band(b[a.target]) for b in D[name]], [b["w"] for b in D[name]]


CTX, Y, W = split("train")
CTXV, YV, WV = split("val")
L = CTX[0]["T"].shape[-2]


def explained(node, coef, ctx, y, w, neutral=False):
    """Explained share of the target; ``neutral``: by the term without its part proportional to the anomaly Ta."""
    with torch.no_grad():
        sse = 0.0
        for x, t, wi in zip(ctx, y, w):
            g = G.evaluate(node, x, coef) * torch.ones_like(t)
            if neutral:
                g = neutral_part(g, x["Ta"], wi)
            sse += float((wi * (band(g) - t) ** 2).sum())
    ss = sum(float((wi * t**2).sum()) for t, wi in zip(y, w))
    return 1 - sse / ss


# ---------------------------------------------------------------- target summary for the prompt (train only)
summ = PP.correlations(Y, CTX)
rms_lev = torch.stack([t.pow(2).mean((0, 2)) for t in Y]).mean(0).sqrt()
log(f"target {a.target}: {json.dumps({k: float(f'{v:.4g}') for k, v in summ.items()})}, rms by layer "
    f"{[f'{v:.1e}' for v in rms_lev.tolist()]}")


BUDGET = None
if a.budget_file:  # the variance budget of the terms tried so far (term_budget.py), as feedback for the LLM
    BUDGET = open(a.budget_file).read()
    try:
        BUDGET = json.loads(BUDGET)["feedback"]
    except ValueError:
        pass


def prompt(elites):
    return PP.prompt(summ, resid=RESID if a.residual_prompt else None, base=a.base, base_val=BASE[1],
                     elites=elites, budget=BUDGET, gates=a.gates)


def pareto(cands):
    """Non-dominated (higher explained, fewer tokens)."""
    front = []
    for c in sorted(cands, key=lambda c: (c["size"], -c["val"])):
        if not front or c["val"] > front[-1]["val"] + 1e-6:
            front.append(c)
    return front


def elites_of(front):
    if not front:
        return []
    best = max(front, key=lambda c: c["val"])
    simple = min(front, key=lambda c: c["size"])
    mid = max(front, key=lambda c: c["val"] - 0.01 * c["size"])
    out = []
    for e in (best, simple, mid):
        if e not in out:
            out.append(e)
    return out


def select(front):
    """LLM-PDESR's parsimony rule, in explained fraction: the smallest term within 90 % of the best."""
    if not front:
        return None
    vmax = max(c["val"] for c in front)
    return min((c for c in front if c["val"] >= 0.9 * vmax), key=lambda c: c["size"])


# ---------------------------------------------------------------- term pool + sparse selection (LLM4PD / LLM-SINDy)
def split_terms(node):
    """Top-level additive terms of an expression, each without its leading free coefficient (Sub/Neg signs dropped:
    every pool term gets its own per-layer coefficient). Terms with a coefficient inside are skipped."""
    if node.tok in ("Add", "Sub"):
        return split_terms(node.kids[0]) + split_terms(node.kids[1])
    if node.tok == "Neg":
        return split_terms(node.kids[0])
    if node.tok == "Mul" and node.kids[0].tok in G.FREE:
        node = node.kids[1]
    elif node.tok == "Mul" and node.kids[1].tok in G.FREE:
        node = node.kids[0]
    toks = G.tokens_of(node)
    return [] if any(t in G.FREE for t in toks) or all(t in G.CONST for t in toks) else [G.to_text(node)]


TERMS = {}  # text → (train basis list, val basis list), each [B, L, V] (band-limited like the target)


def add_terms(node):
    """Adds each proposed term and its zonal rotation Dl(term) to the pool: the Π law is built on SO(2)-rotation
    regressors (∂λ of the anomalies), so every local term the LLM writes also enters in its rotated form."""
    terms = split_terms(node)
    terms += [f"Dl({t})" for t in terms if not t.startswith("Dl(")]
    add_texts(terms)


def add_texts(terms):
    for t in terms:
        if t in TERMS:
            continue
        n = G.parse(G.from_text(t))
        if G.zero_operator(n):
            continue
        with torch.no_grad():
            tr = [band(G.evaluate(n, x, torch.zeros(0, dtype=torch.float64))) for x in CTX]
            va = [band(G.evaluate(n, x, torch.zeros(0, dtype=torch.float64))) for x in CTXV]
        if all(torch.isfinite(b).all() for b in tr + va) and float(sum(b.abs().sum() for b in tr)) > 0:
            TERMS[t] = (tr, va)
            # each term holds its bases on every train and val state; an uncapped pool reached 14 GB (OOM): evict the oldest
            # terms that are neither in the base nor in the current best pool
            while len(TERMS) > a.pool_max:
                old = next((k for k in TERMS if k not in a.base and k not in KEEP), None)
                if old is None:
                    break
                del TERMS[old]


KEEP = set()  # terms of the current best pool (never evicted)


def layer_fit(names, which=0):
    """Per-layer weighted LS of the target on the pool terms ``names``; returns explained (train, val) and coef."""
    k = len(names)
    Xs = [torch.stack([TERMS[n][0][i] for n in names], -1) for i in range(len(Y))]  # [B, L, V, k]
    A = sum(torch.einsum("blvi,blvj,blv->lij", X, X, w) for X, w in zip(Xs, W))
    b = sum(torch.einsum("blvi,blv->li", X, y * w) for X, y, w in zip(Xs, Y, W))
    sc = A.diagonal(dim1=-2, dim2=-1).clamp_min(1e-300)
    c = torch.linalg.solve(A / torch.sqrt(sc[:, :, None] * sc[:, None, :]) + 1e-9 * torch.eye(k, dtype=A.dtype),
                           (b / sc.sqrt())[..., None])[..., 0] / sc.sqrt()  # [L, k]

    def expl(split, yy, ww):
        sse = ss = 0.0
        for i, (y, w) in enumerate(zip(yy, ww)):
            pred = (torch.stack([TERMS[n][split][i] for n in names], -1) * c[None, :, None, :]).sum(-1)
            sse += float((w * (pred - y) ** 2).sum())
            ss += float((w * y**2).sum())
        return 1 - sse / ss
    return expl(0, Y, W), expl(1, YV, WV), c


RESID = {}


def residual_summary(names):
    """Correlations of the train residual left by the per-layer fit on ``names`` (with the variables and their Dl)."""
    _, _, c = layer_fit(names)
    rr = [y - (torch.stack([TERMS[n][0][i] for n in names], -1) * c[None, :, None, :]).sum(-1) for i, y in enumerate(Y)]
    return {k: v for k, v in PP.correlations(rr, CTX).items() if k != "rms"}


def pool_select(kmax=4):
    """Forward stepwise selection on the pool by TRAIN explained; the validation number is only reported."""
    chosen = [t for t in a.base if t in TERMS]
    best = layer_fit(chosen) if chosen else None
    for _ in range(min(kmax, len(TERMS) - len(chosen))):
        trial = []
        for t in TERMS:
            if t not in chosen:
                try:
                    trial.append((layer_fit(chosen + [t])[0], t))
                except Exception:  # noqa: BLE001
                    pass
        if not trial:
            break
        gain, t = max(trial)
        if best is not None and gain - best[0] < 0.005:  # stop when a term adds < 0.5 % explained
            break
        chosen.append(t)
        best = layer_fit(chosen)
    if len(chosen) == len([t for t in a.base if t in TERMS]):
        return None
    expr = "Mul(cz, " + chosen[-1] + ")"
    for t in reversed(chosen[:-1]):
        expr = f"Add(Mul(cz, {t}), {expr})"
    return {"expr": expr, "terms": chosen, "train": best[0], "val": best[1], "size": len(G.from_text(expr)),
            "n_coef": L * len(chosen)}


CACHE = {}
cand_f = open(os.path.join(a.out, "candidates.jsonl"), "a")


def score(tokens, method, seed, rnd, k):
    rec = {"method": method, "seed": seed, "round": rnd, "k": k, "raw": " ".join(tokens)}
    node, why = G.check(tokens, CTX[:1])
    if why:
        rec["rejected"] = why
        cand_f.write(json.dumps(rec) + "\n")
        return None
    key = G.to_text(node)
    if method.startswith("LLM") and key == PP.EXAMPLE:  # §62.16: a small model copies the prompt's format example
        rec["rejected"] = "copy of the prompt's format example"
        cand_f.write(json.dumps(rec) + "\n")
        return None
    try:
        key = G.canonical(node)
    except Exception:  # noqa: BLE001
        pass
    if key not in CACHE:
        c, loss = G.fit_coefficients(node, CTX, Y, W, post=band)
        v = explained(node, c, CTXV, YV, WV) if np.isfinite(loss) else -np.inf
        CACHE[key] = {"expr": G.to_text(node), "coef": c.tolist(), "train": 1 - loss, "val": float(v),
                      "size": len(tokens), "n_coef": G.n_coef(node, L)}
        if a.neutral_score and np.isfinite(v):  # §62.19: what the term explains besides rescaling the anomalies
            CACHE[key].update(val_raw=float(v), val=float(explained(node, c, CTXV, YV, WV, neutral=True)))
    e = CACHE[key]
    rec.update(e, canonical=key)
    cand_f.write(json.dumps(rec) + "\n")
    return e if np.isfinite(e["val"]) else None


TOK = MODEL = None
EFNET = EFGEN = None
if any("EF" in m for m in a.methods):
    from ncore.discovery import editflow as EF

    if not a.editflow:
        raise SystemExit("the methods EF and LLM+EF need --editflow")
    EFNET, _ = EF.load(a.editflow, "cuda" if torch.cuda.is_available() else "cpu")
    EFGEN = torch.Generator()
    EF_STATE0 = {k: v.clone() for k, v in EFNET.state_dict().items()}  # every method and seed starts from it


def edit_cond():
    return PP.feature_vector({**RESID["corr"], "rms": summ["rms"]} if RESID.get("corr") else summ)


CORE = None


def reward_of(e):
    """The offline reward of a scored candidate: what it explains on the FIT days (the selection days stay out of the
    reinforcement), without its anomaly-proportional part when the search scores that way (§62.19)."""
    if "reward" not in e:
        r = e["train"]
        if a.neutral_score:
            node = G.parse(G.from_text(e["expr"]))
            r = float(explained(node, torch.tensor(e["coef"], dtype=torch.float64), CTX, Y, W, neutral=True))
        e["reward"] = float(r)
    return e["reward"]


DINO = None


def dino():
    global DINO
    if DINO is None:
        if "ngcm" in a.env:  # the same interface, a trained NeuralGCM as the host (design.md §63.12)
            from ncore.discovery.ngcm_reward import NgcmReward

            if not a.ngcm_checkpoint:
                raise SystemExit("--env ngcm needs --ngcm-checkpoint (or NGCM_CHECKPOINT)")
            DINO = NgcmReward(a.ngcm_checkpoint, a.data, n_dates=a.core_dates, days=a.core_days, mode=a.ngcm_mode,
                              cache=os.path.join(a.out, "ngcm_cache"), log=log)
        else:
            from ncore.discovery.dino_reward import DinoReward

            DINO = DinoReward(a.data, n_dates=a.core_dates, days=a.core_days, grid=a.env_grid, log=log)
    return DINO


def core_reward_of(e):
    """What the candidate does inside the core (None: not a single term; −1: the integration blew up)."""
    global CORE
    if "core_n" not in e and a.env in ("ncore", "both", "ncore+ngcm"):
        if CORE is None:
            from ncore.discovery.core_reward import CoreReward

            CORE = CoreReward(a.data, n_dates=a.core_dates, days=a.core_days, log=log)
        e["core_n"] = CORE(e["expr"], e["coef"])
        log(f"core reward {e['expr']}: {e['core_n']}")
    if "core_d" not in e and a.env in ("dinosaur", "both", "ngcm", "ncore+ngcm") and not a.dist_days:
        e["core_d"] = dino()(e["expr"], e["coef"])
        log(f"dinosaur reward {e['expr']}: {e['core_d']}")
    env_mean(e)
    return e["core"]


def env_mean(e):
    r = [e[k] for k in ("core_n", "core_d") if e.get(k) is not None]
    e["core"] = float(np.mean(r)) + (e.get("long") or 0.0) if r else None


def distribution_reward(es):
    """The round's best terms as ONE ensemble in the Dinosaur core (the edit model's distribution, sampled): each
    term's reward is its part of the set's score. A set under three single terms falls back to one run each."""
    single = [e for e in es if dino().term(e["expr"], e["coef"]) is not None]
    if len(single) < 3:
        for e in single:
            e["core_d"] = dino()(e["expr"], e["coef"])
            env_mean(e)
        return
    out = dino().ensemble([(e["expr"], e["coef"]) for e in single], days=a.dist_days)
    log(f"equation ensemble of {len(single)}: CRPS gain {out['shared']}, spread/error {out['spread_error']} "
        f"(no terms {out['spread_error0']:.3f}), growth without terms {out['growth0']:.3f}/d")
    for e, mres in zip(single, out["members"]):
        e["core_d"], e["ens"] = mres["reward"], {k: mres[k] for k in ("det", "loo", "guard", "growth", "failed")}
        env_mean(e)
        log(f"  member {e['expr']}: {json.dumps(e['ens'])} → {e['core_d']}")


def long_reward(es):
    for e in sorted([e for e in es if e.get("core") is not None], key=lambda e: -e["core"])[: a.long_top]:
        if "long" not in e:
            st = dino().stability(e["expr"], e["coef"], days=a.long_days)
            e["long"], e["long_run"] = (st or {}).get("reward"), st
            log(f"long run {e['expr']}: {json.dumps(st)}")
            env_mean(e)


def edit(drafts, rng):
    """Every draft through the edit chain, conditioned on what is still unexplained (the residual's correlations
    once there are terms, the target's before): the feedback reaches the edit model as it reaches the prompt. A
    draft with a word outside the edit model's vocabulary, or no draft, starts from random tokens at time 0."""
    cond = edit_cond()
    out = []
    for d in drafts:
        ok = d is not None and 0 < len(d) <= EFNET.max_len and all(t in EFNET.vocab for t in d)
        x0 = EF.ids(d, EFNET.vocab) if ok else EF.random_tokens(rng, EFNET.nv)
        x = EF.sample(EFNET, x0, cond, EFGEN, s0=a.ef_s0 if ok else 0.0, max_len=EFNET.max_len)
        out.append(EF.toks(x, EFNET.vocab))
    return out


if any(m.startswith("LLM") for m in a.methods):
    from ncore.discovery import llm as LM

    TOK, MODEL = LM.load(a.llm, lora=a.lora if a.lora and os.path.exists(a.lora) else None)
    MODEL.eval()

summary = {"target": a.target, "rms": summ["rms"], "seeds": {}}
# LIBRARY reference (per-layer coefficients on 10 local terms)
lib = ["Ta", "Lap(Ta)", "Lap(Lap(Ta))", "Mul(T, omega_p)", "Mul(Ta, omega_p)", "omega_p", "D", "Mul(T, D)", "q", "Lap(q)"]
ext = ["Tm", "Z", "Pa", "Mul(Tz, omega_p)", "Lap(Tm)", "Lap(Pa)"]
lib_rot = "Add(Mul(cz, Dl(Ta)), Add(Mul(cz, Dl(Tm)), Add(Mul(cz, Dl(Lap(Ta))), Add(Mul(cz, Dl(Pa)), Add(Mul(cz, Ta), " \
          "Add(Mul(cz, Tm), Add(Mul(cz, Pa), Add(Mul(cz, Z), Mul(cz, Mul(Tz, omega_p))))))))))"
lib_expr = lib_rot if a.library == "rot" else "Add(Mul(cz, Tm), Add(Mul(cz, Z), Add(Mul(cz, Pa), Add(Mul(cz, Mul(Tz, omega_p)), Add(Mul(cz, Lap(Tm)), " \
           "Add(Mul(cz, Lap(Pa)), Mul(cz, Ta)))))))" if a.library == "ext" else "Add(Mul(cz, Ta), Add(Mul(cz, Lap(Ta)), Add(Mul(cz, Lap(Lap(Ta))), Add(Mul(cz, Mul(T, omega_p)), Add(Mul(cz, " \
           "Mul(Ta, omega_p)), Add(Mul(cz, omega_p), Add(Mul(cz, D), Add(Mul(cz, Mul(T, D)), Add(Mul(cz, q), " \
           "Mul(cz, Lap(q)))))))))))"
nl = G.parse(G.from_text(lib_expr))
cl, ll = G.fit_coefficients(nl, CTX, Y, W, post=band)
summary["library"] = {"terms": lib, "train": 1 - ll, "val": explained(nl, cl, CTXV, YV, WV)}
TERMS.clear()
add_texts(a.base)
BASE = layer_fit(a.base)[:2] if a.base else (0.0, 0.0)
summary["base"] = {"terms": a.base, "train": BASE[0], "val": BASE[1]}
if a.base:
    log(f"BASE {a.base}: explained train {BASE[0]:.3f}, val {BASE[1]:.3f}")
log(f"LIBRARY (10 terms × per-layer): explained train {summary['library']['train']:.3f}, val {summary['library']['val']:.3f}")

for seed in a.seeds:
    summary["seeds"][seed] = {}
    for m in a.methods:
        t_m = time.time()
        rng = np.random.default_rng(seed)
        # "-RL": the same proposer, and between the rounds the edit model is reinforced with the rewards of what
        # was written (editflow.RewardTuner): the search's own results teach the generator (§63.8)
        rl, base_m = m.endswith("-RL"), m[:-3] if m.endswith("-RL") else m
        tuner = None
        if EFNET is not None and "EF" in m:
            EFNET.load_state_dict(EF_STATE0)
            EFNET.eval()
            if rl:
                tuner = EF.RewardTuner(EFNET, lr=a.rl_lr, queue=a.rl_queue, top=a.rl_top, anchor=a.rl_anchor, seed=seed)
        seen, front, n_valid = [], [], 0
        TERMS.clear()
        RESID.clear()
        add_texts(a.base)
        if a.residual_prompt and a.base:
            RESID.update(terms=a.base, train=BASE[0], corr=residual_summary(a.base))
        for rnd in range(a.rounds):
            drafts = {}  # proposal index → the LLM draft it was edited from
            if base_m in ("LLM", "LLM+EF"):
                texts = LM.generate(TOK, MODEL, prompt(elites_of(front)), a.per_round, seed=seed * 100 + rnd)
                props = [G.from_text(t) for t in texts]
                if base_m == "LLM+EF":  # half the budget the LLM's own, half its drafts after the edit chain
                    EFGEN.manual_seed(seed * 100 + rnd)
                    half = a.per_round // 2
                    drafts = {half + i: d for i, d in enumerate(props[half:])}
                    props = props[:half] + edit(props[half:], rng)
            elif base_m == "EF":
                EFGEN.manual_seed(seed * 100 + rnd)
                props = edit([None] * a.per_round, rng)
            else:
                props = [G.typed_expr(rng, G.TARGET_UNIT, max_depth=int(rng.integers(2, 5))) for _ in range(a.per_round)]
                props = [["Mul", "cz"] + p if rng.random() < 0.5 else ["Mul", "c"] + p for p in props]
            cond_now = edit_cond() if tuner is not None else None
            scored = []
            for k, tk in enumerate(props):
                e = score(tk, m, seed, rnd, k)
                if e is not None:
                    add_terms(G.parse(G.from_text(e["expr"])))
                    n_valid += 1
                    if e not in seen:
                        seen.append(e)
                    scored.append((k, tk, e))
            if tuner is not None:
                ok = [(k, tk, e) for k, tk, e in scored if all(t in EFNET.vocab for t in tk)]
                if a.core_reward:  # the best few by the offline reward meet the core
                    top = [e for _, _, e in sorted(ok, key=lambda x: -reward_of(x[2]))[: a.core_reward]]
                    for e in top:
                        core_reward_of(e)
                    if a.dist_days and a.env != "ncore":
                        distribution_reward(top)
                    if a.long_days and a.env != "ncore":
                        long_reward(top)
                items = []
                for k, tk, e in ok:
                    r = reward_of(e) + (a.core_weight * e["core"] if e.get("core") is not None else 0.0)
                    d = drafts.get(k)
                    d = EF.ids(d, EFNET.vocab) if d and all(t in EFNET.vocab for t in d) and len(d) <= EFNET.max_len else None
                    items.append((r, EF.ids(tk, EFNET.vocab), d, cond_now))
                    if e.get("core") is not None:  # the environments' verdict, kept beside the candidates
                        cand_f.write(json.dumps({"seed": seed, "method": m, "round": rnd, "expr": e["expr"], "reward": r, **{
                            k2: e[k2] for k2 in ("core", "core_n", "core_d", "ens", "long") if e.get(k2) is not None}}) + "\n")
                n_in = tuner.add(items)
                fm = tuner.step(a.rl_steps)
                log(f"seed {seed} {m} round {rnd}: reinforced with {n_in} of {len(items)} (threshold {tuner.threshold:.4f}, "
                    f"queue {len(tuner.queue)}, best {tuner.queue[0][0] if tuner.queue else float('nan'):.4f}), loss {fm:.3f}, "
                    f"distance from the supervised model {float(tuner.distance()):.2e}")
            front = pareto(seen)
            pool = pool_select()
            KEEP.clear()
            KEEP.update(pool["terms"] if pool else [])
            if pool is not None:
                pe = {**pool, "pool": True}
                if all(f["expr"] != pe["expr"] for f in seen):
                    seen.append(pe)
                front = pareto(seen)
            if (a.residual_prompt or EFNET is not None) and pool is not None:  # the edit model always reads it
                RESID.clear()
                RESID.update(terms=pool["terms"], train=pool["train"], corr=residual_summary(pool["terms"]))
                log(f"seed {seed} {m} round {rnd}: residual corr " + json.dumps({k: round(v, 3) for k, v in RESID["corr"].items()}))
            log(f"seed {seed} {m} round {rnd}: pool {len(TERMS)} terms → {pool and (pool['terms'], round(pool['val'], 3))}")
            log(f"seed {seed} {m} round {rnd}: valid so far {n_valid}, unique {len(seen)}, front "
                f"{[(f['expr'], round(f['val'], 3), f['size']) for f in front][:5]}")
        if tuner is not None:
            EF.save(EFNET, os.path.join(a.out, f"editflow_rl_{base_m.replace('+', '_')}_s{seed}.pt"), queue=[
                {"reward": q[0], "tokens": EF.toks(list(q[1]), EFNET.vocab)} for q in tuner.queue])
        sel = select(front)
        summary["seeds"][seed][m] = {"valid": n_valid, "unique": len(seen), "budget": a.rounds * a.per_round,
                                     "front": front, "selected": sel, "seconds": time.time() - t_m,
                                     "pool": list(TERMS)}  # every term proposed and kept: the in-core screening's input
        cand_f.flush()
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        log(f"seed {seed} {m}: selected {sel and (sel['expr'], round(sel['val'], 3))} ({time.time() - t_m:.0f} s)")
log("done")
