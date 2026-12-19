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

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", default="runs/discovery/pi_data.pt")
ap.add_argument("--out", default="runs/discovery/exp2_T")
ap.add_argument("--llm", default="/home/user/hf/Qwen3-0.6B")
ap.add_argument("--lora", default="runs/discovery/stage1/lora.pt")
ap.add_argument("--residual-prompt", action="store_true",
                help="each round, tell the LLM how the residual LEFT by the current best pool correlates with x and Dl(x)")
ap.add_argument("--base", nargs="*", default=[], help="terms already in the model (e.g. a larger LLM's library pick); "
                "the search only adds terms on top of them")
ap.add_argument("--target", default="y_law", choices=["y_law", "y_all"])
ap.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 37])
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--per-round", type=int, default=32)
ap.add_argument("--nmax", type=int, default=0, help="score in the band n ≤ nmax only (0 = all scales)")
ap.add_argument("--library", default="local", choices=["local", "ext", "rot"])
ap.add_argument("--methods", nargs="+", default=["LLM", "RANDOM"])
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
VARS = G.STATE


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


def explained(node, coef, ctx, y, w):
    with torch.no_grad():
        sse = sum(float((wi * (band(G.evaluate(node, x, coef)) - t) ** 2).sum()) for x, t, wi in zip(ctx, y, w))
    ss = sum(float((wi * t**2).sum()) for t, wi in zip(y, w))
    return 1 - sse / ss


# ---------------------------------------------------------------- residual summary for the prompt (train only)
yy = torch.cat([t.flatten() for t in Y])
summ = {"rms": float(yy.pow(2).mean().sqrt())}
for k in VARS:
    v = torch.cat([c[k].expand_as(t).flatten() for c, t in zip(CTX, Y)])
    summ[f"corr_{k}"] = float(torch.corrcoef(torch.stack([yy, v]))[0, 1])
# the same correlations after the zonal rotation: a term the target needs only as Dl(x) is invisible above
# (Dl(Pa), the single best library term, has corr(Pa) −0.08)
for k in ("T", "Ta", "Tm", "Pa", "Z", "D", "Tz"):
    v = torch.cat([c["core"].dlam(c[k].expand_as(t)).flatten() for c, t in zip(CTX, Y)])
    summ[f"corr_Dl_{k}"] = float(torch.corrcoef(torch.stack([yy, v]))[0, 1])
rms_lev = torch.stack([t.pow(2).mean((0, 2)) for t in Y]).mean(0).sqrt()
log(f"target {a.target}: {json.dumps({k: float(f'{v:.4g}') for k, v in summ.items()})}, rms by layer "
    f"{[f'{v:.1e}' for v in rms_lev.tolist()]}")


def prompt(elites):
    lines = [
        "Task: propose the missing term of an atmospheric primitive-equation model.",
        "Target: temperature tendency dT/dt, units K/s, a correction the dynamical core lacks (it already has "
        "advection and adiabatic heating). The term lives on the A-cell scalars of the mesh.",
        "Variables: T (K), Ta = T minus its seasonal mean (K), q (kg/kg), omega_p = omega/p (1/s), D = horizontal "
        "divergence (1/s), Z = relative vorticity (1/s), Tz = dT/dln p (K, static stability), Tm = column mean of Ta "
        "(K), Pa = surface-pressure anomaly ln ps minus its seasonal mean, p (Pa), T0 = 273.15 K, p0 = 1e5 Pa, one = 1, c = free coefficient (any units), cz = free "
        "coefficient per model layer (a vertical profile).",
        "Operators: Add Sub Mul Div Neg Exp Log Tanh Sqrt Sq Lap (Laplacian on cells), Dl (d/dlongitude).",
        f"Residual the term must explain: rms {summ['rms']:.3g}; corr with T {summ['corr_T']:+.2f}, "
        f"Ta {summ['corr_Ta']:+.2f}, q {summ['corr_q']:+.2f}, omega_p {summ['corr_omega_p']:+.2f}, "
        f"D {summ['corr_D']:+.2f}, Z {summ['corr_Z']:+.2f}, Tz {summ['corr_Tz']:+.2f}, Tm {summ['corr_Tm']:+.2f}, "
        f"Pa {summ['corr_Pa']:+.2f}, p {summ['corr_p']:+.2f}; corr with Dl(x): "
        + ", ".join(f"Dl({k}) {summ[f'corr_Dl_{k}']:+.2f}" for k in ("T", "Ta", "Tm", "Pa", "Z", "D", "Tz")) + ".",
    ]
    if a.residual_prompt and RESID:
        lines.append(f"What the best terms so far ({', '.join(RESID['terms'])}) leave unexplained "
                     f"({100 * (1 - RESID['train']):.1f}% of the target) correlates with: "
                     + ", ".join(f"{k} {v:+.2f}" for k, v in RESID["corr"].items()) + ".")
    if a.base:
        lines.append("Already in the model (do not repeat): " + ", ".join(a.base) + f" (together {100 * BASE[1]:.1f}% "
                     "explained). Propose an ADDITIONAL term for what they leave unexplained.")
    if elites:
        lines.append("Best so far (explained fraction on held-out days, size): " + "; ".join(
            f"{e['expr']} ({100 * e['val']:.1f}%, {e['size']})" for e in elites) + ". Propose a better or simpler term.")
    lines.append("Answer with the expression in nested call form only, e.g. Mul(cz, Ta).\nAnswer: ")
    return "\n".join(lines)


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
CORR_KEYS = [("T", False), ("Ta", False), ("Tm", False), ("Pa", False), ("Z", False), ("D", False), ("Tz", False),
             ("omega_p", False), ("q", False), ("Ta", True), ("Tm", True), ("Pa", True), ("Z", True), ("T", True)]


def residual_summary(names):
    """Correlations of the train residual left by the per-layer fit on ``names`` with the variables and their Dl."""
    _, _, c = layer_fit(names)
    rr = []
    for i, y in enumerate(Y):
        pred = (torch.stack([TERMS[n][0][i] for n in names], -1) * c[None, :, None, :]).sum(-1)
        rr.append((y - pred).flatten())
    rr = torch.cat(rr)
    corr = {}
    for k, rot in CORR_KEYS:
        v = torch.cat([(c_["core"].dlam(c_[k].expand_as(t)) if rot else c_[k].expand_as(t)).flatten()
                       for c_, t in zip(CTX, Y)])
        corr[f"Dl({k})" if rot else k] = float(torch.corrcoef(torch.stack([rr, v]))[0, 1])
    return corr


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
    try:
        key = G.canonical(node)
    except Exception:  # noqa: BLE001
        pass
    if key not in CACHE:
        c, loss = G.fit_coefficients(node, CTX, Y, W, post=band)
        v = explained(node, c, CTXV, YV, WV) if np.isfinite(loss) else -np.inf
        CACHE[key] = {"expr": G.to_text(node), "coef": c.tolist(), "train": 1 - loss, "val": float(v),
                      "size": len(tokens), "n_coef": G.n_coef(node, L)}
    e = CACHE[key]
    rec.update(e, canonical=key)
    cand_f.write(json.dumps(rec) + "\n")
    return e if np.isfinite(e["val"]) else None


TOK = MODEL = None
if "LLM" in a.methods:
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
        seen, front, n_valid = [], [], 0
        TERMS.clear()
        RESID.clear()
        add_texts(a.base)
        if a.residual_prompt and a.base:
            RESID.update(terms=a.base, train=BASE[0], corr=residual_summary(a.base))
        for rnd in range(a.rounds):
            if m == "LLM":
                texts = LM.generate(TOK, MODEL, prompt(elites_of(front)), a.per_round, seed=seed * 100 + rnd)
                props = [G.from_text(t) for t in texts]
            else:
                props = [G.typed_expr(rng, G.TARGET_UNIT, max_depth=int(rng.integers(2, 5))) for _ in range(a.per_round)]
                props = [["Mul", "cz"] + p if rng.random() < 0.5 else ["Mul", "c"] + p for p in props]
            for k, tk in enumerate(props):
                e = score(tk, m, seed, rnd, k)
                if e is not None:
                    add_terms(G.parse(G.from_text(e["expr"])))
                    n_valid += 1
                    if e not in seen:
                        seen.append(e)
            front = pareto(seen)
            pool = pool_select()
            if pool is not None:
                pe = {**pool, "pool": True}
                if all(f["expr"] != pe["expr"] for f in seen):
                    seen.append(pe)
                front = pareto(seen)
            if a.residual_prompt and pool is not None:
                RESID.clear()
                RESID.update(terms=pool["terms"], train=pool["train"], corr=residual_summary(pool["terms"]))
                log(f"seed {seed} {m} round {rnd}: residual corr " + json.dumps({k: round(v, 3) for k, v in RESID["corr"].items()}))
            log(f"seed {seed} {m} round {rnd}: pool {len(TERMS)} terms → {pool and (pool['terms'], round(pool['val'], 3))}")
            log(f"seed {seed} {m} round {rnd}: valid so far {n_valid}, unique {len(seen)}, front "
                f"{[(f['expr'], round(f['val'], 3), f['size']) for f in front][:5]}")
        sel = select(front)
        summary["seeds"][seed][m] = {"valid": n_valid, "unique": len(seen), "budget": a.rounds * a.per_round,
                                     "front": front, "selected": sel, "seconds": time.time() - t_m}
        cand_f.flush()
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        log(f"seed {seed} {m}: selected {sel and (sel['expr'], round(sel['val'], 3))} ({time.time() - t_m:.0f} s)")
log("done")
