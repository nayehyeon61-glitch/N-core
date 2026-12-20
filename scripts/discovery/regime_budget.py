"""Do different regimes of the atmosphere ask for different terms? (design.md §62.21)

The question behind a mixture of experts: friction at the land and the sea surface, the turbulence it makes and the
length scales that matter change with height and place (Pope §7.1: the viscous sublayer, the log law and the outer
layer scale differently, the mixing length grows with the distance from the wall), so the equation the LLM proposes may
have to differ from regime to regime. Before experts are built this script measures it on the stored one-day residuals
of a world (``noise_data.py --ref``; the residual ``e0`` of the world WITHOUT the equation), with three structures:

    S0  one list of K terms for the whole atmosphere, one coefficient per layer          (the equation as it is now)
    S1  the same list, a coefficient per layer and horizontal class                      (gates on the STRENGTH)
    S2  K terms chosen separately in every regime, coefficients as S1                    (experts: different TERMS)

A regime is a layer band (near the surface / free troposphere / upper layers) times a horizontal class (sea or land,
tropics or extratropics). Terms are chosen greedily on the fit year and scored on the held-out year as the share of
the squared one-day residual they explain. S1 − S0 is what gating the strengths buys; S2 − S1 is what different terms
per regime buy, with a bootstrap over the held-out days. The part of every term proportional to the anomalies T′ is
left out by default (``--raw`` keeps it): a term that only rescales the anomalies is a damping, not physics (§62.19).

The output (JSON) holds, per regime, the residual it carries, the terms chosen there and a feedback text for an LLM
that proposes terms for that regime.

    python -I scripts/discovery/regime_budget.py --data-file runs/noise/data.pt \
        --formula-json runs/eqipinn/pool.json:POOL26 --out runs/noise/regime_budget.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery.eq_integral import split_terms  # noqa: E402
from ncore.discovery.noise_score import NoiseFit, strip_coefficient  # noqa: E402
from ncore.discovery.regimes import (BANDS, GATE_SETS, HCLASS, alive, band_of_layers, explained, gated,  # noqa: E402
                                     gates_from_static, grams, grams_gated, greedy, greedy_blocks,
                                     horizontal_classes, keep, neutral_by, regime_feedback, rescale)

ap = argparse.ArgumentParser()
ap.add_argument("--data-file", default="runs/noise/data.pt")
ap.add_argument("--formula-json", default=None, help="PATH:KEY of a pool (formulas[KEY].expr); its terms are scored")
ap.add_argument("--bodies", nargs="*", default=[], help="further terms in the grammar's text form (no coefficient)")
ap.add_argument("--ref", default="e0", help="the residual the terms are fitted to: e0 (world without the equation) or e")
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"), help="the directory with static.npz (land–sea mask)")
ap.add_argument("--k", type=int, default=6, help="the largest number of terms")
ap.add_argument("--tropics", type=float, default=25.0, help="the tropics end at this latitude (degrees)")
ap.add_argument("--raw", action="store_true", help="keep the part of the terms proportional to the anomalies")
ap.add_argument("--neutral-scope", default="regime", choices=["regime", "layer"],
                help="where a term must not rescale the anomalies: in every horizontal class (regime) or only over a "
                     "whole layer; with 'layer' a term with a coefficient or a gate of its own class is a relaxation "
                     "of that class again")
ap.add_argument("--gated", action="store_true",
                help="also the smooth form that can stand in the equation: every term times the gate products (1, Gl, "
                     "Gt, Gl·Gt), a coefficient per layer; the best gated terms are written as a pool for eq_select.py")
ap.add_argument("--gated-top", type=int, default=24, help="the number of gated terms of the pool that is written")
ap.add_argument("--no-offsets", action="store_true",
                help="without the static offsets. By default every structure first gets a constant heating per layer "
                     "and horizontal class (the mean bias of a regime, which is not a term of the dynamics): what is "
                     "reported is what the terms explain on top of it")
ap.add_argument("--placebo", action="store_true",
                help="the control: the same sizes, but the horizontal classes dealt to the cells and the bands to the "
                     "layers at random (regimes without physics: S1 − S0 and S2 − S1 should vanish)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 1)))

D = torch.load(a.data_file, weights_only=False)
NF = NoiseFit(D)
V = D["area"].shape[0]
w = NF.w  # [V], mean one
hcl = horizontal_classes(D["lat"].double().numpy(), a.data, a.tropics)  # [V] in 0..3
sigma = (D["fit"]["p"].double().mean((0, 2)) / D["fit"]["p"].double().mean((0, 2)).max()).numpy()  # [L], 1 = lowest
band = band_of_layers(sigma)  # [L] in 0..2
L, H = sigma.shape[0], len(HCLASS)
if a.placebo:
    rng = np.random.default_rng(a.seed)
    hcl, band = rng.permutation(hcl), rng.permutation(band)

bodies = list(a.bodies)
if a.formula_json:
    path, key = a.formula_json.rsplit(":", 1)
    expr = json.load(open(path))["formulas"][key]["expr"]
    bodies += [b for b in (G.to_text(n) for n in split_terms(G.parse(G.from_text(expr)))) if b not in bodies]


def am(x):
    return (x * w).mean(-1, keepdim=True)


# where a term must not rescale the anomalies: the indicators of the horizontal classes, or the whole layer
NB = torch.stack([torch.as_tensor(hcl == h, dtype=torch.float64) for h in range(H)]) if a.neutral_scope == "regime" \
    else torch.ones(1, V, dtype=torch.float64)


GONE: list[str] = []


def fields(split: str, project: bool = True) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """e [D, L, V] (layer means left out) and the terms X [K, D, L, V] (float32): with ``project`` without their
    layer mean and (unless --raw) their part proportional to the anomalies, else as evaluated."""
    d = NF.sets[split]
    ta = d["Ta"].double()
    ctx, none, xs, names = NF.ctx(split), torch.zeros(0, dtype=torch.float64), [], []
    for body in bodies:
        try:
            g = G.evaluate(strip_coefficient(G.parse(G.from_text(body))), ctx, none) * torch.ones_like(ctx["T"])
        except Exception:  # noqa: BLE001  (Lap / Dl without the mesh operators)
            continue
        x = g if not project else g - am(g) if a.raw else neutral_by(g, ta, w, NB)
        if not bool(torch.isfinite(x).all()):
            continue
        if project and body not in GONE and split == "fit" and \
                float((x * x * w).mean()) <= 1e-6 * float(((g - am(g)).square() * w).mean()):
            GONE.append(body)  # the term IS a relaxation: the projection leaves only rounding
        if project and body in GONE:
            continue
        xs.append(x.float())
        names.append(body)
    if project and not a.no_offsets:  # the static offsets: the indicator of every horizontal class
        for h in range(H):
            o = torch.as_tensor(hcl == h, dtype=torch.float64) * torch.ones_like(ta)
            xs.append((o - am(o)).float())
            names.append(f"[offset: {HCLASS[h]}]")
    if not project and not a.no_offsets:  # for the gated pool: the constant, whose gated forms are the offsets
        xs.append(torch.ones_like(ta).float())
        names.append("one")
    e = d[a.ref].double()
    return e - am(e), torch.stack(xs), names


e, X, names = fields("fit")
scale = (X.double().square() * w).mean((1, 2, 3)).sqrt().clamp_min(1e-300)  # [K]
fit = grams(e, X, w, hcl, scale)
del X
e, X, names_v = fields("val")
assert names_v == names
val = grams(e, X, w, hcl, scale)
del X, e
K = len(names)
Af, bf = fit["A"].mean(0), fit["b"].mean(0)  # [L, H, K, K], [L, H, K]
tot = float(val["ee"].mean(0).sum())
if GONE:
    print(f"left out, nothing but a relaxation of the anomalies: {GONE}")
print(f"residual {a.ref}: held-out mean square {tot:.4f} K² (layer means left out); {K} terms"
      f"{'' if a.raw else f' (their part proportional to the anomalies left out, per {a.neutral_scope})'}; "
      f"σ of the layers {np.round(sigma, 2).tolist()}")

# the groups that share a coefficient: S0 a layer, S1 / S2 a layer and a horizontal class
G0 = [[(layer, h) for h in range(H)] for layer in range(L)]
G1 = [[(layer, h)] for layer in range(L) for h in range(H)]
REG = [(bd, h) for bd in range(len(BANDS)) for h in range(H)]  # the regimes of S2
cells_of = {r: [(layer, r[1]) for layer in range(L) if band[layer] == r[0]] for r in REG}

OFF = [i for i, n in enumerate(names) if n.startswith("[offset")]  # in every structure from the start
DYN = [i for i in range(K) if i not in OFF]
sel0 = greedy(Af, bf, G0, a.k, start=OFF, among=DYN)
sel1 = greedy(Af, bf, G1, a.k, start=OFF, among=DYN)
sel2 = {r: greedy(Af, bf, [[c] for c in cells_of[r]], a.k, start=OFF, among=DYN) for r in REG if cells_of[r]}


def score(k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Held-out explained mean square per day, [Dv, L, H] each, for S0, S1 and S2 with k terms."""
    s0 = explained(Af, bf, val["A"], val["b"], G0, OFF + sel0[:k])
    s1 = explained(Af, bf, val["A"], val["b"], G1, OFF + sel1[:k])
    s2 = torch.zeros_like(s1)
    for r, s in sel2.items():
        s2 += explained(Af, bf, val["A"], val["b"], [[c] for c in cells_of[r]], OFF + s[:k])
    return s0, s1, s2


gen = torch.Generator().manual_seed(a.seed)
Dv = val["ee"].shape[0]
idx = torch.randint(0, Dv, (a.boot, Dv), generator=gen)


def ci(x: torch.Tensor) -> list[float]:
    """x [Dv]: the mean and the 95 % interval of a bootstrap over the held-out days, in % of the residual."""
    bs = x[idx].mean(1)
    return [round(100 * float(x.mean()) / tot, 2), round(100 * float(bs.quantile(0.025)) / tot, 2),
            round(100 * float(bs.quantile(0.975)) / tot, 2)]


base = None
if OFF:
    base = ci(score(0)[0].sum((1, 2)))
    print(f"\nthe static offsets alone (a constant heating per layer and horizontal class): {base[0]:.2f} % "
          f"[{base[1]:.2f}, {base[2]:.2f}]; they are part of every structure below")
print("\nshare of the held-out squared residual explained (%), by the number of terms K")
print(f"{'K':>2s} {'S0 per layer':>13s} {'S1 + class':>11s} {'S2 experts':>11s}   {'S1 − S0 [95 %]':>24s} {'S2 − S1 [95 %]':>24s}")
table = []
for k in range(1, a.k + 1):
    s0, s1, s2 = score(k)
    r = {"k": k, "S0": ci(s0.sum((1, 2)))[0], "S1": ci(s1.sum((1, 2)))[0], "S2": ci(s2.sum((1, 2)))[0],
         "S1-S0": ci((s1 - s0).sum((1, 2))), "S2-S1": ci((s2 - s1).sum((1, 2)))}
    table.append(r)
    print(f"{k:2d} {r['S0']:13.2f} {r['S1']:11.2f} {r['S2']:11.2f}   "
          f"{r['S1-S0'][0]:+7.2f} [{r['S1-S0'][1]:+.2f}, {r['S1-S0'][2]:+.2f}]   "
          f"{r['S2-S1'][0]:+7.2f} [{r['S2-S1'][1]:+.2f}, {r['S2-S1'][2]:+.2f}]")

print(f"\nthe list for the whole atmosphere: S0 {[names[i] for i in sel0]}\n{'':35s}S1 {[names[i] for i in sel1]}")
s0, s1, s2 = score(a.k)
single = {}  # the best single term of every regime and what the whole-atmosphere first term does there
print(f"\nby regime, K = {a.k}: its share of the residual, the share of ITS residual explained (S0 / S1 / S2, %), "
      "S2 − S1 with the interval, the terms chosen there (* = also in the whole-atmosphere list S1)")
regimes = []
for r in REG:
    if r not in sel2:
        continue
    li = [c[0] for c in cells_of[r]]
    own = val["ee"][:, li, r[1]].sum(1)  # [Dv]
    mine = float(own.mean())
    part = [float(s[:, li, r[1]].sum(1).mean()) / mine * 100 for s in (s0, s1, s2)]
    d = (s2 - s1)[:, li, r[1]].sum(1)
    bs = d[idx].mean(1)
    dci = [round(100 * float(d.mean()) / mine, 2), round(100 * float(bs.quantile(0.025)) / mine, 2),
           round(100 * float(bs.quantile(0.975)) / mine, 2)]
    chosen = [names[i] for i in sel2[r]]
    shared = len(set(sel2[r]) & set(sel1))
    name = f"{BANDS[r[0]]}, {HCLASS[r[1]]}"
    row = {"regime": name, "band": BANDS[r[0]], "class": HCLASS[r[1]], "layers": li,
           "residual_share": round(100 * mine / tot, 2), "S0": round(part[0], 2), "S1": round(part[1], 2),
           "S2": round(part[2], 2), "S2-S1": dci, "terms": chosen, "shared_with_global": shared}
    regimes.append(row)
    print(f"{name:42s} {row['residual_share']:5.1f}%   {part[0]:5.1f} / {part[1]:5.1f} / {part[2]:5.1f}   "
          f"{dci[0]:+5.1f} [{dci[1]:+.1f}, {dci[2]:+.1f}]   "
          + ", ".join(("*" if i in sel1 else "") + names[i] for i in sel2[r]))
overlap = float(np.mean([r["shared_with_global"] / a.k for r in regimes]))
first = {}
for r in regimes:
    first.setdefault(r["terms"][0], []).append(r["regime"])
print(f"\nmean overlap of a regime's {a.k} terms with the whole-atmosphere list: {100 * overlap:.0f} %; "
      f"{len(first)} different first terms over {len(regimes)} regimes")
fb = {r["regime"]: regime_feedback(r, [names[i] for i in sel1]) for r in regimes}

gated_out = None
if a.gated:
    # The smooth form: the gates are part of the terms, every gated term has a coefficient per layer (as in the core).
    del fit, val
    gates = gates_from_static(D["lat"].double().numpy(), a.data, tropics_deg=a.tropics)
    S = len(GATE_SETS)
    parts = {}
    for split in ("fit", "val"):
        e, X, names_g = fields(split, project=False)
        parts[split] = grams_gated(e, X, None if a.raw else NF.sets[split]["Ta"].double(), w, gates,
                                   scope=a.neutral_scope)
        del X, e
    gnames = [gated(n, gs) for n in names_g for gs in GATE_SETS]
    live = alive(parts["fit"])  # a gated relaxation (Mul(Gt, Ta)) leaves nothing: it is not a term
    gone = [gnames[i] for i in range(len(gnames)) if i not in live]
    if gone:
        print(f"\ngated terms left out, nothing but a relaxation of a regime's anomalies: {gone}")
    fg, vg, _ = rescale(keep(parts["fit"], live), keep(parts["val"], live))
    Ag, bg = fg["A"].mean(0), fg["b"].mean(0)
    GL = [[(layer, 0)] for layer in range(L)]
    pos = {i: n for n, i in enumerate(live)}  # index in the full gated pool → index among the live ones
    gnames = [gnames[i] for i in live]
    Kb = len(names_g)
    koff = names_g.index("one") if "one" in names_g else -1  # its gated forms are the static offsets
    offg = [pos[koff * S + j] for j in range(S) if koff >= 0 and koff * S + j in pos]
    for i in offg:  # Mul(Gl, Mul(Gt, one)) → Mul(Gl, Gt)
        gnames[i] = gnames[i].replace("Mul(Gt, one)", "Gt").replace("Mul(Gl, one)", "Gl")
    plain = [pos[k * S] for k in range(Kb) if k * S in pos and k != koff]  # the ungated terms
    blocks = [[pos[k * S + j] for j in range(S) if k * S + j in pos] if k != koff else [] for k in range(Kb)]
    bnames = [names_g[k] for k in range(Kb) if blocks[k]]
    blocks = [bl for bl in blocks if bl]
    dyn = [i for i in range(len(gnames)) if i not in offg]
    p0 = greedy_blocks(Ag, bg, GL, [[i] for i in plain], a.k, start=offg)  # K ungated terms
    p1 = greedy_blocks(Ag, bg, GL, blocks, a.k, start=offg)  # K terms, each with all its gates
    p2 = greedy(Ag, bg, GL, max(S * a.k, a.gated_top), start=offg, among=dyn)  # the best gated terms, one at a time
    totg = float(vg["ee"].mean(0).sum())
    gbase = ci(explained(Ag, bg, vg["A"], vg["b"], GL, offg).sum((1, 2))) if offg else None
    if offg:
        print(f"\nthe static offsets as gates ({', '.join(gnames[i] for i in offg)}, a coefficient per layer) alone: "
              f"{gbase[0]:.2f} % [{gbase[1]:.2f}, {gbase[2]:.2f}]; part of every column below")
    print("\nthe smooth gates in the terms (a coefficient per layer): share of the held-out squared residual "
          "explained (%)")
    print(f"{'K':>2s} {'K terms':>9s} {'K terms × 4 gates':>18s} {'best 4K gated':>14s}   "
          f"{'gates − none [95 %]':>24s} {'best − all gates [95 %]':>26s}")
    gtable = []
    for k in range(1, a.k + 1):
        g0 = explained(Ag, bg, vg["A"], vg["b"], GL, offg + [plain[i] for i in p0[:k]]).sum((1, 2))
        g1 = explained(Ag, bg, vg["A"], vg["b"], GL, offg + [t for i in p1[:k] for t in blocks[i]]).sum((1, 2))
        g2 = explained(Ag, bg, vg["A"], vg["b"], GL, offg + p2[:S * k]).sum((1, 2))
        r = {"k": k, "plain": ci(g0)[0], "all_gates": ci(g1)[0], "best_gated": ci(g2)[0],
             "all_gates-plain": ci(g1 - g0), "best_gated-all_gates": ci(g2 - g1)}
        gtable.append(r)
        print(f"{k:2d} {r['plain']:9.2f} {r['all_gates']:18.2f} {r['best_gated']:14.2f}   "
              f"{r['all_gates-plain'][0]:+7.2f} [{r['all_gates-plain'][1]:+.2f}, {r['all_gates-plain'][2]:+.2f}]   "
              f"{r['best_gated-all_gates'][0]:+7.2f} [{r['best_gated-all_gates'][1]:+.2f}, "
              f"{r['best_gated-all_gates'][2]:+.2f}]")
    order = [gnames[i] for i in p2[:a.gated_top]]
    curve = [ci(explained(Ag, bg, vg["A"], vg["b"], GL, offg + p2[:n]).sum((1, 2)))[0]
             for n in range(1, a.gated_top + 1)]
    print("the gated terms in the order chosen (held-out share explained so far, %):")
    for n, (t, c) in enumerate(zip(order, curve), 1):
        print(f"  {n:2d} {t:44s} {c:6.2f}")
    assert abs(totg - tot) < 1e-9 * tot


    def sum_expr(bodies: list[str]) -> str:
        return f"Mul(cz, {bodies[0]})" if len(bodies) == 1 else f"Add(Mul(cz, {bodies[0]}), {sum_expr(bodies[1:])})"

    offs = [gnames[i] for i in offg]
    gated_out = {"table": gtable, "order": order, "curve": curve, "plain_terms": [gnames[plain[i]] for i in p0],
                 "gate_all_terms": [bnames[i] for i in p1], "left_out": gone, "offsets": offs, "offsets_alone": gbase,
                 "formulas": {f"GATED{len(order)}": {"expr": sum_expr(order)},
                              **{f"GATED{n}": {"expr": sum_expr(order[:n])} for n in (6, 12, 16) if n < len(order)},
                              "PLAIN": {"expr": sum_expr([gnames[plain[i]] for i in p0])},
                              **({"OFFSETS": {"expr": sum_expr(offs)}} if offs else {})}}
if a.out:
    json.dump({"data": a.data_file, "ref": a.ref, "neutral": not a.raw, "k": a.k, "residual": tot, "terms": names,
               "sigma": np.round(sigma, 4).tolist(), "offsets_alone": base, "table": table,
               "global_S0": [names[i] for i in sel0],
               "global_S1": [names[i] for i in sel1], "regimes": regimes, "overlap": overlap,
               "first_terms": first, "feedback": fb,
               **({"gated": gated_out, "formulas": gated_out["formulas"]} if gated_out else {})},
              open(a.out, "w"), indent=1, ensure_ascii=False)
