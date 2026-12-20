"""Choosing the equation's terms in the integral form, through the core (design.md §62.5).

A term g_k added to the temperature equation changes the state after a day by its Duhamel integral along the core's
flow, R_k = ∫₀ᵀ Φ(T, t) g_k dt. The core gives R_k directly: run the day with a small coefficient on the term and
subtract the day without it. The one-day residual e of the world (core + Π) is then regressed on the R_k in the energy
metric,  e ≈ Σ_k c_k R_k,  by forward selection with a ridge and held-out days. This is weak-form sparse regression
(WSINDy, arXiv:2007.02848) whose test functions are carried by the core's own propagator, and it sees the collinearity
of the terms' integrals, which the gradient at c = 0 (``eq_ipinn.py --screen``, one column of the same normal
equations at a time) does not: there five of the first eight terms were multiples of ω/p.

Before any term is fitted it has to be integrable (§62.7): every term is run for a day at ±``--stab-amp`` times the
Π field's forcing; a sign that blows the day up (or moves a temperature by more than ``--stab-dt`` K) is not admissible,
a term with no admissible sign leaves the pool, and a term that is a (hyper)diffusion of T keeps the sign that damps
(``wellposed_sign``). Forward selection then only takes a term when every chosen coefficient has an admissible sign.

``--neutral`` (§62.19): every response is that of the term without its part proportional to the temperature anomaly
T′ (per layer and time step). A squared one-day or three-day loss rewards a term that shrinks the anomalies (the
conditional mean), and such a term slows the core's error growth by calming the flow (§62.18); with the projection the
selection sees only what a term moves, converts or creates.

Writes OUT/select.json: the stability table, the order of selection with the explained share of the residual energy on the fitting and
the held-out days, and formulas TOPk with their coefficients (uniform over the layers of each vertical group, in the
units each term needs) for ``eq_ipinn.py --formula-json OUT/select.json:TOP6 --coef-init json``.

    python -I scripts/discovery/eq_select.py --formula-json runs/eqipinn/pool.json:POOL26 --out runs/eqipinn/select1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery import periods  # noqa: E402
from ncore.discovery.eq_integral import (Attached, EquationIntegral, split_terms, term_scales,  # noqa: E402
                                         wellposed_sign)
from ncore.dynamics.sigma_dual import BlowUp  # noqa: E402
from ncore.discovery.pi_target import IPINN, PiTarget, r0_world  # noqa: E402
from ncore.model.riemann_gcm import day_of_year  # noqa: E402
from ncore.stochastic.pifield import PiField  # noqa: E402
from ncore.device import save_host  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--formula-json", required=True, help="PATH:KEY of the pool (formulas[KEY].expr)")
ap.add_argument("--pi-tables", default=f"{IPINN}/v6do_ipinn8_pi_s200.pt")
ap.add_argument("--transfer", default=f"{IPINN}/v6do_ipinn8cap_h_s200.pt")
ap.add_argument("--no-pi", action="store_true", help="the residual and the responses of the core alone (no Π)")
ap.add_argument("--fit-days", type=int, default=8, help="days of 2015–2016")
ap.add_argument("--val-days", type=int, default=4, help="days of 2017")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--eps", type=float, default=0.5, help="the term's size in the response run, in units of the Π field's "
                "temperature forcing")
ap.add_argument("--groups", type=int, default=1, help="vertical groups of layers with their own coefficient")
ap.add_argument("--kmax", type=int, default=8)
ap.add_argument("--ridge", type=float, default=1e-3)
ap.add_argument("--stab-amp", type=float, default=2.0, help="size of the stability runs (0: no stability screen)")
ap.add_argument("--stab-from", default=None, help="select.json of another run: take its stability table (same pool)")
ap.add_argument("--stab-dt", type=float, default=40.0, help="largest one-day change of a temperature (K) still stable")
ap.add_argument("--split-max", type=int, default=6)
ap.add_argument("--no-gamma-clamp", action="store_true")
ap.add_argument("--neutral", action="store_true",
                help="responses of the terms without their part proportional to T′ (both signs, a linear projection; "
                     "§62.19): a term cannot be chosen for shrinking or inflating the anomalies")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


path, _, key = a.formula_json.partition(":")
bodies = [G.to_text(b) for b in split_terms(G.parse(G.from_text(json.load(open(path))["formulas"][key]["expr"])))]
P = PiTarget(a.data, r0_world(a.pi_tables, a.transfer))
fc, model, core, pi = P.fc, P.model, P.core, P.pi
deg = pi.deg.long()
fwd = pi.fwd.double()
W = (pi.hm.double() ** 2).clone()
W[:, deg == 0] = 0
sqW = W.sqrt()
view = getattr(core, "vertex_view", None)
pack = lambda st: PiField.pack(view(st) if view is not None else st, pi.fields)  # noqa: E731
ts, tT = term_scales(P, bodies, [f"{periods.fit_years()[-1]}-{m:02d}-15" for m in (1, 3, 5, 7, 9, 11)])
eq = EquationIntegral(P, bodies, ts, tT, cond="none", gamma_clamp=None if a.no_gamma_clamp else (0.75, 1.0))
if a.neutral:
    eq.neutral = "both"
att = Attached(P, eq)
core.cfl_split_max = a.split_max
if a.no_pi:
    core.pi = None
K, L = len(bodies), eq.L
groups = [list(range(L))[i * L // a.groups:(i + 1) * L // a.groups] for i in range(a.groups)]
cols = [(k, g) for k in range(K) for g in range(a.groups)]


@torch.no_grad()
def day(x0, t0):
    pi.reset()
    att.doy = day_of_year(t0)
    model(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
    return (pack(model._last[1]).double() @ fwd) * sqW  # [B, P, M] in the energy metric


@torch.no_grad()
def collect(dates):
    """e [N, D] and R [N, D, C]: the residual and the unit responses of every column, flattened over rows and modes."""
    E, R = [], []
    for i in range(0, len(dates), a.batch):
        dd = dates[i:i + a.batch]
        x0, t0 = fc.initial_state([d.isoformat() for d in dd])
        x1, _ = fc.initial_state([(d + dt.timedelta(days=1)).isoformat() for d in dd])
        T1 = (pack(model.balance(model.encode(x1))).double() @ fwd) * sqW
        eq.theta.zero_()
        F0 = day(x0, t0)
        E.append((T1 - F0).flatten(1))
        r = []
        for k, g in cols:
            eq.theta.zero_()
            eq.theta[k, groups[g]] = a.eps
            try:
                r.append(((day(x0, t0) - F0) / a.eps).flatten(1))
            except BlowUp:
                log(f"response of {bodies[k]} blew up on {dd[0]}: taken as zero")
                r.append(torch.zeros_like(F0).flatten(1))
        if i == 0:  # is the day linear in the coefficient at this size?
            eq.theta.zero_()
            eq.theta[cols[0][0], groups[cols[0][1]]] = a.eps / 2
            half = ((day(x0, t0) - F0) / (a.eps / 2)).flatten(1)
            log(f"linearity ({bodies[cols[0][0]]}): |R(ε) − R(ε/2)| / |R| = "
                f"{float((r[0] - half).norm() / r[0].norm()):.3f}")
        eq.theta.zero_()
        R.append(torch.stack(r, -1))
        log(f"responses of {len(dd)} days from {dd[0]} done")
    return torch.cat(E), torch.cat(R)


@torch.no_grad()
def stability(dates):
    """Per term: whether a day with the coefficient at +amp and at −amp stays inside the scheme's range."""
    x0, t0 = fc.initial_state([d.isoformat() for d in dates])
    eq.theta.zero_()
    day(x0, t0)
    ref = model._last[1].temp.clone()
    out = {}
    for k, b in enumerate(bodies):
        ok = {}
        for name, sg in (("pos", 1.0), ("neg", -1.0)):
            eq.theta.zero_()
            eq.theta[k] = sg * a.stab_amp
            try:
                day(x0, t0)
                d_t = float((model._last[1].temp - ref).abs().max())
                ok[name] = bool(d_t == d_t and d_t < a.stab_dt)
                ok[name + "_dT"] = round(d_t, 2)
            except BlowUp:
                ok[name], ok[name + "_dT"] = False, None
        rule = wellposed_sign(eq.nodes[k])
        ok["sign"] = rule if rule else (0 if ok["pos"] and ok["neg"] else 1 if ok["pos"] else -1 if ok["neg"] else None)
        if rule and not ok["pos" if rule > 0 else "neg"]:
            ok["sign"] = None
        out[b] = ok
        log(f"stability {b}: + {ok['pos']} (max ΔT {ok['pos_dT']}), − {ok['neg']} (max ΔT {ok['neg_dT']}) → sign {ok['sign']}")
    eq.theta.zero_()
    return out


fit = [dt.date(2015, 1, 9) + dt.timedelta(days=int(i * 720 / a.fit_days)) for i in range(a.fit_days)]
if periods.is_set():  # a longer record (the + version): the same number of days over all of its years
    fit = [dt.date.fromisoformat(d) for d in periods.dates_over(periods.fit_years(), a.fit_days)]
val = [dt.date(periods.val_year(), 1, 20) + dt.timedelta(days=int(i * 340 / a.val_days)) for i in range(a.val_days)]
if a.stab_from:
    stab = json.load(open(a.stab_from))["stability"]
elif a.stab_amp > 0:
    stab = stability(fit[::max(1, len(fit) // 4)][:4])
else:
    stab = {b: {"sign": wellposed_sign(n)} for b, n in zip(bodies, eq.nodes)}
sign = [stab[b]["sign"] for b in bodies]
live = [k for k in range(K) if sign[k] is not None]
log(f"{len(live)} of {K} terms are integrable; left out: {[bodies[k] for k in range(K) if sign[k] is None]}")
cols = [(k, g) for k in live for g in range(a.groups)]
Ef, Rf = collect(fit)
Ev, Rv = collect(val)
save_host({"bodies": bodies, "cols": cols, "Ef": Ef, "Rf": Rf, "Ev": Ev, "Rv": Rv}, os.path.join(a.out, "responses.pt"))
A = torch.einsum("ndc,nde->ce", Rf, Rf)
b = torch.einsum("ndc,nd->c", Rf, Ef)
e2f, e2v = float(Ef.square().sum()), float(Ev.square().sum())


def solve(idx):
    Ai = A[idx][:, idx]
    return torch.linalg.solve(Ai + a.ridge * Ai.diagonal().mean() * torch.eye(len(idx), dtype=A.dtype), b[idx])


def explained(idx, c):
    f = 1 - float((Ef - Rf[..., idx] @ c).square().sum()) / e2f
    v = 1 - float((Ev - Rv[..., idx] @ c).square().sum()) / e2v
    return f, v


def admissible(idx, c) -> bool:
    return all(sign[cols[j][0]] * float(cj) >= 0 for j, cj in zip(idx, c))


single = {}
for k in live:
    idx = [j for j, (kk, _) in enumerate(cols) if kk == k]
    c = solve(idx)
    single[bodies[k]] = explained(idx, c) if admissible(idx, c) else (0.0, 0.0)
log("each term alone (explained share of the residual energy, fit / held-out): "
    + ", ".join(f"{t} {100 * f:.2f}/{100 * v:.2f}" for t, (f, v) in sorted(single.items(), key=lambda x: -x[1][0])))
chosen, steps = [], []
for _ in range(min(a.kmax, len(live))):
    best = None
    for k in live:
        if k in chosen:
            continue
        idx = [j for j, (kk, _) in enumerate(cols) if kk in chosen + [k]]
        c = solve(idx)
        if not admissible(idx, c):  # the fit would need a sign that cannot be integrated
            continue
        f, v = explained(idx, c)
        if best is None or f > best[0]:
            best = (f, v, k)
    if best is None:
        break
    chosen.append(best[2])
    steps.append({"term": bodies[best[2]], "fit": best[0], "val": best[1]})
    log(f"+ {bodies[best[2]]}: explained fit {100 * best[0]:.2f} %, held-out {100 * best[1]:.2f} %")
formulas = {}
for n in range(1, len(chosen) + 1):
    sel = chosen[:n]
    idx = [j for j, (kk, _) in enumerate(cols) if kk in sel]
    c = solve(idx)
    an = torch.zeros(K, L, dtype=torch.float64)  # normalised coefficients, uniform inside each vertical group
    for j, cj in zip(idx, c):
        an[cols[j][0], groups[cols[j][1]]] = cj
    phys = (an * eq.t_scale[None] / eq.term_scale)[sel]
    expr = f"Mul(cz, {bodies[sel[-1]]})"
    for k in reversed(sel[:-1]):
        expr = f"Add(Mul(cz, {bodies[k]}), {expr})"
    formulas[f"TOP{n}"] = {"expr": expr, "coef": phys.flatten().tolist(), "a": an[sel].tolist(),
                           "sign": [sign[k] for k in sel]}
json.dump({"fit_days": [d.isoformat() for d in fit], "val_days": [d.isoformat() for d in val], "eps": a.eps,
           "groups": groups, "stability": stab, "single": single, "steps": steps, "formulas": formulas},
          open(os.path.join(a.out, "select.json"), "w"), indent=1)
att.detach()
log("done")
