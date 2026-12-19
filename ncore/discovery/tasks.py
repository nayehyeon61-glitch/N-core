"""Synthetic masked-term tasks for the generators (design §05 stage 1) and the residual summary given to them.

A task = (target quantity, its units, the variables and operators allowed, a summary of the residual the missing term
must explain) → the missing term as a pre-order token sequence. Training tasks are random unit-consistent terms
evaluated on real N-core states; every term equivalent to the experiment's answers (c·T·ω/p and the hidden-structure
family c₁·T·ω/p·(1 + c₂ tanh((T − T0)/T0))) is removed from the training set.
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.discovery import grammar as G

UNITS = {"K/s": (1, -1, 0, 0), "1/s": (0, -1, 0, 0), "K": (1, 0, 0, 0), "Pa/s": (0, -1, 1, 0)}
TARGET_NAME = {"K/s": "temperature tendency dT/dt", "1/s": "specific-humidity tendency dq/dt (kg/kg per s)",
               "K": "temperature increment", "Pa/s": "pressure tendency dp/dt"}
FEATS = ("T", "q", "omega_p", "p")
FORBIDDEN = [G.from_text("Mul(c, Mul(T, omega_p))"),
             G.from_text("Mul(c, Mul(Mul(T, omega_p), Add(one, Mul(c, Tanh(Div(Sub(T, T0), T0))))))")]


def summary(r: list[torch.Tensor], ctxs: list[dict]) -> dict:
    """Residual summary: rms, correlations with T, q, ω/p, p and the products T·ω/p, q·ω/p are NOT given (they
    would name the answer); only the base variables, the fraction of cells where the residual has the sign of ω/p,
    and correlations by level band (upper / middle / lower third of the layers)."""
    rr = torch.cat([x.flatten() for x in r]).double()
    out = {"rms": float(rr.pow(2).mean().sqrt())}
    for k in FEATS:
        v = torch.cat([c[k].expand_as(x).flatten() for c, x in zip(ctxs, r)]).double()
        out[f"corr_{k}"] = float(torch.corrcoef(torch.stack([rr, v]))[0, 1]) if v.std() > 0 else 0.0
    w = torch.cat([c["omega_p"].flatten() for c in ctxs]).double()
    nz = (w.abs() > 0) & (rr.abs() > 0)
    out["sign_with_omega"] = float(((rr[nz] > 0) == (w[nz] > 0)).double().mean()) if nz.any() else 0.5
    L = r[0].shape[-2]
    for name, sl in (("upper", slice(0, L // 3)), ("middle", slice(L // 3, 2 * L // 3)), ("lower", slice(2 * L // 3, L))):
        x = torch.cat([q[..., sl, :].flatten() for q in r]).double()
        out[f"rms_{name}"] = float(x.pow(2).mean().sqrt())
    for k, v in out.items():
        out[k] = 0.0 if not np.isfinite(v) else v
    return out


def feature_vector(s: dict, unit: str) -> torch.Tensor:
    """Numeric condition for the edit model."""
    f = [np.log10(max(s["rms"], 1e-30)) / 10, s["corr_T"], s["corr_q"], s["corr_omega_p"], s["corr_p"],
         2 * s["sign_with_omega"] - 1]
    tot = max(s["rms_upper"] + s["rms_middle"] + s["rms_lower"], 1e-30)
    f += [s["rms_upper"] / tot, s["rms_middle"] / tot, s["rms_lower"] / tot]
    f += [1.0 if unit == u else 0.0 for u in UNITS]
    return torch.tensor(f, dtype=torch.float32)


def prompt(unit: str, s: dict) -> str:
    """The LLM's input (no answer, no KAPPA, no equation code)."""
    return (
        "Task: propose the missing term of an atmospheric primitive-equation model.\n"
        f"Target: {TARGET_NAME[unit]}, units {unit}. The term lives on the A-cell scalars of the mesh.\n"
        "Variables: T (K), q (kg/kg), omega_p = omega/p (1/s, already divided by pressure), p (Pa), "
        "T0 = 273.15 K, p0 = 1e5 Pa, one = 1, c = free dimensionless coefficient.\n"
        "Operators: Add Sub Mul Div Neg Exp Log Tanh Sqrt Sq Lap (Laplacian on cells). Exp, Log, Tanh need "
        "dimensionless arguments; Add/Sub need equal units.\n"
        "Residual the term must explain: "
        f"rms {s['rms']:.3g}; corr with T {s['corr_T']:+.2f}, q {s['corr_q']:+.2f}, omega_p {s['corr_omega_p']:+.2f}, "
        f"p {s['corr_p']:+.2f}; same sign as omega_p in {100 * s['sign_with_omega']:.0f}% of cells; "
        f"rms upper/middle/lower layers {s['rms_upper']:.3g}/{s['rms_middle']:.3g}/{s['rms_lower']:.3g}.\n"
        "Answer with the expression in nested call form only, e.g. Mul(c, Div(T, p0)).\nAnswer: ")


def is_forbidden(n: G.Node, ctxs: list[dict]) -> bool:
    return any(G.equivalent(n, G.parse(f), ctxs[:1], tol=1e-5) for f in FORBIDDEN)


def make_pool(ctxs: list[dict], n: int, seed: int, units=tuple(UNITS)) -> list[dict]:
    """``n`` distinct valid training tasks: random terms, checked for units and domain, deduplicated by canonical form,
    answers' equivalence class removed."""
    rng = np.random.default_rng(seed)
    seen, pool = set(), []
    tries = 0
    while len(pool) < n and tries < 400 * n:
        tries += 1
        unit = units[int(rng.integers(len(units)))]
        toks = G.typed_expr(rng, UNITS[unit], max_depth=int(rng.integers(2, 5)))
        if len(toks) > 17:
            continue
        try:
            nd = G.parse(toks)
            if G.unit(nd) != UNITS[unit] or not (1 <= G.n_coef(nd) <= 3):
                continue
        except (G.ParseError, G.UnitError):
            continue
        if G.domain_check(nd, ctxs[:1]):
            continue
        try:
            key = (unit, G.canonical(nd))
        except Exception:  # noqa: BLE001
            continue
        if key in seen:
            continue
        coef = torch.tensor(rng.uniform(0.2, 2.0, G.n_coef(nd)), dtype=torch.float64)
        with torch.no_grad():
            r = [G.evaluate(nd, c, coef) for c in ctxs]
        if not all(torch.isfinite(x).all() for x in r) or float(r[0].abs().max()) == 0:
            continue
        if unit == "K/s" and is_forbidden(nd, ctxs):
            continue
        seen.add(key)
        s = summary(r, ctxs)
        pool.append({"unit": unit, "tokens": toks, "text": G.to_text(nd), "summary": s})
    return pool
