"""The experiment-II prompt: what the LLM is told about the temperature target, in one place (search and LoRA data).

``correlations`` summarises a target (or a residual) by its correlation with each state variable and with the zonal
rotation Dl(x) of the main ones; ``prompt`` writes the task text from such a summary.
"""
import math

import torch

from ncore.discovery import grammar as G

POINT = G.STATE  # T, q, omega_p, p, Ta, D, Tz, Tm, Z, Pa
ROTATED = ("T", "Ta", "Tm", "Pa", "Z", "D", "Tz")  # Dl(Pa) is the best single term but corr(Pa) is only −0.08


def correlations(ys: list[torch.Tensor], ctxs: list[dict]) -> dict:
    """{"rms", x: corr(y, x), "Dl(x)": corr(y, Dl(x))} over all states of ``ys`` [B, L, V] (one per ctx batch)."""
    yy = torch.cat([y.flatten() for y in ys])
    out = {"rms": float(yy.pow(2).mean().sqrt())}

    def corr(fn):
        v = torch.cat([fn(c, y).flatten() for c, y in zip(ctxs, ys)])
        return float(torch.corrcoef(torch.stack([yy, v]))[0, 1])
    for k in POINT:
        out[k] = corr(lambda c, y: c[k].expand_as(y))
    for k in ROTATED:
        out[f"Dl({k})"] = corr(lambda c, y: c["core"].dlam(c[k].expand_as(y)))
    return out


COND_KEYS = tuple(POINT) + tuple(f"Dl({k})" for k in ROTATED)


def feature_vector(summ: dict) -> torch.Tensor:
    """The same summary as a condition vector for the edit model: the correlations in a fixed order (a missing or
    undefined one is 0) and log10 of the rms."""
    v = [float(summ.get(k, 0.0)) for k in COND_KEYS]
    v = [0.0 if x != x else x for x in v]
    rms = float(summ.get("rms", 0.0))
    return torch.tensor(v + [math.log10(rms) if rms > 0 else -12.0], dtype=torch.float32)


# The format example of the prompt. Until 12-20 it was Mul(cz, Ta), a pure relaxation of the anomalies: the kind of
# term a squared loss rewards for calming the flow (design.md §62.18–62.19), and a small model copies its example
# (§62.16). It is now a weak ω-proportional term (0.06 % of the one-day residual), and the search does not count a
# proposal that repeats it as the LLM's own (``exp2.py``).
EXAMPLE = "Mul(cz, Mul(Ta, omega_p))"


def _corr_text(s: dict) -> str:
    return ", ".join(f"{k} {v:+.2f}" for k, v in s.items() if k != "rms" and v == v)


def prompt(summ: dict, resid: dict | None = None, base: list[str] | None = None, base_val: float = 0.0,
           elites: list[dict] | None = None, budget: str | None = None, gates: bool = False) -> str:
    """``summ``: correlations of the target; ``resid``: {"terms", "train", "corr"} of what the best pool leaves;
    ``base``: terms already in the model; ``elites``: [{"expr", "val", "size"}] of the search so far; ``budget``:
    the variance budget of the terms tried so far (``noise_score.budget_text``, design.md §62.19)."""
    lines = [
        "Task: propose the missing term of an atmospheric primitive-equation model.",
        "Target: temperature tendency dT/dt, units K/s, a correction the dynamical core lacks (it already has "
        "advection and adiabatic heating). The term lives on the A-cell scalars of the mesh.",
        "Variables: T (K), Ta = T minus its seasonal mean (K), q (kg/kg), omega_p = omega/p (1/s), D = horizontal "
        "divergence (1/s), Z = relative vorticity (1/s), Tz = dT/dln p (K, static stability), Tm = column mean of Ta "
        "(K), Pa = surface-pressure anomaly ln ps minus its seasonal mean, p (Pa), T0 = 273.15 K, p0 = 1e5 Pa, "
        "one = 1, c = free coefficient (any units), cz = free coefficient per model layer (a vertical profile).",
        "Operators: Add Sub Mul Div Neg Exp Log Tanh Sqrt Sq Lap (Laplacian on cells), Dl (d/dlongitude).",
        f"Residual the term must explain: rms {summ['rms']:.3g}; corr with {_corr_text(summ)}.",
    ]
    if gates:  # the regimes of design.md §62.21 as words the model can write
        lines.insert(4, "Gates: Gl = land fraction of the cell (0 to 1), Gt = 1 in the tropics and 0 outside. "
                        "Mul(Gl, x) is a term that acts over land only, Mul(Gt, x) in the tropics only.")
    if resid:
        lines.append(f"What the best terms so far ({', '.join(resid['terms'])}) leave unexplained "
                     f"({100 * (1 - resid['train']):.1f}% of the target) correlates with: {_corr_text(resid['corr'])}.")
    if base:
        lines.append("Already in the model (do not repeat): " + ", ".join(base) + f" (together {100 * base_val:.1f}% "
                     "explained). Propose an ADDITIONAL term for what they leave unexplained.")
    if elites:
        lines.append("Best so far (explained fraction on held-out days, size): " + "; ".join(
            f"{e['expr']} ({100 * e['val']:.1f}%, {e['size']})" for e in elites) + ". Propose a better or simpler term.")
    if budget:
        lines.append(budget)
    lines.append(f"Answer with the expression in nested call form only, e.g. {EXAMPLE}.\nAnswer: ")
    return "\n".join(lines)
