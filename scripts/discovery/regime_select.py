"""Through the core: what the regimes' offsets, the plain terms and the gated terms explain (design.md §62.21).

``eq_select.py`` run on a pool that holds static offsets (Gl, Gt, Mul(Gl, Gt)), plain terms and gated terms leaves
OUT/responses.pt: the one-day residual of the world and the response of the day to every term (its Duhamel integral
along the core's flow), per vertical group. This script repeats the forward selection of ``eq_select.py`` on that file
inside nested sets of candidates,

    plain            the terms without a gate                       (the equation as it was)
    plain + offsets  and a constant heating per regime and vertical group
    all              and the gated terms                            (experts: a term acts in one regime)

and prints the held-out share of the residual energy each explains with K terms, with the difference between the sets
bootstrapped over the held-out days. Only terms and signs the stability screen of ``eq_select.py`` admitted are used.

    python -I scripts/discovery/regime_select.py --run runs/eqipinn/selectg --k 4 6 8 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ncore.discovery import grammar as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="the output directory of eq_select.py (responses.pt, select.json)")
ap.add_argument("--k", type=int, nargs="+", default=[4, 6, 8, 10])
ap.add_argument("--ridge", type=float, default=1e-3)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()

D = torch.load(os.path.join(a.run, "responses.pt"), weights_only=False)
S = json.load(open(os.path.join(a.run, "select.json")))
bodies, cols = D["bodies"], [tuple(c) for c in D["cols"]]
Ef, Rf, Ev, Rv = (D[k].double() for k in ("Ef", "Rf", "Ev", "Rv"))  # [N, D], [N, D, C]
sign = {b: S["stability"][b]["sign"] for b in bodies}


def kind(b: str) -> str:
    toks = G.from_text(b)
    if all(t in G.GATES or t == "Mul" for t in toks):
        return "offset"
    return "gated" if any(t in G.GATES for t in toks) else "plain"


terms = sorted({k for k, _ in cols})
A = torch.einsum("ndc,nde->ce", Rf, Rf)
b = torch.einsum("ndc,nd->c", Rf, Ef)
e2v = Ev.square().sum(1)  # [Nv]: per held-out day
Nv = Ev.shape[0]


def columns(sel: list[int]) -> list[int]:
    return [j for j, (k, _) in enumerate(cols) if k in sel]


def solve(idx: list[int]) -> torch.Tensor:
    Ai = A[idx][:, idx]
    return torch.linalg.solve(Ai + a.ridge * Ai.diagonal().mean() * torch.eye(len(idx), dtype=A.dtype), b[idx])


def admissible(idx: list[int], c: torch.Tensor) -> bool:
    return all(sign[bodies[cols[j][0]]] * float(cj) >= 0 for j, cj in zip(idx, c))


def held_out(sel: list[int]) -> torch.Tensor:
    """[Nv]: the residual energy of every held-out day the terms ``sel`` explain (coefficients of the fit days)."""
    if not sel:
        return torch.zeros(Nv, dtype=torch.float64)
    idx = columns(sel)
    return e2v - (Ev - Rv[..., idx] @ solve(idx)).square().sum(1)


def forward(cand: list[int], k: int, start: list[int] | None = None) -> list[int]:
    """Forward selection as in eq_select.py (the fit's explained share, admissible signs only)."""
    sel = list(start or [])
    e2f = float(Ef.square().sum())
    for _ in range(k):
        best = None
        for t in cand:
            if t in sel:
                continue
            idx = columns([*sel, t])
            c = solve(idx)
            if not admissible(idx, c):
                continue
            f = 1 - float((Ef - Rf[..., idx] @ c).square().sum()) / e2f
            if best is None or f > best[0]:
                best = (f, t)
        if best is None:
            break
        sel.append(best[1])
    return sel


gen = torch.Generator().manual_seed(a.seed)
bi = torch.randint(0, Nv, (a.boot, Nv), generator=gen)
tot = float(e2v.sum())


def share(x: torch.Tensor) -> list[float]:
    """The share (%) of the held-out residual energy and its 95 % interval over the held-out days."""
    bs = x[bi].sum(1) / e2v[bi].sum(1)
    return [round(100 * float(x.sum()) / tot, 2), round(100 * float(bs.quantile(0.025)), 2),
            round(100 * float(bs.quantile(0.975)), 2)]


def diff(x: torch.Tensor, y: torch.Tensor) -> list[float]:
    bs = (x - y)[bi].sum(1) / e2v[bi].sum(1)
    return [round(100 * float((x - y).sum()) / tot, 2), round(100 * float(bs.quantile(0.025)), 2),
            round(100 * float(bs.quantile(0.975)), 2)]


live = [t for t in terms if sign[bodies[t]] is not None]
plain = [t for t in live if kind(bodies[t]) == "plain"]
offs = [t for t in live if kind(bodies[t]) == "offset"]
gated = [t for t in live if kind(bodies[t]) == "gated"]
print(f"{len(live)} admissible terms of {len(bodies)}: {len(plain)} plain, {len(offs)} offsets, {len(gated)} gated; "
      f"{len({g for _, g in cols})} vertical group(s); {Nv} held-out days")
left = [bodies[t] for t in range(len(bodies)) if t not in live]
if left:
    print(f"not integrable (left out by the stability screen): {left}")
x_off = held_out(offs)
print(f"the offsets alone: {share(x_off)[0]:.2f} % {share(x_off)[1:]}")
rows = []
print(f"{'K':>2s} {'plain':>7s} {'plain + offsets':>16s} {'all':>7s}   {'offsets add [95 %]':>24s} {'gated terms add [95 %]':>26s}   chosen from all")
for k in a.k:
    s_plain = forward(plain, k)
    s_po = forward(plain, k, start=offs)
    s_all = forward(plain + gated, k, start=offs)
    xp, xo, xa = held_out(s_plain), held_out(s_po), held_out(s_all)
    r = {"k": k, "plain": share(xp), "plain+offsets": share(xo), "all": share(xa), "offsets_add": diff(xo, xp),
         "gated_add": diff(xa, xo), "terms_plain": [bodies[t] for t in s_plain],
         "terms_all": [bodies[t] for t in s_all if t not in offs]}
    rows.append(r)
    print(f"{k:2d} {r['plain'][0]:7.2f} {r['plain+offsets'][0]:16.2f} {r['all'][0]:7.2f}   "
          f"{r['offsets_add'][0]:+7.2f} [{r['offsets_add'][1]:+.2f}, {r['offsets_add'][2]:+.2f}]   "
          f"{r['gated_add'][0]:+7.2f} [{r['gated_add'][1]:+.2f}, {r['gated_add'][2]:+.2f}]   "
          + ", ".join(r["terms_all"]))
if a.out:
    json.dump({"run": a.run, "offsets": [bodies[t] for t in offs], "offsets_alone": share(x_off), "rows": rows,
               "left_out": left}, open(a.out, "w"), indent=1)
