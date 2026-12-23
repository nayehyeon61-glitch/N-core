"""The state tie of the small scales (design.md §65.26): the linear skeleton of the inference channel.

What a random force stands for is the one-day residual δ = truth − forecast f of the law's world. Per row and degree
the two are not independent: the forecast's small scales are only partly those of the truth (correlation ρ_tf,
amplitude a), so

    truth | forecast  =  (1 − β) f + innovation,      β = −cov(δ, f) / var f,   var innovation = (1 − ρ²) var δ,

with ρ = corr(δ, f). β > 0 wherever the forecast holds more of a scale than its skill there carries (a > ρ_tf): the
day takes that share of the forecast's own structure back, and creates the rest anew. A random force drawn without
regard to the state leaves the structure whole and adds var δ: the members' small scales then hold var f + var δ
instead of var f + var δ + 2 cov(δ, f) = var truth.

``fit`` measures β and ρ on the collections of residuals (scripts/topo/residual_memory.py collect --state; the
standing part of the residual, mean and annual cycle of every vertex, is the source's and is taken out first) and
writes the tables ``PiField(tie=...)`` reads: ``rate`` = −ln(1 − β) per day and ``left`` = √(1 − ρ²), per row and
degree label. Only annihilation is kept (β ≥ 0): where the regression asks for more of the forecast's own structure
(β < 0, by a few percent in the temperature of degree 13–20) the tie is left out.

``--base``: a Picard step. The rate acts on the member's structure all day long, but the core makes the small
scales anew within hours, so a rate of −ln(1 − β) per day takes much less than β of what stands at the end of the
day (measured: a third of it at degree 23–30, a tenth beyond the data's grid). If the structure of a scale relaxes
as dx/dt = −x/τ + g − κx, its amplitude is 1/(1 + κτ) of the untied one, and the slope β′ that the world with the
rate κ still shows gives the rate that leaves none: κ · β / (β − β′). Give the tables that world ran with as
``--base`` and its own collection; the factor is bounded (``--max-factor``) and so is the rate (``--rate-cap``, per
day: the forcing is explicit, so the rate times the sub-step must stay well below 1).

``level`` writes what a gate of the tie reads (``PiField(tie={"gate": ...})``, §65.26 (7)): the atmosphere's own
level of every scale, the truth's anomaly squared and summed over the modes of a degree label, per row, with its
annual cycle. It also prints how far a day's level of a band strays from that cycle (the spread of the logarithm):
the yardstick for where a gate may open.

    python -I scripts/topo/state_tie.py fit --out runs/topo/memory_all/state_tie.pt
    python -I scripts/topo/state_tie.py fit --collections runs/topo/memory_tie --base runs/topo/memory_all/state_tie.pt \
        --out runs/topo/memory_all/state_tie2.pt
    python -I scripts/topo/state_tie.py level --out runs/topo/memory_all/tie_level.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pair_target as pt  # noqa: E402

ROOT = pt.ROOT
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-25": (21, 25), "n26-30": (26, 30)}


def tie_of(cov: torch.Tensor, var_f: torch.Tensor, var_d: torch.Tensor, cap: float = 0.95):
    """(β, ρ, rate, left) of the regression of the residual on the forecast, from their second moments: β clipped to
    [0, cap] (annihilation only), rate = −ln(1 − β), left = √(1 − ρ²) where β > 0 and 1 elsewhere."""
    tiny = 1e-300
    beta = (-cov / var_f.clamp_min(tiny)).clamp(0.0, cap)
    corr = cov / (var_f * var_d).sqrt().clamp_min(tiny)
    rate = -torch.log1p(-beta)
    left = torch.where(beta > 0, (1 - corr.square()).clamp_min(0).sqrt(), torch.ones_like(corr))
    return beta, corr, rate, left


def moments(a, collections):
    """Per collection: the sums over days and modes of f δ, f², δ² and (f + δ)², by board row and degree label."""
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    R, N = len(pc.row_idx), int(deg.max()) + 1
    b = argparse.Namespace(**{**vars(a), "collections": collections})
    stand = pt.standing(b, R)
    out, days = [], []
    for c in collections:
        S = torch.zeros(4, R, N, dtype=torch.float64)
        n = 0
        for ii, cx, dl, _ in pt.batches(b, c, pc, stand, a.every):
            f, d = cx[:, :R].double(), dl.double() @ pc.fwd
            for k, v in enumerate((f * d, f * f, d * d, (f + d) ** 2)):
                S[k].index_add_(1, deg, v.sum(0))
            n += len(ii)
        out.append(S)
        days.append(n)
    return torch.stack(out), days, [int(i) for i in pc.row_idx], deg


def fit(a):
    torch.set_num_threads(a.threads)
    S, days, rows, deg = moments(a, a.collections)
    tot = S.sum(0)
    beta, corr, rate, left = tie_of(tot[0], tot[1], tot[2], a.cap)
    each = torch.stack([tie_of(s[0], s[1], s[2], a.cap)[0] for s in S])  # β of every collection by itself
    tables = torch.load(os.path.join(ROOT, a.tables_pi), map_location="cpu", weights_only=False)
    P, N = int(tables["xbar"].shape[1]), int(tables["n_max"]) + 1
    if N != rate.shape[1]:
        raise SystemExit(f"the Π tables hold {N} degree labels, the board {rate.shape[1]}")
    full = lambda x, fill: torch.full((P, N), fill, dtype=torch.float64).index_copy_(0, torch.as_tensor(rows), x)  # noqa: E731
    out = {"rate": full(rate, 0.0), "left": full(left, 1.0), "beta": full(beta, 0.0), "corr": full(corr, 0.0),
           "var_f": full(tot[1] / tot[3], float("nan")), "var_d": full(tot[2] / tot[3], float("nan")),
           "beta_each": torch.stack([full(e, 0.0) for e in each]), "n_min": a.n_min, "rows": rows,
           "collections": list(a.collections), "days": days, "every": a.every, "cap": a.cap}
    if a.base:  # a Picard step: this collection is of the world that already runs with ``base``
        base = torch.load(os.path.join(ROOT, a.base), map_location="cpu", weights_only=False)
        b0 = base["beta"]  # what the regression asked for without a tie
        rest = full(-tot[0] / tot[1].clamp_min(1e-300), 0.0)  # the slope that is left (negative: too much was taken)
        factor = torch.where(b0 > a.floor, b0 / (b0 - rest).clamp_min(b0 / a.max_factor), torch.ones_like(b0))
        factor = factor.clamp(1.0 / a.max_factor, a.max_factor)
        out.update(rate=(base["rate"] * factor).clamp_max(a.rate_cap), left=base["left"], beta=b0, corr=base["corr"],
                   beta_left=rest, factor=factor, base=a.base, rate_cap=a.rate_cap, max_factor=a.max_factor)
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    torch.save(out, os.path.join(ROOT, a.out))

    L = len(rows) // 2
    groups = {"zeta top": slice(0, 3), "zeta troposphere": slice(3, 10), "zeta near ground": slice(10, L),
              "T top": slice(L, L + 3), "T troposphere": slice(L + 3, L + 10), "T near ground": slice(L + 10, 2 * L)}
    summary = {}
    print(f"{sum(days)} days of {len(days)} collections" + (f"; added to {a.base}" if a.base else ""))
    print(f"{'':18s}{'band':8s}  var f   var δ   ρ(δ,f)    β    by collection          left   var f+δ untied")
    for name, sl in groups.items():
        for band, (lo, hi) in BANDS.items():
            s = tot[:, sl, lo:hi + 1].sum((1, 2))
            b, r, _, lf = tie_of(s[0], s[1], s[2], a.cap)
            be = [float(tie_of(x[0, sl, lo:hi + 1].sum(), x[1, sl, lo:hi + 1].sum(), x[2, sl, lo:hi + 1].sum(), a.cap)[0])
                  for x in S]
            row = {"var_f": float(s[1] / s[3]), "var_d": float(s[2] / s[3]), "corr": float(r), "beta": float(b),
                   "beta_each": be, "left": float(lf), "untied": float((s[1] + s[2]) / s[3])}
            line = (f"{name:18s}{band:8s} {row['var_f']:6.2f}  {row['var_d']:6.2f}  {row['corr']:+6.2f}  {row['beta']:5.2f}   "
                    + " ".join(f"{x:5.2f}" for x in be) + f"   {row['left']:5.2f}   {row['untied']:6.2f}")
            if a.base:  # the rate per day before and after the step: means over the rows and labels of the group
                pr = torch.as_tensor(rows)[sl]
                r0, r1 = (float(t["rate"][pr][:, lo:hi + 1].mean()) for t in (base, out))
                row.update(rate_base=r0, rate=r1)
                line += f"   rate/day {r0:5.2f} -> {r1:5.2f}"
            summary[f"{name} {band}"] = row
            print(line)
    json.dump({"collections": list(a.collections), "days": days, "n_min": a.n_min, "groups": summary},
              open(os.path.splitext(os.path.join(ROOT, a.out))[0] + ".json", "w"), indent=1)


def level(a):
    torch.set_num_threads(a.threads)
    g, pc = pt.board(a)
    deg = torch.as_tensor(g["deg"]).long()
    N = int(deg.max()) + 1
    E, basis, year = [], [], []
    for k, c in enumerate(a.collections):
        _, X, inv_c, days, ok = pt.collection(c)
        _, b = pt.season(days)
        for i0 in range(0, len(ok), a.days):
            ii = ok[i0:i0 + a.days]
            tr = torch.as_tensor(np.asarray(X[ii + 1, 0], dtype=np.float64) @ inv_c) @ pc.fwd  # the truth [B, P, M]
            E.append(torch.zeros(len(ii), tr.shape[1], N, dtype=torch.float64).index_add_(2, deg, tr * tr))
            basis.append(torch.as_tensor(b[ii]))
            year.append(torch.full((len(ii),), k))
    E, basis, year = torch.cat(E), torch.cat(basis), torch.cat(year)  # [T, P, N], [T, 3]
    coef = torch.linalg.lstsq(basis, E.flatten(1)).solution.view(3, *E.shape[1:])  # mean, cos, sin of the year
    rows = [int(i) for i in pc.row_idx]
    bands = [tuple(b) for b in a.bands]
    out = {"level": coef, "rows": rows, "bands": bands, "collections": list(a.collections), "days": int(len(E))}
    fitted = torch.einsum("ts,spn->tpn", basis, coef)
    sd, each = [], []
    for lo, hi in bands:
        u = torch.log(E[:, :, lo:hi + 1].sum(-1) / fitted[:, :, lo:hi + 1].sum(-1).clamp_min(1e-300))  # [T, P]
        sd.append(u.std(0))
        each.append(torch.stack([u[year == k].mean(0) for k in range(len(a.collections))]))
    out["sd_log"] = torch.stack(sd)  # [bands, P]
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    torch.save(out, os.path.join(ROOT, a.out))
    L = len(rows) // 2
    groups = {"zeta top": slice(0, 3), "zeta troposphere": slice(3, 10), "zeta near ground": slice(10, L),
              "T top": slice(L, L + 3), "T troposphere": slice(L + 3, L + 10), "T near ground": slice(L + 10, 2 * L)}
    print(f"{len(E)} days of {len(a.collections)} collections; a day's level of a band against the annual cycle: "
          "spread of the logarithm | size of the annual cycle / mean | mean of the logarithm by collection")
    for name, sl in groups.items():
        pr = torch.as_tensor(rows)[sl]
        for j, (lo, hi) in enumerate(bands):
            c = coef[:, pr, lo:hi + 1].sum(-1)  # [3, rows]
            print(f"{name:18s}n{lo}-{hi:<4d} {float(out['sd_log'][j][pr].mean()):.3f} | "
                  f"{float((c[1:].square().sum(0).sqrt() / c[0]).mean()):.3f} | "
                  + " ".join(f"{float(e[pr].mean()):+.3f}" for e in each[j]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "level"])
    ap.add_argument("--bands", type=json.loads, default=[[6, 12], [13, 20], [21, 25], [26, 30]],
                    help="level: the bands of degree labels whose day-to-day spread is printed and stored")
    ap.add_argument("--out", default="runs/topo/memory_all/state_tie.pt")
    ap.add_argument("--collections", nargs="+", default=pt.COLLECTIONS)
    ap.add_argument("--geo", default="runs/topo/turnover/geo.npz")
    ap.add_argument("--tables", default="runs/topo/memory_all/ph_level.pt", help="the board's reference (its rows)")
    ap.add_argument("--tables-pi", default="runs/topo/memory_all/pi_cmap2JMq.pt", help="the Π tables (rows, labels)")
    ap.add_argument("--base", default=None, help="the tie the collections' world already ran with (Picard step)")
    ap.add_argument("--max-factor", type=float, default=8.0, help="--base: the largest change of a rate in one step")
    ap.add_argument("--rate-cap", type=float, default=6.0, help="--base: the largest rate per day")
    ap.add_argument("--floor", type=float, default=0.02, help="--base: below this β the rate is left as it is")
    ap.add_argument("--n-min", type=int, default=13, help="the first degree label the tie acts on")
    ap.add_argument("--cap", type=float, default=0.95, help="the largest β")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--days", type=int, default=16, help="days per batch")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    {"fit": fit, "level": level}[a.cmd](a)


if __name__ == "__main__":
    main()
