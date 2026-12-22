"""Does what the Π law leaves of a day's error follow the forecast's own end state? (design.md §65.22 (11))

The residual of ``residual_memory.py collect --state`` is analysis − forecast at the end of the day, and the start state
of the next day is that analysis, so the forecast's own anomaly at the end of the day is known: analysis − residual.
Per degree n, with one matrix for all modes of the degree (the law's own family), the residual without its standing
part is regressed out of sample (alternating blocks of days) on

  memory                    yesterday's residual (27 × 27; what the warm start reads)
  arrival, own component    the forecast's end anomaly of the same component (one gain per component)
  arrival                   the forecast's end anomaly of all 27 components
  memory + state + arrival  with the start state's x′, ∂_λx′ as well

and, on all days, the forecast's end anomaly is compared with the analysis: the ratio of their amplitudes, their
correlation and the gain the residual asks of the forecast's own anomaly, per band and field. A negative gain where
the amplitude is right is no missing sink: the pattern is only partly right and the squared error prefers it weaker.

    python -I scripts/topo/arrival_gain.py --out runs/topo/memory_15 runs/topo/memory_16 runs/topo/memory_all
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import residual_memory as rm  # noqa: E402

ROOT = rm.ROOT


def load(outs, block):
    """The collections in the mode basis of the first one (the modes of a degree are a basis of a degenerate eigenspace
    and every process has its own): residual y, start regressors X [T, 2, P, M], the analysis at the end of the day."""
    zs = [np.load(os.path.join(o, "residual.npz"), allow_pickle=True) for o in outs]
    fwd = np.linalg.pinv(zs[0]["inv"].astype(np.float64))  # [V, M]
    y, X, end, days, blocks, inner = [], [], [], [], [], []
    for o, z in zip(outs, zs):
        to = z["inv"].astype(np.float64) @ fwd  # [M, M]: coefficients of this collection → those of the first
        x = np.load(os.path.join(o, "state_reg.npy")).astype(np.float64) @ to
        T = len(x)
        y.append(z["y"].astype(np.float64) @ to)
        X.append(x)
        end.append(np.concatenate([x[1:, 0], np.zeros_like(x[:1, 0])]))  # the start of day t + 1
        days += [dt.date.fromisoformat(str(d)) for d in z["dates"]]
        first = 2 * ((blocks[-1][-1] + 2) // 2) if blocks else 0
        blocks.append(first + np.arange(T) // block)
        inner.append((np.arange(T) % block >= 2) & (np.arange(T) < T - 1))
    return (np.concatenate(y), np.concatenate(X), np.concatenate(end), days, np.concatenate(blocks), np.concatenate(inner),
            zs[0]["deg"], json.loads(str(zs[0]["rows"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", nargs="+", default=[os.path.join(ROOT, "runs/topo/memory_all")], help="one or more collections")
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--result", default=None)
    a = ap.parse_args()
    yraw, Xraw, end, days, block, inner, deg, rows = load(a.out, a.block)
    T, P, M = yraw.shape
    doy = np.array([d.timetuple().tm_yday - 1 for d in days])
    Araw = (end - yraw) * (deg > 0)  # the forecast's own anomaly at the end of the day
    ysd, xsd = np.sqrt((yraw**2).mean((0, 2)))[:, None], np.sqrt((Xraw**2).mean((0, 3)))[None, :, :, None]
    y, X, A = yraw / ysd, Xraw / xsd, Araw / xsd[0, 0]
    S = rm.season(doy)
    names = ("standing", "memory", "arrival, own component", "arrival", "memory + arrival", "memory + state + arrival")
    err, tot = {k: np.zeros((P, M)) for k in names}, np.zeros((P, M))

    def fitpred(F, Y, Ft):
        G = F.T @ F
        return Ft @ np.linalg.solve(G + a.ridge * np.trace(G) / len(G) * np.eye(len(G)), F.T @ Y)

    for fold in (0, 1):
        fit, test = np.where((block % 2 == fold) & inner)[0], np.where((block % 2 != fold) & inner)[0]
        v = y - np.tensordot(S, rm.standing_fit(y, doy, np.where(block % 2 == fold)[0]), 1)
        tot += (y[test] ** 2).sum(0)
        err["standing"] += (v[test] ** 2).sum(0)
        for n in range(1, int(deg.max()) + 1):
            s = deg == n
            f = {"memory": lambda d: v[d - 1][:, :, s].transpose(0, 2, 1),  # [days, modes, P]
                 "arrival": lambda d: A[d][:, :, s].transpose(0, 2, 1),
                 "state": lambda d: X[d][:, :, :, s].transpose(0, 3, 1, 2).reshape(len(d), int(s.sum()), -1)}
            vf, vt = (v[d][:, :, s].transpose(0, 2, 1) for d in (fit, test))
            for name in names[1:]:
                if name == "arrival, own component":
                    af, at = f["arrival"](fit), f["arrival"](test)
                    pred = (af * vf).sum((0, 1)) / (af**2).sum((0, 1)) * at
                else:
                    F, Ft = (np.concatenate([f[w](d) for w in name.split(" + ")], 2) for d in (fit, test))
                    pred = fitpred(F.reshape(-1, F.shape[-1]), vf.reshape(-1, P), Ft)
                err[name][:, s] += ((vt - pred) ** 2).sum(0).T
    groups = {"all": list(range(P)), **{k: list(range(r0, r1)) for k, (r0, r1) in rows.items()}}
    out = {}
    print(f"share of a day's in-core residual variance removed out of sample, one matrix per degree ({T} days)")
    print("                 " + " | ".join(names))
    for g, comp in groups.items():
        for b, (lo, hi) in rm.BANDS.items():
            sel = (deg >= lo) & (deg <= hi)
            out[f"{g} {b}"] = {k: float(1 - err[k][comp][:, sel].sum() / tot[comp][:, sel].sum()) for k in names}
            print(f"  {g:5s} {b:7s} " + " | ".join(f"{out[f'{g} {b}'][k]:+.3f}" for k in names))
    vr = yraw - np.tensordot(S, rm.standing_fit(yraw, doy, np.arange(T)), 1)
    use = np.where(np.abs(end).sum((1, 2)) > 0)[0]  # not the last day of a collection
    print("the forecast at the end of the day against the analysis: amplitude ratio | correlation | gain the residual asks "
          "of the forecast's own anomaly (per day) | share of the residual that gain explains")
    for g, comp in list(groups.items())[1:]:
        for b, (lo, hi) in rm.BANDS.items():
            sel = (deg >= lo) & (deg <= hi)
            w = (1 / xsd[0, 0][comp] ** 2)[None]  # every component in its own units
            fc, an, r = (q[use][:, comp][:, :, sel] for q in (Araw, end, vr))
            ff, aa, fa, rf, rr = ((p * q * w).sum() for p, q in ((fc, fc), (an, an), (fc, an), (r, fc), (r, r)))
            out[f"end {g} {b}"] = {"amplitude": float(np.sqrt(ff / aa)), "correlation": float(fa / np.sqrt(ff * aa)),
                                   "gain": float(rf / ff), "share": float(rf**2 / (ff * rr))}
            print(f"  {g:5s} {b:7s} " + " | ".join(f"{x:+.3f}" for x in out[f"end {g} {b}"].values()))
    json.dump(out, open(a.result or os.path.join(a.out[0], "arrival_gain.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
