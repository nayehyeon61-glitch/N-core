"""The error of day 1 + j, split exactly into what the world carried over from day 1 and what it added anew (design.md §65.22)

With x̂₁ the forecast of day 1, x₁ the analysis of that day and F one day of the world,

    e₁₊ⱼ = Fʲ(x̂₁) − x₁₊ⱼ = [Fʲ(x̂₁) − Fʲ(x₁)] + [Fʲ(x₁) − x₁₊ⱼ] = carried + fresh

``carried`` is the world's own propagation of its real day-1 error (a twin whose two start states differ by a real
error, not by a made-up perturbation), ``fresh`` is the j-day error from the analysis of day 1. The split needs the same
world started one day later (``--shift``: run on data whose day d is day d + 1, same start indices).

Per band: r of e₁ and of the three terms (all over the variances of the forecast and the analysis of day 1 + j, so the
squares add up: e² = carried² + fresh² + 2·carried·fresh), the growth of the carried error (|carried| / |e₁|, as a rate
per day) and the correlation of the carried with the fresh error. ``again`` is the correlation of the one-day errors of
the two consecutive start days in a fixed frame (e₁ with the fresh error of j = 1): the memory of the model error;
``far`` is the same for the next start day of the list (weeks apart): the part of it that is a standing error, not a
memory. An ensemble enters with the mean of its members (the split of the means is exact too; ``again`` of a mean of M
members is lowered by their sampling noise).

    python -I scripts/topo/error_split.py --base runs/topo/e12 --shift runs/topo/sh1 --variants pure law
    python -I scripts/topo/error_split.py --base runs/topo/e12cmap2 --shift runs/topo/sh1c --variants cmap2
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from balance import BANDS, Harmonics  # noqa: E402
from law_ablation import FIELDS, climatology, harmonics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--base", required=True, help="run of the worlds from the dates d")
    ap.add_argument("--shift", required=True, help="run of the same worlds from the dates d + 1 (data shifted by one day)")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--every", type=int, default=1, help="use every k-th start date of the two runs (to match a run on fewer dates)")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/error_split.json"))
    a = ap.parse_args()
    lat = np.load(os.path.join(a.data, "static.npz"))["lat"]
    H, clim = Harmonics(lat, 64), climatology(a.data)
    mean = np.stack([clim[f] for f in FIELDS], 1)  # [5, 2, lat, lon]
    era = np.stack([np.asarray(np.load(os.path.join(a.data, str(a.year), f"{v}.npy"), mmap_mode="r")[:, lev], dtype=np.float64)
                    for v, lev in FIELDS.values()], 1)  # [days, 2, lat, lon]
    first = dt.date(a.year, 1, 1)

    def coefficients(X, days):
        """X [..., 2, lat, lon] valid on the day indices ``days`` (same leading shape) → anomaly coefficients [..., 2, K]."""
        doy = np.asarray(days)
        return H(np.asarray(X, dtype=np.float64) - np.einsum("...k,kvhw->...vhw", harmonics(doy.ravel()).reshape(*doy.shape, -1), mean))

    def load(run, v):
        meta = json.load(open(os.path.join(run, "result.json")))["meta"]
        start = np.array([(dt.date.fromisoformat(d) - first).days for d in meta["dates"]])
        return np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")[:, :, :, :2].mean(1), start  # [S, L, 2, lat, lon]

    out = {"bands": list(BANDS), "fields": list(FIELDS), "worlds": {}}
    for v in a.variants:
        vb, _, vs = v.partition(":")  # base name[:shift name]
        B, s0 = load(a.base, vb)
        S, s1 = load(a.shift, vs or vb)
        assert (s0 == s1).all(), "the two runs must use the same start indices"
        J = min(S.shape[1], B.shape[1] - 1)
        keep = (s0 + 1 + J < len(era)) & (np.arange(len(s0)) % a.every == 0)
        B, S, s0 = B[keep], S[keep], s0[keep]
        res = {"dates": int(keep.sum()), "days": J}
        print(f"{v}: {res['dates']} dates | band: r of e1, its correlation with the one-day error of the next start day | then for "
              f"j = 1..{J}: r of e(1+j) = carried, fresh | growth of the carried error per day | correlation carried·fresh | shares "
              f"of e² (carried², fresh², cross)")
        e1 = coefficients(B[:, 0], s0 + 1) - coefficients(era[s0 + 1], s0 + 1)  # [S, 2, K]
        x1f, x1a = coefficients(B[:, 0], s0 + 1), coefficients(era[s0 + 1], s0 + 1)
        for fi, f in enumerate(FIELDS):
            for b, (lo, hi) in BANDS.items():
                m = (H.n >= lo) & (H.n <= hi)
                w = H.weight[m]
                dot = lambda p, q: float(((p[:, fi][:, m] * q[:, fi][:, m].conj()).real * w).sum())  # noqa: E731
                f1 = coefficients(S[:, 0], s0 + 2) - coefficients(era[s0 + 2], s0 + 2)  # the one-day error of the next start day
                row = {"r e1": float(np.sqrt(dot(e1, e1) / (dot(x1f, x1f) + dot(x1a, x1a)))),
                       "again": dot(e1, f1) / np.sqrt(dot(e1, e1) * dot(f1, f1)),
                       "far": dot(e1, np.roll(f1, -1, 0)) / np.sqrt(dot(e1, e1) * dot(f1, f1)), "by day": []}
                txt = f"  {f} {b:7s} e1 {row['r e1']:.3f} again {row['again']:+.2f} far {row['far']:+.2f}"
                for j in range(1, J + 1):
                    day = s0 + 1 + j
                    fc, sh, an = coefficients(B[:, j], day), coefficients(S[:, j - 1], day), coefficients(era[day], day)
                    e, car, fre = fc - an, fc - sh, sh - an
                    den = dot(fc, fc) + dot(an, an)
                    cc, ff, cf = dot(car, car), dot(fre, fre), dot(car, fre)
                    d = {"r e": float(np.sqrt(dot(e, e) / den)), "r carried": float(np.sqrt(cc / den)), "r fresh": float(np.sqrt(ff / den)),
                         "growth per day": float(np.log(np.sqrt(cc / dot(e1, e1))) / j), "correlation": cf / np.sqrt(cc * ff),
                         "shares": [cc / dot(e, e), ff / dot(e, e), 2 * cf / dot(e, e)]}
                    row["by day"].append(d)
                    txt += (f" | j={j}: {d['r e']:.3f} = {d['r carried']:.3f}, {d['r fresh']:.3f}; {d['growth per day']:+.2f}/d; "
                            f"c {d['correlation']:+.2f}; " + "/".join(f"{x:.2f}" for x in d["shares"]))
                res[f"{f} {b}"] = row
                print(txt, flush=True)
        out["worlds"][v] = res
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
