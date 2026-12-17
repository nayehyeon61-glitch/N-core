"""The core's one-day transfer of the Π forcing in the zonal group SO(2) × Z₂ (design.md §58).

Under the symmetry the rotating sphere really has (rotations about the axis, the equatorial reflection), not the
full SO(3) that the per-degree transfer of ``dt_invert.py`` assumed, the linear one-day response to a forcing is one
complex number per true harmonic Y_nm (and row): g_nm = Σ R P̄ / Σ |P|². Its modulus is what the core keeps (damping,
adjustment), its phase how far the forced pattern moved within the day (arg > 0: west, arg < 0: east, since
e^{−imα} moves a field east by α): for a free Rossby–Haurwitz
wave the Duhamel factor of a constant forcing is (e^{iωT} − 1)/(iωT), modulus sinc(ωT/2), phase ωT/2.

Reads the sums of ``dt_transfer.py --ynm`` (split in even and odd batches), fits g on one half and scores the inverse
h = 1/g (modulus of g clipped from below at --s-min, shrunk towards the per-degree mean) on the other, assuming the
response stays linear (realised′ = h R): explained D before and after, by band and field. Writes {"nm", "h"} for
``pi_field.transfer`` (fitted on both halves).

    python -I scripts/ftc/dt_so2.py --sums DIR/sums.pt --out H.pt [--s-min 0.4 --n-min 1 --shrink 0.2 --phase-only]
"""
from __future__ import annotations

import argparse
import json
import math

import torch

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
ROWS = {"zeta": slice(0, 13), "temp": slice(13, 26), "lnps": slice(26, 27)}


def fit_h(RP, PP, nm, s_min, n_min, shrink, phase_only, isotropic=False):
    n = nm[:, 0]
    N = int(n.max()) + 1
    num_n = torch.zeros(N, RP.shape[1], dtype=RP.dtype).index_add_(0, n, RP)
    den_n = torch.zeros(N, PP.shape[1], dtype=PP.dtype).index_add_(0, n, PP)
    g_n = (num_n / den_n.clamp_min(1e-300))[n]  # the per-degree (SO(3)) complex mean
    if isotropic:
        g = g_n.real.to(RP.dtype)
    else:
        lam = shrink * PP.mean(0, keepdim=True)
        g = (RP + lam * g_n) / (PP + lam)
    mod = g.abs().clamp_min(s_min)
    h = torch.polar(1 / mod if not phase_only else torch.ones_like(mod), -torch.angle(g))
    h[n < n_min] = 1
    return h, g


def score(acc, h, g, half):
    """Explained D on ``half`` before and after the inverse, with the response kept linear in the forcing only:
    R′ = R + (h − 1) g P (the part of R the forcing does not explain linearly is not amplified)."""
    out = {}
    nm = acc["nm"]
    for f, r in ROWS.items():
        for b, (lo, hi) in BANDS.items():
            k = (nm[:, 0] >= lo) & (nm[:, 0] <= hi)
            w = torch.where(nm[k, 1] > 0, 2.0, 1.0)[:, None]  # ±m
            DD, RR, PP = (acc[x][half][k][:, r] for x in ("yDD", "yRR", "yPP"))
            DR, DP, RP = (acc[x][half][k][:, r] for x in ("yDR", "yDP", "yRP"))
            dlt = (h[k][:, r] - 1) * g[k][:, r]
            LL = DD - 2 * DR.real + RR  # |D − R|²
            e0 = 1 - (w * LL).sum() / (w * DD).sum()
            e1 = 1 - (w * (LL - 2 * (dlt.conj() * (DP - RP)).real + dlt.abs() ** 2 * PP)).sum() / (w * DD).sum()
            out[f"{f} {b}"] = f"{float(e0):.3f}→{float(e1):.3f}"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sums", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--s-min", type=float, default=0.4)
    p.add_argument("--n-min", type=int, default=1)
    p.add_argument("--shrink", type=float, default=0.2)
    p.add_argument("--phase-only", action="store_true")
    p.add_argument("--report", default=None)
    a = p.parse_args()
    acc = torch.load(a.sums, weights_only=False)["acc"]
    nm = acc["nm"]
    rep = {}
    for name, iso, ph in (("SO(3) per degree, real", True, False), ("SO(2) per (n, m), complex", False, False),
                          ("SO(2) phase only", False, True)):
        res = {}
        for fit_half, test_half in ((0, 1), (1, 0)):
            h, g = fit_h(acc["yRP"][fit_half], acc["yPP"][fit_half], nm, a.s_min, a.n_min, a.shrink, ph, iso)
            res[f"fit {fit_half} test {test_half}"] = score(acc, h, g, test_half)
        rep[name] = res
    # the phase of g against the free Rossby–Haurwitz Duhamel phase (resting atmosphere), for the record
    h, g = fit_h(acc["yRP"].sum(0), acc["yPP"].sum(0), nm, a.s_min, a.n_min, a.shrink, a.phase_only)
    Om, T = 7.292e-5, 86400.0
    phase = {}
    for n_, m_ in ((2, 1), (3, 1), (3, 2), (4, 1), (5, 3), (6, 3), (8, 4), (10, 5), (12, 6), (16, 8), (20, 10)):
        k = int(((nm[:, 0] == n_) & (nm[:, 1] == m_)).nonzero()[0])
        om = -2 * Om * m_ / (n_ * (n_ + 1))  # c(t) = c₀ e^{−iωt}: Duhamel phase −ωT/2 (> 0: westward)
        phase[f"n{n_} m{m_}"] = {"zeta arg (deg)": round(math.degrees(float(torch.angle(g[k, ROWS['zeta']].mean()))), 1),
                                 "zeta |g|": round(float(g[k, ROWS["zeta"]].abs().mean()), 2),
                                 "T arg (deg)": round(math.degrees(float(torch.angle(g[k, ROWS['temp']].mean()))), 1),
                                 "resting RH phase −ωT/2 (deg, + = west)": round(math.degrees(-om * T / 2), 1),
                                 "RH sinc": round(abs(math.sin(om * T / 2) / (om * T / 2)), 2)}
    rep["phase of g vs Rossby–Haurwitz"] = phase
    if a.out:
        torch.save({"nm": nm, "h": h, "s_min": a.s_min, "n_min": a.n_min, "shrink": a.shrink,
                    "phase_only": a.phase_only, "sums": a.sums}, a.out)
    for name in list(rep)[:3]:
        print(name)
        for split, v in rep[name].items():
            print("  " + split + ": " + "  ".join(f"{k} {x}" for k, x in v.items()))
    print("phase of g vs Rossby–Haurwitz")
    for k, v in rep["phase of g vs Rossby–Haurwitz"].items():
        print("  " + k + " " + json.dumps(v, ensure_ascii=False))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
