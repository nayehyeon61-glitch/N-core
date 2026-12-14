"""Scale-by-scale Lorenz energy cycle on the manifold (Saltzman 1957; Boer & Shepherd 1983; design.md §16).

Reads the npz of ``evaluate.py --spectra-out`` and plots, vertically integrated over the pressure levels:
(a) K(n) and A(n) of the models relative to ERA5 at one lead,
(b) baroclinic conversion C(n) = −Σ ω̂α̂ (A → K), mean over leads 1–10 days,
(c) APE flux Π_A(n) of the rotational advection (APE cascade from the zonal-mean n = 2 reservoir),
(d) the day-1 sources the model is missing (ERA5 − model increment projected on the state; B&S's α_n, β_n terms).

    python scripts/plot_energetics.py runs/turb/energetics_spectra.npz --models KEY=LABEL ... --out fig.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.manifold.spectra import ModalSpectrum  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
ERA = "#222222"
BANDS = ((1, 7), (8, 14), (15, 21))


def column_weights(levels_hpa: np.ndarray) -> np.ndarray:
    """Δp/g of each level (trapezoid between level midpoints, top at 0, bottom at 1000 hPa) in kg/m²."""
    p = np.asarray(levels_hpa, dtype=float) * 100
    edges = np.concatenate([[0.0], 0.5 * (p[1:] + p[:-1]), [p[-1]]])
    return np.diff(edges) / 9.80665


def summarize(d, models, wts):
    comps = list(d["components"])
    lead_d = d["lead_hours"] / 24
    out = {}
    for key in ["era5", *[m for m, _, _ in models]]:
        e = d[f"E_{key}"]
        vi = np.einsum("tcln,l->tcn", e, wts)  # vertical integral [lead, comp, n]
        row = {}
        for c in ("K", "A"):
            for t in (1, 5, 10):
                k = int(np.argmin(abs(lead_d - t)))
                row[f"{c}_day{t}"] = [float(vi[k, comps.index(c), a:b + 1].sum()) for a, b in BANDS]
        row["C_mean"] = [float(vi[1:, comps.index("C"), a:b + 1].mean(0).sum()) for a, b in BANDS]
        if f"R_{key}" in d:
            r = np.einsum("cln,l->cn", d[f"R_{key}"], wts)
            row["missing_dK_day1"] = [float(r[0, a:b + 1].sum()) for a, b in BANDS]
            row["missing_dA_day1"] = [float(r[1, a:b + 1].sum()) for a, b in BANDS]
        out[key] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spectra")
    ap.add_argument("--models", nargs="+", required=True, metavar="KEY=LABEL")
    ap.add_argument("--lead-days", type=float, default=5)
    ap.add_argument("--n-resolved", type=int, default=21)
    ap.add_argument("--out", default="docs/results/lorenz_cycle_spectra.png")
    ap.add_argument("--summary", default=None, help="write band sums (W/m², J/m²) as JSON")
    a = ap.parse_args()
    d = np.load(a.spectra)
    comps = list(d["components"])
    lead_d = d["lead_hours"] / 24
    n = d["degree"]
    sel = n >= 1
    wts = column_weights(d["levels"])
    models = [m.partition("=") for m in a.models]
    vi = {k[2:]: np.einsum("tcln,l->tcn", d[k], wts) for k in d.files if k.startswith("E_")}
    k0 = int(np.argmin(abs(lead_d - a.lead_days)))
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.4), layout="constrained")

    def shade(x):
        x.axvspan(a.n_resolved, n.max(), color="#efefef", zorder=0, lw=0)
        x.grid(alpha=0.25, which="both", lw=0.5)

    x = ax[0, 0]
    for c, (key, _, lab) in zip(COLORS, models):
        for comp, ls in (("K", "-"), ("A", "--")):
            ci = comps.index(comp)
            x.semilogx(n[sel], (vi[key][k0, ci] / vi["era5"][k0, ci])[sel], color=c, ls=ls, lw=1.5)
    x.axhline(1, color="#666666", lw=0.8)
    x.plot([], [], color="#666666", ls="-", label="kinetic K(n)")
    x.plot([], [], color="#666666", ls="--", label="available potential A(n)")
    x.legend(loc="lower left", fontsize=8, frameon=False)
    x.set_ylim(0, 1.4)
    x.set_title(f"(a) model / ERA5, column integral, day {lead_d[k0]:g}", fontsize=11, loc="left")
    x.set_xlabel("total wavenumber n")
    shade(x)

    x = ax[0, 1]
    ci = comps.index("C")
    x.semilogx(n[sel], vi["era5"][1:, ci].mean(0)[sel], color=ERA, lw=2.2, label="ERA5 (daily mean, kinematic ω)")
    for c, (key, _, lab) in zip(COLORS, models):
        x.semilogx(n[sel], vi[key][1:, ci].mean(0)[sel], color=c, lw=1.5, label=lab)
    x.axhline(0, color="#666666", lw=0.8)
    x.set_title(f"(b) baroclinic conversion C(n) = −Σω̂α̂, days 1–{lead_d[-1]:g}", fontsize=11, loc="left")
    x.set_xlabel("total wavenumber n")
    x.set_ylabel("W m⁻²")
    shade(x)

    x = ax[1, 0]
    ci = comps.index("M")
    x.semilogx(n[sel], ModalSpectrum.flux(vi["era5"][1:, ci].mean(0))[sel], color=ERA, lw=2.2)
    for c, (key, _, _) in zip(COLORS, models):
        x.semilogx(n[sel], ModalSpectrum.flux(vi[key][1:, ci].mean(0))[sel], color=c, lw=1.5)
    x.axhline(0, color="#666666", lw=0.8)
    x.set_title("(c) APE flux Π_A(n) of the rotational advection", fontsize=11, loc="left")
    x.set_xlabel("total wavenumber n")
    x.set_ylabel("W m⁻²;  > 0: to smaller scales")
    shade(x)

    x = ax[1, 1]
    for c, (key, _, _) in zip(COLORS, models):
        if f"R_{key}" not in d:
            continue
        r = np.einsum("cln,l->cn", d[f"R_{key}"], wts)
        x.semilogx(n[sel], r[1][sel], color=c, lw=1.5, ls="--")
        x.semilogx(n[sel], r[0][sel], color=c, lw=1.5)
    x.axhline(0, color="#666666", lw=0.8)
    x.plot([], [], color="#666666", ls="-", label="kinetic (2α_n K_n)")
    x.plot([], [], color="#666666", ls="--", label="available potential (2β_n A_n)")
    x.legend(loc="upper right", fontsize=8, frameon=False)
    x.set_title("(d) day-1 sources the model lacks (ERA5 − model)", fontsize=11, loc="left")
    x.set_xlabel("total wavenumber n")
    x.set_ylabel("W m⁻²;  > 0: missing source")
    shade(x)
    h, lab = ax[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)
    s = summarize(d, models, wts)
    for key, row in s.items():
        print(key, json.dumps({k: [round(v, 3) for v in vals] for k, vals in row.items()}))
    if a.summary:
        json.dump({"bands": BANDS, "units": "J/m² (K, A), W/m² (C, missing)", "bands_sum": s},
                  open(a.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
