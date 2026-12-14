"""Kinetic-energy spectra and cascade fluxes in the mesh's Laplace–Beltrami eigenbasis (design.md §15).

(a) E(n) of ERA5 and the models at one level and lead, with an n⁻³ reference (2-D enstrophy cascade).
(b) E_model(n)/E_ERA5(n) at several leads: where each closure loses or piles up energy.
(c, d) energy and enstrophy fluxes Π_E(n), Π_Z(n) of −J(ψ, ζ), averaged over leads 1–10 days
    (Π < 0: to larger scales; Kraichnan–Batchelor: Π_E < 0 above the injection scale, Π_Z > 0 below it).

    python scripts/plot_spectra.py runs/turb/full_spectra.npz --level 250 \
        --models "core_sigma+nnmi+mass+v:drag=∇⁴ hyperdiffusion" ... --out docs/results/turbulence_spectra.png
"""
from __future__ import annotations

import argparse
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spectra")
    ap.add_argument("--level", type=int, default=250)
    ap.add_argument("--models", nargs="+", required=True, metavar="KEY=LABEL")
    ap.add_argument("--leads-days", type=float, nargs="*", default=[1, 3, 5, 10])
    ap.add_argument("--spectrum-lead-days", type=float, default=5)
    ap.add_argument("--n-resolved", type=int, default=21, help="shade n above this (beyond the data's resolution)")
    ap.add_argument("--out", default="docs/results/turbulence_spectra.png")
    a = ap.parse_args()
    d = np.load(a.spectra)
    lead_d = d["lead_hours"] / 24
    li = list(d["levels"]).index(a.level)
    n = d["degree"]
    sel = n >= 1
    models = [m.partition("=") for m in a.models]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.4), layout="constrained")
    k0 = int(np.argmin(abs(lead_d - a.spectrum_lead_days)))

    def shade(x):
        x.axvspan(a.n_resolved, n.max(), color="#efefef", zorder=0, lw=0)
        x.grid(alpha=0.25, which="both", lw=0.5)

    # (a) spectra
    era = d["E_era5"][k0, 0, li]
    x = ax[0, 0]
    x.loglog(n[sel], era[sel], color=ERA, lw=2.2, label="ERA5 (daily mean, 5.625°)")
    for c, (key, _, lab) in zip(COLORS, models):
        x.loglog(n[sel], d[f"E_{key}"][k0, 0, li][sel], color=c, lw=1.6, label=lab)
    x.loglog(n[sel], era[8] * (n[sel] / 8.0) ** -3.0, color="#9c9c9c", ls="--", lw=1, label="n⁻³ (enstrophy cascade)")
    x.set_ylim(era[sel].min() * 0.2, era[sel].max() * 2)
    x.set_title(f"(a) {a.level} hPa kinetic energy E(n), day {lead_d[k0]:g}", fontsize=11, loc="left")
    x.set_xlabel("total wavenumber n (Laplace–Beltrami degree)")
    x.set_ylabel("E(n)  (m² s⁻²)")
    shade(x)
    # (b) ratio to ERA5
    x = ax[0, 1]
    styles = ["-", "--", "-.", ":"]
    for c, (key, _, _) in zip(COLORS, models):
        for ls, ld in zip(styles, a.leads_days):
            k = int(np.argmin(abs(lead_d - ld)))
            x.semilogx(n[sel], (d[f"E_{key}"][k, 0, li] / d["E_era5"][k, 0, li])[sel], color=c, ls=ls, lw=1.4)
    x.axhline(1, color="#666666", lw=0.8)
    x.set_ylim(0, 1.3)
    x.set_title(f"(b) E_model / E_ERA5 at {a.level} hPa", fontsize=11, loc="left")
    x.set_xlabel("total wavenumber n")
    for ls, ld in zip(styles, a.leads_days):
        x.plot([], [], color="#666666", ls=ls, label=f"day {ld:g}")
    x.legend(loc="lower left", fontsize=8, frameon=False)
    shade(x)
    # (c, d) cascade fluxes, mean over leads 1..end
    for j, (comp, scale, unit, title) in enumerate([
        (2, 1e5, "10⁻⁵ m² s⁻³", "(c) energy flux Π_E(n)"),
        (3, 1e15, "10⁻¹⁵ s⁻³", "(d) enstrophy flux Π_Z(n)"),
    ]):
        x = ax[1, j]
        x.semilogx(n[sel], scale * ModalSpectrum.flux(d["E_era5"][1:, comp, li].mean(0))[sel], color=ERA, lw=2.2)
        for c, (key, _, _) in zip(COLORS, models):
            x.semilogx(n[sel], scale * ModalSpectrum.flux(d[f"E_{key}"][1:, comp, li].mean(0))[sel], color=c, lw=1.6)
        x.axhline(0, color="#666666", lw=0.8)
        x.set_title(f"{title} at {a.level} hPa, days 1–{lead_d[-1]:g}", fontsize=11, loc="left")
        x.set_xlabel("total wavenumber n")
        x.set_ylabel(f"Π  ({unit});  > 0: to smaller scales")
        shade(x)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
