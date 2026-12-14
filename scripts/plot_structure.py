"""Figures of design.md §20: Casimir drift of the barotropic vorticity dynamics (su(N) vs DEC bracket) and the
production drift of mass and energy of the σ core per structural option.

    python -I scripts/plot_structure.py --casimir docs/results/structure/jacobi_casimir.json \
        --budget docs/results/structure/budget.json --out docs/results/structure/structure.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1–4, fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casimir", default="docs/results/structure/jacobi_casimir.json")
    ap.add_argument("--budget", default="docs/results/structure/budget.json")
    ap.add_argument("--out", default="docs/results/structure/structure.png")
    a = ap.parse_args()
    cas = json.load(open(a.casimir))
    bud = json.load(open(a.budget))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), dpi=150)
    # top: Casimirs C3, C4, C6 (relative drift, %) over 30 days
    names = {"zeitlin": "su(N), isospectral midpoint", "dec_mid": "DEC, implicit midpoint", "dec_rk4": "DEC, RK4"}
    for ax, key in zip(axes[0], ("C3", "C4", "C6")):
        for i, (m, lab) in enumerate(names.items()):
            d = cas[m]["drift"]
            ax.plot([r["t_days"] for r in d], [100 * r[key] for r in d], color=SERIES[i], lw=2, label=lab)
        style(ax, f"Casimir {key} = mean (ω/2Ω)^{key[1:]}: drift (%)")
        ax.set_xlabel("days", fontsize=8, color=TEXT2)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    # bottom: production float32 core, 10 days, no fixers: mass (relative), energy tendency (W/m²) for JW and ERA5
    cfg = ["v4", "coboundary", "structure", "structure_midpoint"]
    labels = ["v4 (assembled)", "coboundary ops", "+ mass flux", "+ midpoint"]
    for j, case in enumerate(("jw", "era5")):
        rows = bud[case]["production"]
        for i, c in enumerate(cfg):
            r = rows[c]
            axes[1, 0].plot([d + 1 for d in range(len(r))], [max(abs(x["mass"]), 1e-9) for x in r], color=SERIES[i], lw=2,
                            ls="-" if case == "era5" else ":", label=f"{labels[i]}" if case == "era5" else None)
            axes[1, 1].plot([d + 1 for d in range(len(r))], [x["energy_Wm2"] for x in r], color=SERIES[i], lw=2,
                            ls="-" if case == "era5" else ":")
    axes[1, 0].set_yscale("log")
    style(axes[1, 0], "|mass change| (relative, floor 1e-9), no fixer")
    style(axes[1, 1], "mean energy tendency (W/m²)")
    axes[1, 1].set_yscale("symlog", linthresh=0.1)
    for ax in axes[1, :2]:
        ax.set_xlabel("days (solid ERA5, dotted JW2006)", fontsize=8, color=TEXT2)
    axes[1, 0].legend(fontsize=8, frameon=False)
    # bottom right: Jacobi defect of the two brackets
    jd = cas["jacobi_defect"]
    ax = axes[1, 2]
    vals = [jd["dec"], jd["zeitlin"]]
    ax.bar([0, 1], vals, color=[SERIES[1], SERIES[0]], width=0.5)
    ax.set_yscale("log")
    ax.set_xticks([0, 1], ["DEC bracket", "su(N) commutator"])
    for x, v in zip([0, 1], vals):
        ax.text(x, v * 1.6, f"{v:.1e}", ha="center", fontsize=8, color=TEXT)
    style(ax, "Jacobi identity defect (relative)")
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
