"""Figure of design.md §21: the Itô energy exchange in the 2018 forecasts and its energy ledger.

    python -I scripts/plot_ito.py --result docs/results/ito/eval_2018.json --budget docs/results/ito/budget.json \
        --out docs/results/ito/ito_exchange.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1–4, fixed order (as plot_structure.py)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, xlabel="lead (days)"):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", default="docs/results/ito/eval_2018.json")
    ap.add_argument("--budget", default="docs/results/ito/budget.json")
    ap.add_argument("--base", default="base")
    ap.add_argument("--det", default="bs", help="the deterministic backscatter variant")
    ap.add_argument("--ito", default="ito")
    ap.add_argument("--out", default="docs/results/ito/ito_exchange.png")
    a = ap.parse_args()
    res = json.load(open(a.result))
    bud = json.load(open(a.budget))
    base, det, ito = res[a.base], res[a.det], res[a.ito]
    D = res["meta"]["days"]
    days = np.arange(1, D + 1)
    M = ito["members"]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), dpi=150)

    ax = axes[0, 0]
    ax.plot(days, base["rmse_member"]["z500"], color=SERIES[0], lw=2, label="deterministic core")
    ax.plot(days, det["rmse_member"]["z500"], color=SERIES[1], lw=2, label="same energy, no noise")
    ax.plot(days, ito["rmse_member"]["z500"], color=SERIES[2], lw=2, label="Itô exchange: one member")
    ax.plot(days, ito["rmse_mean"]["z500"], color=SERIES[3], lw=2, label=f"Itô exchange: mean of {M}")
    style(ax, "z500 RMSE (m²/s²)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[0, 1]
    ax.plot(days, base["crps"]["z500"], color=SERIES[0], lw=2, label="deterministic core (= MAE)")
    ax.plot(days, det["crps"]["z500"], color=SERIES[1], lw=2, label="same energy, no noise (= MAE)")
    ax.plot(days, ito["crps"]["z500"], color=SERIES[2], lw=2, label=f"Itô exchange, {M} members")
    style(ax, "z500 CRPS (m²/s²), lower is better")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[0, 2]
    corr = np.sqrt((M + 1) / M)
    ax.plot(days, ito["rmse_mean"]["z500"], color=SERIES[3], lw=2, label="error of the ensemble mean")
    ax.plot(days, corr * np.asarray(ito["spread"]["z500"]), color=SERIES[2], lw=2, label="spread × √((M+1)/M)")
    style(ax, "Itô exchange: spread and skill, z500 (m²/s²)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    for ax, band in zip(axes[1, :2], ("n6-12", "n13-24")):
        for i, (r, lab) in enumerate(((base, "deterministic core"), (det, "same energy, no noise"),
                                      (ito, "Itô exchange (members)"))):
            ax.plot(days, r["ke_ratio"]["500"][band], color=SERIES[i], lw=2, label=lab)
        ax.axhline(1.0, color=TEXT2, lw=1, ls=":")
        ax.set_ylim(0, 1.25)
        lo, hi = band[1:].split("-")
        style(ax, f"500 hPa kinetic energy / ERA5, wavenumbers {lo}–{hi}")
    axes[1, 0].legend(fontsize=8, frameon=False, loc="lower left")

    ax = axes[1, 2]
    rows = bud["era5"]["ito"][1:]
    d = [r["day"] for r in rows]
    plain = bud["era5"]["structure"][1:]
    ax.plot(d, [r["energy_Wm2"] for r in plain], color=SERIES[0], lw=2, label="resolved energy, no exchange")
    ax.plot(d, [r["energy_Wm2"] for r in rows], color=SERIES[2], lw=2, label="resolved energy, Itô exchange")
    ax.plot(d, [r["closed_Wm2"] for r in rows], color=SERIES[3], lw=2, label="resolved + reservoir")
    ax.axhline(0.0, color=TEXT2, lw=1, ls=":")
    style(ax, "adiabatic core from ERA5: energy change (W/m²)", "days")
    ax.legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.57))

    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
