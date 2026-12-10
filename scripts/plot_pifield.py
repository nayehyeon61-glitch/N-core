"""Figure of design.md §22: the Π field's law (what the past one-day residuals say) and its 2018 forecasts.

    python -I scripts/plot_pifield.py --fit docs/results/pifield/fit.json --result docs/results/pifield/eval_2018.json \
        --out docs/results/pifield/pi_field.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# categorical slots 1–4 in fixed order (as plot_structure.py, plot_ito.py): core, Π day form, Itô exchange, Π flow form
C_BASE, C_DAY, C_ITO, C_FLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BAND_RAMP = ["#b9c6d6", "#7890ad", "#3d5878"]  # one hue, light → dark: wavenumber bands in rising order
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
    ap.add_argument("--fit", default="docs/results/pifield/fit.json")
    ap.add_argument("--result", default="docs/results/pifield/eval_2018.json")
    ap.add_argument("--base", default="base")
    ap.add_argument("--ito", default="ito")
    ap.add_argument("--day", default="pi_day")
    ap.add_argument("--flow", default="pi_flow")
    ap.add_argument("--flow-label", default="core v5: dynamics + Π field")
    ap.add_argument("--clim", default="docs/results/pifield/clim_ref_2018.json",
                    help="reference scores of the climatology for the same dates (key = number of initial dates)")
    ap.add_argument("--out", default="docs/results/pifield/pi_field.png")
    a = ap.parse_args()
    fit = json.load(open(a.fit))
    res = json.load(open(a.result))
    clim = json.load(open(a.clim)).get(str(len(res["meta"]["dates"]))) if a.clim else None
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), dpi=150)

    # (a) the one-day kinetic-energy deficit of the core and what each part of the law supplies
    ax = axes[0, 0]
    parts = [("deficit", "deficit of\nthe core"), ("source", "source J"), ("state", "state part\nB x′"),
             ("spontaneous", "random\nforce y"), ("cross", "not\nrepresentable")]
    bands = ["n1-5", "n6-12", "n13-24"]
    wd = 0.26
    for j, b in enumerate(bands):
        v = [fit["kinetic_wm2"][b][k] for k, _ in parts]
        ax.bar(np.arange(len(parts)) + (j - 1) * wd, v, wd - 0.03, color=BAND_RAMP[j], label=f"wavenumbers {b[1:]}")
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(np.arange(len(parts)))
    ax.set_xticklabels([p[1] for p in parts], fontsize=8)
    ax.set_ylim(top=0.5)
    style(ax, "kinetic energy after one day: analysis − forecast (W/m²)", "")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=3)

    # (b) lifetime of the random force: its day-to-day correlation per degree
    ax = axes[0, 1]
    n = np.arange(1, fit["n_max"] + 1)
    ax.plot(n, fit["day"]["lag1"][1:], color=C_DAY, lw=2, label="day form")
    ax.plot(n, fit["flow"]["lag1"][1:], color=C_FLOW, lw=2, label="flow form")
    ax.axhline(0, color=TEXT2, lw=1, ls=":")
    style(ax, "random force: correlation between consecutive days", "total wavenumber n")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    # (c) what the state explains of the residual, test year, per band
    ax = axes[0, 2]
    ex = fit["operator_explained_test"]
    keys = {}
    for form in ("day", "flow"):
        ch = fit["chosen"][form]
        keys[form] = f"{form},rotation={int(ch['rotation'])},ridge={ch['ridge']}"
    bl = ["n1-5", "n6-12", "n13-24", "n25+"]
    for j, (form, col) in enumerate((("day", C_DAY), ("flow", C_FLOW))):
        for i, (g, hatch) in enumerate((("zeta", None), ("temp", "///"))):
            v = [100 * ex[keys[form]][g].get(b, 0.0) for b in bl]
            ax.bar(np.arange(len(bl)) + (2 * i + j - 1.5) * 0.2, v, 0.17, color=col, hatch=hatch, edgecolor="white",
                   label=f"{form} form, {'ζ' if g == 'zeta' else 'T'}")
    ax.set_xticks(np.arange(len(bl)))
    ax.set_xticklabels([b[1:] for b in bl], fontsize=8)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_ylim(0, 45)
    style(ax, "residual variance explained by the state, 2017 (%)", "total wavenumber band")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)

    D = res["meta"]["days"]
    days = np.arange(1, D + 1)
    rows = [(a.base, "deterministic core", C_BASE), (a.ito, "Itô exchange (§21)", C_ITO),
            (a.day, "Π field, day form", C_DAY), (a.flow, a.flow_label, C_FLOW)]
    rows = [r for r in rows if r[0] in res]

    ax = axes[1, 0]
    for k, lab, col in rows:
        ax.plot(days, res[k]["rmse_mean"]["z500"], color=col, lw=2,
                label=lab + (f": mean of {res[k]['members']}" if res[k]["members"] > 1 else ""))
    if clim:
        ax.plot(days, clim["z500"]["clim_rmse"], color=TEXT2, lw=1.2, ls=":", label="climatology")
    style(ax, "z500 RMSE (m²/s²)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[1, 1]
    for k, lab, col in rows:
        ax.plot(days, res[k]["crps"]["z500"], color=col, lw=2, label=lab + (" (= MAE)" if res[k]["members"] == 1 else ""))
    if clim:
        ax.plot(days, clim["z500"]["clim_ensemble_crps"], color=TEXT2, lw=1.2, ls=":",
                label="climatological ensemble (2015–17)")
    style(ax, "z500 CRPS (m²/s²), lower is better")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[1, 2]
    for k, lab, col in rows:
        ax.plot(days, res[k]["ke_ratio"]["500"]["n6-12"], color=col, lw=2, label=lab)
    ax.axhline(1.0, color=TEXT2, lw=1, ls=":")
    ax.set_ylim(0, 1.3)
    style(ax, "500 hPa kinetic energy / ERA5, wavenumbers 6–12")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
