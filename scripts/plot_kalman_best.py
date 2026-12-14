"""Figure of the best-worlds Kalman graph (design.md §22.11) from scripts/kalman_graph_best.py's json.

    python scripts/plot_kalman_best.py docs/results/kalman_graph_v3/kalman_graph_2018.json out.png \
        --worlds v4pi core6 clim --sets prev all --weights all
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# fixed categorical order (same hues as the other N-core figures); grey = climatology / reference
ORDER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#d94c8a", "#5b6b7f"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
LABELS = {"v3": "hybrid v3", "v4": "hybrid v4", "v4pi": "hybrid v4 + Π (4-member mean)",
          "core5": "core v5 (4-member mean)", "core6": "core v6 (4-member mean)", "core2": "E2 core",
          "dw": "dW mean", "clim": "climatology"}


def style(ax, title, xlabel="lead (days)", ylabel=""):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    ax.set_ylabel(ylabel, fontsize=8, color=TEXT2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("out")
    ap.add_argument("--worlds", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="first = the reference (previous graph)")
    ap.add_argument("--weights", default=None, help="set whose large-scale z500 weights are drawn")
    ap.add_argument("--set-labels", nargs="*", default=None)
    a = ap.parse_args()
    r = json.load(open(a.json))
    days = np.arange(1, len(r["lead_hours"]) + 1)
    slab = dict(zip(a.sets, a.set_labels)) if a.set_labels else {s: f"Kalman graph: {s}" for s in a.sets}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    k = 0
    for n in a.worlds:
        if n == "clim":
            ax.plot(days, r["rmse"][n]["z500"], color=REF, lw=1.2, ls=":", label=LABELS.get(n, n))
            continue
        ax.plot(days, r["rmse"][n]["z500"], color=ORDER[k], lw=1.5, ls="--", label=LABELS.get(n, n))
        k += 1
    for j, s in enumerate(a.sets):
        col = TEXT2 if j == 0 else ORDER[k + j - 1]
        ax.plot(days, r["rmse"][f"blend:{s}"]["z500"], color=col, lw=2.2, marker="o", ms=3.5, label=slab[s])
    style(ax, f"z500 RMSE, {r['year']} ({r['n_ics']} dates)", ylabel="m²/s²")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    ax.axhline(0, color=TEXT2, lw=1)
    for j, s in enumerate(a.sets[1:]):
        col = ORDER[k + j]
        p = r["paired_vs_ref"][f"blend:{s}"]["z500"]
        ax.fill_between(days, p["lo"], p["hi"], color=col, alpha=0.18, lw=0)
        ax.plot(days, p["mean"], color=col, lw=2, marker="o", ms=3.5, label=slab[s])
    style(ax, f"z500 RMSE minus {slab[a.sets[0]].split(' (')[0]} (paired, 95 % CI)", ylabel="m²/s²")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[2]
    if a.weights:
        wl = r["mean_weights_z500"][a.weights]["by_lead_level0"]
        k = 0
        for n in r["sets"][a.weights]:
            if n == "clim":
                ax.plot(days, wl[n], color=REF, lw=1.5, ls=":", label=LABELS.get(n, n))
                continue
            ax.plot(days, wl[n], color=ORDER[k % len(ORDER)], lw=1.8, label=LABELS.get(n, n))
            k += 1
        ax.axhline(0, color=TEXT2, lw=1)
        style(ax, f"z500 weights at the largest scales: {slab.get(a.weights, a.weights).split(' (')[0]}",
              ylabel="BLUE weight")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
