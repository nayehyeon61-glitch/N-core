"""Figure of design.md §23: temperature–wind causality, eddy heat transport and the temperature forecast.

    python scripts/plot_heat_flow.py --diag ERA5=runs/heat/diag/era5_2018.json core=... --eval runs/heat/final/result.json \
        --eval-names v6 v6c --out docs/results/heat/heat_flow.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORDER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#d94c8a", "#5b6b7f"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
LAT = np.linspace(-87.1875, 87.1875, 32)
LABS = ["T", "v", "ω", "ζ"]
LINKS = [(0, 2), (3, 0), (0, 3), (0, 1), (1, 0)]  # (target i, source j): ω→T, T→ζ, ζ→T, v→T, T→v


def style(ax, title, xlabel="", ylabel=""):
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
    ap.add_argument("--diag", nargs="+", required=True, metavar="NAME=JSON", help="first one is the reference (ERA5)")
    ap.add_argument("--eval", required=True, help="ito_exchange.py result.json of the 2018 evaluation")
    ap.add_argument("--eval-names", nargs="+", required=True, metavar="VARIANT[=LABEL]")
    ap.add_argument("--clim", default=None, help="kalman_graph_best.py json with a 'clim' world on the same dates")
    ap.add_argument("--band", default="N mid")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = {}
    for item in a.diag:
        n, _, p = item.partition("=")
        D[n] = json.load(open(p))
    names = list(D)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    # (a) information flows
    ax = axs[0]
    nb = len(names)
    wid = 0.8 / nb
    x = np.arange(len(LINKS))
    for k, n in enumerate(names):
        tau = np.array(D[n]["value"][f"liang_tau|{a.band}"]) * 100
        lo = np.array(D[n]["lo"][f"liang_tau|{a.band}"]) * 100
        hi = np.array(D[n]["hi"][f"liang_tau|{a.band}"]) * 100
        v = np.array([tau[i, j] for i, j in LINKS])
        el = np.array([[tau[i, j] - lo[i, j] for i, j in LINKS], [hi[i, j] - tau[i, j] for i, j in LINKS]])
        col = REF if k == 0 else ORDER[(k - 1) % len(ORDER)]
        ax.bar(x + (k - (nb - 1) / 2) * wid, v, wid * 0.9, color=col, label=n, yerr=el, ecolor=TEXT2,
               error_kw={"lw": 0.8, "capsize": 1.5})
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x, [f"{LABS[j]}→{LABS[i]}" for i, j in LINKS])
    style(ax, f"(a) Liang information flow, {a.band} (τ × 100, 95 % CI)", ylabel="normalised flow τ × 100")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.3 * (hi_ - lo_))  # head room so the legend clears the bars
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    # (b) eddy heat flux
    ax = axs[1]
    for k, n in enumerate(names):
        col = REF if k == 0 else ORDER[(k - 1) % len(ORDER)]
        ax.plot(LAT, D[n]["value"]["vT_850"], color=col, lw=2.4 if k == 0 else 1.8, label=n)
    ax.axhline(0, color=TEXT2, lw=0.8)
    style(ax, "(b) eddy heat flux [v*T*] at 850 hPa", xlabel="latitude (°)", ylabel="K m/s")
    ax.legend(fontsize=7, frameon=False)
    # (c) t850 RMSE of the 2018 evaluation
    ax = axs[2]
    R = json.load(open(a.eval))
    lead = None
    for k, item in enumerate(a.eval_names):
        v, _, lab = item.partition("=")
        y = R[v]["rmse_mean"]["t850"]
        lead = np.arange(1, len(y) + 1)
        lab = lab or v
        # colour follows the entity: same colour as in panels (a) and (b) when the label is a diag name
        col = ORDER[(names.index(lab) - 1) % len(ORDER)] if lab in names[1:] else ORDER[(len(names) - 1 + k) % len(ORDER)]
        ax.plot(lead, y, color=col, lw=1.8, marker="o", ms=3, label=lab)
    if a.clim:
        y = json.load(open(a.clim))["rmse"]["clim"]["t850"][: len(lead)]
        ax.plot(lead, y, color=REF, lw=1.6, ls="--", label="climatology")
    style(ax, "(c) t850 RMSE, 2018 (ensemble mean)", xlabel="lead (days)", ylabel="K")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
