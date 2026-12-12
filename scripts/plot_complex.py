"""Figure of design.md §28: the Π law as a complex-linear map on a Kähler phase space, its conjugate momentum and the
deformation of the Kähler metric.

  python scripts/plot_complex.py --sets docs/results/complex/fit_sets_2017.json --fit docs/results/pifield/fit_v6k.json \
      --structure docs/results/complex/structure.json --trial docs/results/complex/trial_6ic.json \
      --paired docs/results/complex/paired_kp_vs_v6.json --final docs/results/complex/eval_2018.json \
      --out docs/results/complex/complex.png
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_V6, C_LAG, C_FULL, C_HERM, C_TRACE, C_NOISE = "#5b6b7f", "#d94c8a", "#f47230", "#257de0", "#00b894", "#8e5cd9"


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


def end_labels(ax, x, items, fmt="{}", min_gap=None):
    """Direct labels at the right end of lines, moved apart vertically if they would overlap."""
    lo, hi = ax.get_ylim()
    gap = min_gap if min_gap is not None else 0.045 * (hi - lo)
    items = sorted(items, key=lambda t: t[0])
    ys = []
    for y, _, _ in items:
        ys.append(y if not ys else max(y, ys[-1] + gap))
    x0, x1 = ax.get_xlim()
    dx = 0.025 * (x1 - x0)
    for (y, lab, col), yy in zip(items, ys):
        ax.plot([x, x + dx], [y, yy], color=col, lw=0.9, clip_on=False)  # leader to a label that had to move
        ax.text(x + dx, yy, " " + fmt.format(lab), color=TEXT, fontsize=7.5, va="center", ha="left")
        ax.plot([x], [y], marker="o", ms=3.5, color=col, clip_on=False)


def pending(ax, text):
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color=TEXT2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True, help="fit report with the regressor sets compared on the test year")
    ap.add_argument("--fit", required=True, help="fit report of the law with the metric part")
    ap.add_argument("--structure", default=None)
    ap.add_argument("--law", default="k", help="name of the metric law in the structure file")
    ap.add_argument("--trial", default=None)
    ap.add_argument("--paired", default=None)
    ap.add_argument("--final", default=None, help="scripts/ensemble_summary.py output of the 48-date evaluation")
    ap.add_argument("--label", default="Kähler metric", help="name of the evaluated law in the 48-date panels")
    ap.add_argument("--crps-pair", default=None,
                    help="ito_exchange result of the same two laws with the pair term of the CRPS kept (crps_pair): "
                         "panel (e) then also shows the CRPS with the centring of the members taken off (an estimate: "
                         "the pair term of the 48 dates from their spread, with the ratio of this file)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load = lambda p: json.load(open(p)) if p and os.path.exists(p) else None  # noqa: E731
    sets, fit, st, tr, pr, fin = load(a.sets), load(a.fit), load(a.structure), load(a.trial), load(a.paired), load(a.final)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.6))

    # (a) what the one-day residual can be explained by, out of sample
    ax = axes[0, 0]
    ex = {**sets["operator_explained_test"], **fit["operator_explained_test"]}
    rows = [("x, ∂x  (v6)", "flow,rotation=1,ridge=0.05", C_V6),
            ("+ ∂²x  (rotation, 2nd order)", "flow,x+dx+ddx,ridge=0.05", C_TRACE),
            ("+ Π, ∂Π  (momentum, lifetime 6 h)", "flow,x+dx+v+dv,tau=0.25,ridge=0.05", C_LAG),
            ("+ c, ∂c  (core's own change: metric)", "flow,x+dx+c+dc,ridge=0.05", C_HERM)]
    rows = [r for r in rows if r[1] in ex]
    groups = [("zeta", "vorticity ζ"), ("temp", "temperature T"), ("lnps", "ln pₛ")]
    w = 0.8 / len(rows)
    for i, (lab, key, col) in enumerate(rows):
        vals = [ex[key][g]["all"] for g, _ in groups]
        xs = np.arange(len(groups)) + (i - (len(rows) - 1) / 2) * w
        ax.bar(xs, vals, w * 0.92, color=col, label=lab)
        if i in (0, len(rows) - 1):
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([g for _, g in groups])
    ax.set_ylim(0, 0.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    style(ax, "(a) One-day residual explained, 2017 (out of sample)", "", "explained fraction")
    ax.grid(axis="x", visible=False)

    # (b) the metric part by degree: 1 + K is the slope of the true change on the core's own change
    ax = axes[0, 1]
    if st is not None and a.law in st and "metric_diag" in st[a.law]["structure"]["per_degree"][0]:
        pd = st[a.law]["structure"]["per_degree"]
        n = np.array([r["n"] for r in pd])
        series = [("zeta", "ζ", C_FULL, "-"), ("temp", "T", C_LAG, "-"), ("lnps", "ln pₛ", C_NOISE, "-"),
                  ("trace", "trace: clock rate", TEXT, "--")]
        ends = []
        for key, lab, col, ls in series:
            y = np.array([r["metric_diag"][key] for r in pd])
            ax.plot(n, y, color=col, lw=2, ls=ls)
            ends.append((y[-1], lab, col))
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlim(1, n[-1] + 6)
        end_labels(ax, n[-1], ends)
        style(ax, "(b) Metric part: diagonal of K by degree", "spherical-harmonic degree n",
              "K  (core moves by 1 + K)")
    else:
        pending(ax, "structure diagnostics pending")

    # (c), (d) the 6-date trial
    names = [("v6", "v6", C_V6, "-"), ("psi", "momentum, delayed", C_LAG, "-"), ("k", "metric, as fitted", C_FULL, "-"),
             ("kp", "metric, Kähler (positive)", C_HERM, "-"), ("kt", "metric, trace only", C_TRACE, "-")]
    ax = axes[0, 2]
    if tr is not None:
        d = np.arange(1, 11)
        ends = []
        for key, lab, col, ls in names:
            if key not in tr:
                continue
            y = np.array(tr[key]["ke_ratio"]["850"]["n13-24"])
            ax.plot(d, y, color=col, lw=2, ls=ls)
            ends.append((y[-1], lab, col))
        ax.axhline(1, color=TEXT2, lw=0.8)
        ax.text(1.05, 1.02, "ERA5", fontsize=7.5, color=TEXT2, va="bottom")
        ax.set_xlim(1, 13.6)
        ax.set_xticks(d)
        end_labels(ax, 10, ends)
        style(ax, "(c) Kinetic energy at 850 hPa, n = 13–24 (6 dates of 2018)", "forecast day", "ratio to ERA5")
    else:
        pending(ax, "trial pending")
    ax = axes[1, 0]
    if tr is not None:
        d = np.arange(1, 11)
        base = np.array(tr["v6"]["rmse_mean"]["z500"])
        ends = []
        for key, lab, col, ls in names[1:]:
            if key not in tr:
                continue
            y = np.array(tr[key]["rmse_mean"]["z500"]) - base
            ax.plot(d, y, color=col, lw=2, ls=ls)
            ends.append((y[-1], lab, col))
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlim(1, 13.6)
        ax.set_xticks(d)
        end_labels(ax, 10, ends)
        style(ax, "(d) z500 ensemble-mean RMSE minus v6 (6 dates of 2018)", "forecast day", "m² s⁻²")
    else:
        pending(ax, "trial pending")

    # (e) 48 dates, paired
    ax = axes[1, 1]
    if pr is not None:
        d = np.arange(1, len(pr["z500"]["diff"]) + 1)
        ends = []
        for k, col in (("z500", C_HERM), ("t850", C_FULL), ("t500", C_LAG), ("u250", C_TRACE), ("u850", C_NOISE)):
            if k not in pr:
                continue
            dd, lo, hi = (np.array(pr[k][s]) for s in ("diff", "lo", "hi"))
            base = np.array(pr[k]["b"])
            ax.plot(d, 100 * dd / base, color=col, lw=2)
            ax.fill_between(d, 100 * lo / base, 100 * hi / base, color=col, alpha=0.15, lw=0)
            ends.append((100 * dd[-1] / base[-1], k, col))
        if fin is not None and "z500_crps_paired" in fin:  # the fair CRPS of z500, same dates
            cp, base = fin["z500_crps_paired"], np.array(fin["crps"][fin["b"]]["z500"])
            dd, lo, hi = (np.array(cp[s]) for s in ("diff", "lo", "hi"))
            ax.plot(d, 100 * dd / base, color=TEXT, lw=2, ls="--")
            ax.fill_between(d, 100 * lo / base, 100 * hi / base, color=TEXT, alpha=0.10, lw=0)
            ends.append((100 * dd[-1] / base[-1], "z500 fair CRPS (biased low)", TEXT))
            if a.crps_pair:  # centred members: fair CRPS + (1 − sqrt((M − 1)/M)) × pair term (design.md §28.8)
                cq = json.load(open(a.crps_pair))
                M = fin["members"]
                est = {}
                for key in (fin["a"], fin["b"]):
                    ratio = np.array(cq[key]["crps_pair"]["z500"]) / np.array(cq[key]["spread"]["z500"])
                    est[key] = (np.array(fin["crps"][key]["z500"])
                                + (1 - ((M - 1) / M) ** 0.5) * ratio * np.array(fin["spread"][key]["z500"]))
                y = 100 * (est[fin["a"]] - est[fin["b"]]) / est[fin["b"]]
                ax.plot(d, y, color=TEXT, lw=2, ls=":")
                ends.append((y[-1], "z500 CRPS, centring off (est.)", TEXT))
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlim(1, 12.6)
        ax.set_xticks(d)
        end_labels(ax, d[-1], ends)
        style(ax, f"(e) {a.label} law − v6 (48 dates, 95 % band)", "forecast day",
              "difference, % of v6  (RMSE of the 4-member mean)")
    else:
        pending(ax, "48-date evaluation pending")

    # (f) 48 dates: error of the mean of 4 members, its estimate for an infinite ensemble, and the spread (z500)
    ax = axes[1, 2]
    if fin is not None:
        d = np.arange(1, 11)
        ends = []
        for key, lab, col in ((fin["b"], "v6", C_V6), (fin["a"], a.label, C_HERM)):
            for src, ls, what in (("rmse_mean", "-", "RMSE, mean of 4"), ("spread", ":", "spread")):
                y = np.array(fin[src][key]["z500"])
                ax.plot(d, y, color=col, lw=2, ls=ls)
                ends.append((y[-1], f"{lab}: {what}", col))
        ax.set_xlim(1, 15.2)
        ax.set_xticks(d)
        end_labels(ax, 10, ends)
        ax.plot([], [], color=TEXT2, lw=2, ls="-", label="RMSE of the mean of 4 members")
        ax.plot([], [], color=TEXT2, lw=2, ls=":", label="spread of the members")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        style(ax, "(f) z500: error and spread (48 dates of 2018)", "forecast day", "m² s⁻²")
    else:
        pending(ax, "48-date evaluation pending")

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("→", a.out)


if __name__ == "__main__":
    main()
