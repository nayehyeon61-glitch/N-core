"""Figure of design.md §25: shared directions and budgets of the core's operators, and what removing the overlaps does.

    python scripts/plot_operators.py --gram docs/results/operators/gram.json \
        --trial docs/results/operators/trial_6ic.json --trial-names v6cvMH=cut R5="residual n<=5" ... \
        --ident docs/results/operators/ident_damping.json --era5-static docs/results/omega/static_era5_2018.json \
        --eval docs/results/operators/eval_2018.json --eval-names v6cvMH="v6 + comm. + cond. (cut)" v7="core v7" \
        --clim docs/results/kalman_graph_v3/kalman_graph_2018.json --out docs/results/operators/operators.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ORDER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#d94c8a", "#5b6b7f"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
LABELS = {"dyn": "dynamics", "hyper": "∇⁴", "clim": "relaxation", "surf": "surface", "comm": "commutator",
          "pi_src": "Π source", "pi_state": "Π state", "cond": "condensation", "cond_cut": "cond. n<6 cut"}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
BANDS_SEQ = ["#b9d6f7", "#6aa6ea", "#1f5fae"]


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


PALETTE: dict = {}


def colour(label):
    if label not in PALETTE:
        PALETTE[label] = ORDER[len(PALETTE) % len(ORDER)]
    return PALETTE[label]


def names(items):
    out = []
    for it in items:
        k, _, v = it.partition("=")
        out.append((k, v.replace("|", "\n")))
    return out


def heat(ax, M, ops, title):
    show = [o for o in ops if o != "cond_cut"]
    idx = [ops.index(o) for o in show]
    A = np.asarray(M)[np.ix_(idx, idx)]
    ax.imshow(A, cmap=DIVERGING, vmin=-0.5, vmax=0.5)
    for i in range(len(show)):
        for j in range(len(show)):
            if i != j:
                ax.text(j, i, f"{A[i, j]:+.2f}".replace("+0.", "+.").replace("-0.", "−."), ha="center", va="center",
                        fontsize=6, color=TEXT)
    ax.set_xticks(range(len(show)))
    ax.set_yticks(range(len(show)))
    ax.set_xticklabels([LABELS[o] for o in show], rotation=60, ha="right", fontsize=7, color=TEXT2)
    ax.set_yticklabels([LABELS[o] for o in show], fontsize=7, color=TEXT2)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gram", required=True)
    ap.add_argument("--group", default="model d10")
    ap.add_argument("--trial", required=True)
    ap.add_argument("--trial-names", nargs="+", required=True, metavar="VARIANT=LABEL")
    ap.add_argument("--trial-ref", default="v6cvMH")
    ap.add_argument("--ident", default=None)
    ap.add_argument("--ident-names", nargs="*", default=[], metavar="WORLD=LABEL")
    ap.add_argument("--era5-static", default=None)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--eval-names", nargs="*", default=[], metavar="VARIANT=LABEL")
    ap.add_argument("--clim", default=None)
    ap.add_argument("--gram-after", default=None, help="Gram of the core after the clean-up: panel (b) shows its n 1–5")
    ap.add_argument("--after-label", default="after")
    ap.add_argument("--paired", nargs="*", default=[], metavar="LABEL=PATH",
                    help="paired_eval files (A − B): panels (g, h) show the differences with 95 %% intervals")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    g = json.load(open(a.gram))
    ops, bands = g["ops"], g["bands"]
    grp = g["groups"][a.group]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.6))
    heat(axes[0, 0], grp["rho"][bands.index("n1-5")], ops, f"(a) ρ of operator tendencies, n 1–5 ({a.group})")
    if a.gram_after:
        ga = json.load(open(a.gram_after))
        heat(axes[0, 0], grp["rho"][bands.index("n1-5")], ops, f"(a) ρ of operator tendencies, n 1–5, before ({a.group})")
        heat(axes[0, 1], ga["groups"][a.group]["rho"][ga["bands"].index("n1-5")], ga["ops"],
             f"(b) ρ, n 1–5, {a.after_label} ({a.group})")
    else:
        heat(axes[0, 1], grp["rho"][bands.index("n6-12")], ops, f"(b) ρ, n 6–12 ({a.group})")

    # (c) anomaly budget per band
    ax = axes[0, 2]
    show = [o for o in ops if o not in ("cond_cut",)]
    x = np.arange(len(show))
    for k, b in enumerate(("n1-5", "n6-12", "n13-24")):
        v = [grp["anomaly_budget_W_m2"][o][bands.index(b)] for o in show]
        ax.bar(x + (k - 1) * 0.27, v, 0.25, color=BANDS_SEQ[k], label=b.replace("n", "n "), edgecolor="white", lw=0.5)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[o] for o in show], rotation=60, ha="right", fontsize=7)
    style(ax, f"(c) anomaly budget ⟨x′, F_i⟩ ({a.group})", ylabel="W/m²")
    ax.legend(fontsize=7, frameon=False, loc="lower left")

    # (d) moist enthalpy made by each operator, by lead
    ax = axes[0, 3]
    leads = [k for k in g["groups"] if k.startswith("model")]
    sel = ["surf", "cond", "cond_cut", "clim", "pi_src", "dyn"]
    y = np.arange(len(sel))
    for k, gn in enumerate(leads):
        v = [g["groups"][gn]["moist_enthalpy_mean_W_m2"][o] for o in sel]
        ax.barh(y + (k - 1) * 0.27, v, 0.25, color=BANDS_SEQ[k], label=gn.replace("model d", ""),
                edgecolor="white", lw=0.5)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[o] for o in sel], fontsize=7)
    ax.invert_yaxis()
    style(ax, "(d) moist enthalpy c_pT + Lq made (global mean)", xlabel="W/m²")
    ax.legend(fontsize=7, frameon=False, title="forecast day", title_fontsize=7, loc="lower right")

    # (e) 6-IC trials: % change of day-10 errors against the reference variant
    ax = axes[1, 0]
    t = json.load(open(a.trial))
    ref = t[a.trial_ref]
    meas = [("z500", "z500"), ("t850", "t850"), ("q700", "q700"), ("u250", "u250")]
    tn = [(k, v) for k, v in names(a.trial_names) if k in t and k != a.trial_ref]
    x = np.arange(len(meas))
    w = 0.8 / max(len(tn), 1)
    for i, (k, lab) in enumerate(tn):
        v = [100 * (t[k]["rmse_mean"][m][9] / ref["rmse_mean"][m][9] - 1) for _, m in meas]
        ax.bar(x + (i - (len(tn) - 1) / 2) * w, v, w * 0.9, color=colour(lab), label=lab, edgecolor="white", lw=0.5)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m for m, _ in meas], fontsize=8)
    ref_label = dict(names(a.trial_names)).get(a.trial_ref, a.trial_ref)
    style(ax, f"(e) 6-IC trial: day-10 RMSE vs {ref_label}", ylabel="% change (− is better)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    # (f) dry T→ω transfer at n 13–24 with less damping
    ax = axes[1, 1]
    if a.ident:
        r = json.load(open(a.ident))
        lab = names(a.ident_names) or [(k, k) for k in r["worlds"]]
        vals = []
        for k, l in lab:
            resp = r["worlds"][k]["response"]
            row = []
            for p in ("mid n6-12", "mid n13-24"):
                e = resp[p]
                key = sorted(e)[0]
                row.append(e[key]["24h"]["plant_slope_vs_qg"])
            vals.append((l, row))
        x = np.arange(2)
        w = 0.8 / max(len(vals), 1)
        for i, (l, row) in enumerate(vals):
            ax.bar(x + (i - (len(vals) - 1) / 2) * w, row, w * 0.9, color=colour(l), label=l, edgecolor="white", lw=0.5)
        if a.era5_static:
            s = json.load(open(a.era5_static))["pairs"]
            for j, sc in enumerate(("n6-12", "n13-24")):
                v = s[f"w_cont|N mid|{sc}|dry"]["slope"]
                ax.plot([j - 0.45, j + 0.45], [v, v], color=REF, ls="--", lw=1.2,
                        label="ERA5 static (continuity ω)" if j == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["mid-lat n 6–12", "mid-lat n 13–24"], fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    style(ax, "(f) dry T→ω: δω / δω_QG at 24 h, do(T) 0.5 K", ylabel="slope")

    # (g, h) 48-IC evaluation
    if a.paired:
        for ax, var, unit, title in ((axes[1, 2], "t850", "K", "(g) t850: paired RMSE difference, 2018 (48 ICs)"),
                                     (axes[1, 3], "z500", "m²/s²", "(h) z500: paired RMSE difference, 2018 (48 ICs)")):
            for lab, path in names(a.paired):
                r = json.load(open(path))[var]
                d, lo, hi = (np.asarray(r[k]) for k in ("diff", "lo", "hi"))
                x = np.arange(1, len(d) + 1)
                ax.fill_between(x, lo, hi, color=colour(lab), alpha=0.18, lw=0)
                ax.plot(x, d, color=colour(lab), lw=2, marker="o", ms=4, label=lab)
            ax.axhline(0, color=TEXT2, lw=0.8)
            style(ax, title, xlabel="lead (days)", ylabel=f"{unit} (− is better)")
            ax.legend(fontsize=7, frameon=False, loc="upper left")
    elif a.eval:
        ev = json.load(open(a.eval))
        cl = json.load(open(a.clim)) if a.clim else None
        for ax, var, unit, title in ((axes[1, 2], "t850", "K", "(g) t850 RMSE, 2018 (ensemble mean)"),
                                     (axes[1, 3], "z500", "m²/s²", "(h) z500 RMSE, 2018 (ensemble mean)")):
            for k, lab in names(a.eval_names):
                if k in ev:
                    v = ev[k]["rmse_mean"][var]
                    ax.plot(range(1, len(v) + 1), v, color=colour(lab), lw=2, marker="o", ms=4, label=lab)
            if cl and "clim" in cl.get("rmse", {}):
                v = cl["rmse"]["clim"][var]
                ax.plot(range(1, len(v) + 1), v, color=REF, ls="--", lw=1.2, label="climatology")
            style(ax, title, xlabel="lead (days)", ylabel=unit)
            ax.legend(fontsize=7, frameon=False, loc="lower right")
    else:
        for ax in (axes[1, 2], axes[1, 3]):
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
