"""Figure of design.md §26: the statistical field (Π) and the network (commutator) do different jobs.

    python scripts/plot_roles.py --eval runs/nn_only/eval/result.json --decomp docs/results/heat/roles_decomposition.json \
        --gram docs/results/heat/roles_gram_nnbase.json --ens docs/results/pifield/eval_2018.json \
        --out docs/results/heat/roles.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
COL = {"base": "#5b6b7f", "pidet": "#257de0", "nn": "#f47230", "both": "#00b894", "pi": "#8e5cd9"}
LAB = {"base": "pure core", "pidet": "+ statistical field Π", "nn": "+ network (commutator)", "both": "+ both",
       "pi": "+ Π with random force (4 members)"}
TERMS = [("bias2", "mean bias²", "#b9d6f7"), ("amp", "amplitude (σf − σo)²", "#6aa6ea"),
         ("phase", "position 2σfσo(1 − r)", "#1f5fae")]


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
    ap.add_argument("--eval", required=True)
    ap.add_argument("--decomp", required=True)
    ap.add_argument("--gram", required=True)
    ap.add_argument("--gram2", default=None, help="Gram of Π + the network trained after Π (second ρ row set)")
    ap.add_argument("--ens", default=None, help="result.json with base and pi (random force) for the ensemble panel")
    ap.add_argument("--effects", nargs="+", default=[], metavar="LABEL=PAIRED_JSON")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev = json.load(open(a.eval))
    de = json.load(open(a.decomp))
    runs = ["base", "pidet", "nn", "both"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.4))

    # (a) effects at day 10 (paired, % of the RMSE of the run it is added to)
    ax = axes[0, 0]
    eff = [it.split("=", 1) for it in a.effects]
    meas = ["z500", "t850", "u250"]
    x = np.arange(len(meas))
    w = 0.8 / max(len(eff), 1)
    ecol = ["#257de0", "#f47230", "#d94c8a", "#00b894"]
    for i, (lab, path) in enumerate(eff):
        p = json.load(open(path))
        v = [100 * p[m]["diff"][-1] / p[m]["b"][-1] for m in meas]
        sig = [p[m]["lo"][-1] > 0 or p[m]["hi"][-1] < 0 for m in meas]
        bars = ax.bar(x + (i - (len(eff) - 1) / 2) * w, v, w * 0.9, color=ecol[i % 4], label=lab, edgecolor="white", lw=0.5)
        for b, sg, val in zip(bars, sig, v):
            if sg:
                ax.text(b.get_x() + b.get_width() / 2, val + (0.3 if val >= 0 else -0.3), "*", ha="center",
                        va="bottom" if val >= 0 else "top", fontsize=8, color=TEXT2)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(meas, fontsize=8)
    style(ax, "(a) day-10 effect of adding each term (2018, 48 ICs)", ylabel="% change of RMSE (− is better)")
    ax.legend(fontsize=7, frameon=False, loc="lower left")

    # (b) error decomposition, t850 and z500 day 10, as shares of the pure core's MSE
    ax = axes[0, 1]
    x = np.arange(len(runs))
    for j, var in enumerate(("t850", "z500")):
        ref = de["base"][var]["mse"][-1]
        bottom = np.zeros(len(runs))
        for t, lab, c in TERMS:
            v = np.array([de[n][var][t][-1] / ref for n in runs])
            ax.bar(x + (j - 0.5) * 0.4, v, 0.36, bottom=bottom, color=c, edgecolor="white", lw=0.6,
                   label=lab if j == 0 else None)
            bottom += v
        for i in range(len(runs)):
            ax.text(x[i] + (j - 0.5) * 0.4, bottom[i] + 0.01, var, ha="center", va="bottom", fontsize=6, color=TEXT2)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[n].replace("+ ", "+\n") for n in runs], fontsize=7)
    style(ax, "(b) day-10 squared error split (share of pure core)", ylabel="MSE / MSE(pure core)")
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    # (c) energy by scale: KE500 and T850 variance, day 10
    ax = axes[0, 2]
    bands = list(ev["base"]["ke_ratio"]["500"].keys())
    xb = np.arange(len(bands))
    series = [(n, ev[n]) for n in runs]
    if a.ens:  # the field with its random force (spontaneous creation), same dates
        series.append(("pi", json.load(open(a.ens))["pi"]))
    w = 0.8 / len(series)
    for i, (n, e) in enumerate(series):
        v = [e["ke_ratio"]["500"][b][-1] for b in bands]
        ax.bar(xb + (i - (len(series) - 1) / 2) * w, v, w * 0.9, color=COL[n], label=LAB[n], edgecolor="white", lw=0.5)
    ax.axhline(1.0, color=REF, ls="--", lw=1.2)
    ax.set_xticks(xb)
    ax.set_xticklabels([b.replace("n", "n ") for b in bands], fontsize=8)
    style(ax, "(c) kinetic energy at 500 hPa, day 10 (ERA5 = 1)", ylabel="KE / KE(ERA5)")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    # (d) directions: ρ of the network's tendency with the field's source and state law, ERA5 states
    ax = axes[1, 0]
    rows, labels = [], []
    for path, tag in ((a.gram, "NN (on pure core)"), (a.gram2, "NN (after Π)")):
        if not path:
            continue
        g = json.load(open(path))
        ops, gb = g["ops"], g["bands"]
        grp = g["groups"]["ERA5 d1"]
        for o, ol in (("pi_src", "Π source"), ("pi_state", "Π state law")):
            rows.append([grp["rho"][gb.index(b)][ops.index("comm")][ops.index(o)] for b in gb[1:5]])
            labels.append(f"{tag} · {ol}")
    A = np.array(rows)
    ax.imshow(A, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#257de0", "#f2f2f2", "#f47230"]),
              vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:+.2f}", ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(A.shape[1]))
    ax.set_xticklabels([b.replace("n", "n ") for b in gb[1:5]], fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7, color=TEXT2)
    ax.set_title("(d) ρ between tendencies on ERA5 states (moist energy norm)", fontsize=10, color=TEXT, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)

    # (e) what each one does to the energy: heating and anomaly budget, ERA5 states
    ax = axes[1, 1]
    g = json.load(open(a.gram))
    ops, gb = g["ops"], g["bands"]
    grp = g["groups"]["ERA5 d1"]
    sel = [(grp, "comm", "network, trained alone", "#f47230")]
    if a.gram2:
        sel.append((json.load(open(a.gram2))["groups"]["ERA5 d1"], "comm", "network, trained after Π", "#f2a600"))
    sel += [(grp, "pi_state", "Π state law (annihilation)", "#1f5fae"), (grp, "dyn", "dynamics (reference)", "#9a9a9a")]
    xb = np.arange(len(gb[1:5]))
    w = 0.8 / len(sel)
    for i, (gg, o, ol, c) in enumerate(sel):
        v = [gg["anomaly_budget_W_m2"][o][gb.index(b)] for b in gb[1:5]]
        ax.bar(xb + (i - (len(sel) - 1) / 2) * w, v, w * 0.9, color=c, edgecolor="white", lw=0.5,
               label=f"{ol}: heating {gg['heating_mean_W_m2'][o]:+.1f} W/m²")
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([b.replace("n", "n ") for b in gb[1:5]], fontsize=8)
    style(ax, "(e) anomaly energy made (+) or destroyed (−) ⟨x′, F⟩, ERA5 states", ylabel="W/m²")
    ax.legend(fontsize=7, frameon=False, loc="lower left")

    # (f) uncertainty: ensemble from the field's random force
    ax = axes[1, 2]
    if a.ens:
        en = json.load(open(a.ens))
        for n, lab, c in (("base", "pure core (single run)", COL["base"]), ("pi", LAB["pi"], COL["pi"])):
            v = en[n]["crps"]["z500"]
            ax.plot(range(1, len(v) + 1), v, color=c, lw=2, marker="o", ms=4, label=f"CRPS, {lab}")
        sp = en["pi"]["spread"]["z500"]
        ax.plot(range(1, len(sp) + 1), sp, color=COL["pi"], lw=1.2, ls=":", label="spread, Π random force")
        style(ax, "(f) z500 CRPS: only the field makes an ensemble", xlabel="lead (days)", ylabel="m²/s²")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    else:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
