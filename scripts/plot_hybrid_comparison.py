"""Figure + markdown tables for the hybrid z500 experiment of design.md §17 (scores on the common finite samples).

    python scripts/plot_hybrid_comparison.py --eval runs/hybrid_v4/eval_2018.json \
        --kalman docs/results/v3/world_manifold_2018.json --baseline "hybrid_sigma+nnmi+dry_mass+satadj@results" \
        --out docs/results/hybrid_v4_z500.png
"""
import argparse
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference palette (dataviz skill), fixed order; baselines in neutral grays
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LABELS = [  # (substring of the model name, label), first match wins, in plotting order
    ("@daily_v4", "v4 hybrid: papers' physics, retrained"),
    ("@daily_v4+hv:rain", "v4 hybrid + rain friction"),
    ("@daily_v4+hv:moist", "v4 hybrid + moist (diabatic) NNMI"),
    ("@results+hv:papers", "v3 weights + papers' physics (no retraining)"),
    ("@results", "v3 hybrid"),
]
PANELS = [("z500", "z500 RMSE (m²/s²)"), ("t850", "t850 RMSE (K)"), ("u850", "u850 RMSE (m/s)"),
          ("sp", "surface pressure RMSE (Pa)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--kalman", default=None, help="world_manifold_2018.json: its 'flat' arm is the Kalman graph")
    ap.add_argument("--baseline", required=True, help="model name the paired z500 panel compares against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = json.load(open(a.eval))
    days = np.array(r["lead_hours"]) / 24
    rm = r["rmse_common"]
    series = []
    for sub, label in LABELS:
        for n in rm:
            if n.endswith(sub) and n not in [s[0] for s in series]:
                series.append((n, label))
                break
    series = [(n, lab, PALETTE[i]) for i, (n, lab) in enumerate(series)]
    kal = json.load(open(a.kalman))["rmse"]["flat"] if a.kalman else None

    fig, axes = plt.subplots(1, len(PANELS) + 1, figsize=(20, 4.6), constrained_layout=True)
    for ax, (var, title) in zip(axes, PANELS):
        for n, lab, col in series:
            ax.plot(days, rm[n][var], color=col, lw=2, marker="o", ms=3.5, label=lab)
        if kal is not None and var in kal:
            ax.plot(days, kal[var][: len(days)], color=PALETTE[len(series)], lw=1.6, ls="-.", label="v3 Kalman graph (all ICs)")
        ax.plot(days, rm["persistence"][var], "--", color="#666666", lw=1.5, label="persistence")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("lead (days)")
        ax.set_xticks(range(1, len(days) + 1))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # paired z500 change against the baseline, per IC (common finite samples), mean ± 1.96 s.e.
    ax = axes[-1]
    per = {n: np.sqrt(np.array(v, dtype=float)) for n, v in r["z500_mse_per_ic"].items()}
    base = per[a.baseline]
    ax.axhline(0, color="#666666", lw=1)
    for n, lab, col in series:
        if n == a.baseline:
            continue
        d = per[n] - base
        ok = np.isfinite(d)
        mean = np.array([d[ok[:, k], k].mean() for k in range(d.shape[1])])
        se = np.array([d[ok[:, k], k].std(ddof=1) / math.sqrt(ok[:, k].sum()) for k in range(d.shape[1])])
        ax.plot(days, mean, color=col, lw=2, marker="o", ms=3.5)
        ax.fill_between(days, mean - 1.96 * se, mean + 1.96 * se, color=col, alpha=0.15, lw=0)
    ax.set_title("z500 RMSE − v3 hybrid, paired per IC (m²/s²)", fontsize=10)
    ax.set_xlabel("lead (days)")
    ax.set_xticks(range(1, len(days) + 1))
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="outside lower center", ncol=4)
    nc = r["n_common"]
    fig.suptitle(f"ERA5 2018, {r['n_ics']} initial dates, 5.625°, daily steps: hybrid z500 with the papers' physics "
                 f"(scored on the {min(nc)}–{max(nc)} ICs every model keeps finite)", fontsize=11)
    fig.savefig(a.out, dpi=150)

    idx = [0, 2, 4, 9] if len(days) >= 10 else list(range(len(days)))
    print("n_valid:", {lab: r["n_valid"][n] for n, lab, _ in series}, "n_common:", nc)
    for var, _ in PANELS:
        print(f"\n**{var}** (" + " / ".join(f"{days[i]:.0f}" for i in idx) + "일)\n")
        print("| 모델 | " + " / ".join(f"{days[i]:.0f}일" for i in idx) + " |\n|---|---|")
        fmt = (lambda x: f"{x:.0f}") if var in ("z500", "sp") else (lambda x: f"{x:.2f}")
        for n, lab, _ in series + [("persistence", "persistence", None)]:
            print(f"| {lab} | " + " / ".join(fmt(rm[n][var][i]) for i in idx) + " |")
    print("\npaired z500 vs baseline: mean diff, IC fraction improved")
    for n, lab, _ in series:
        if n == a.baseline:
            continue
        d = per[n] - base
        print(lab, " ".join(f"{np.nanmean(d[:, k]):+.0f}({np.mean(d[np.isfinite(d[:, k]), k] < 0):.0%})" for k in idx))


if __name__ == "__main__":
    main()
