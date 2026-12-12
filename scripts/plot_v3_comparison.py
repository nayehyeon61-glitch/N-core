"""Figure + markdown table for the daily (KAI-style) 10-day comparison: ours vs dinosaur vs baselines.

    python scripts/plot_v3_comparison.py --eval runs/daily_v3b/eval_2018_10day.json \
        runs/daily_v3b/eval_2018_10day_satadj.json --dinosaur runs/dinosaur_T42.json runs/dinosaur_T21.json \
        --out docs/results/v3_daily_10day.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette (dataviz skill), fixed order; baselines in neutral grays
SERIES = [
    ("kg:kalman", "ours: Kalman graph (worlds + manifold dW)", "#257de0", "-"),
    ("kg:hybrid", "ours: hybrid (core + learned physics)", "#f47230", "-"),
    ("core_sigma+nnmi", "ours: pure Riemannian core", "#00b894", "-"),
    ("dinosaur_T42+dfi", "dinosaur T42 (spectral)", "#f2a600", "-"),
    ("dinosaur_T21+dfi", "dinosaur T21 (spectral)", "#ee7fac", "-"),
    ("persistence", "persistence", "#666666", "--"),
    ("climatology", "climatology", "#9c9c9c", ":"),
]
PANELS = [("z500", "z500 RMSE (m²/s²)"), ("t850", "t850 RMSE (K)"), ("u850", "u850 RMSE (m/s)"), ("sp", "surface pressure RMSE (Pa)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--dinosaur", nargs="*", default=[])
    ap.add_argument("--kalman", default=None, help="kalman_graph_2018.json; its final arm is shown as kg:kalman")
    ap.add_argument("--kalman-arm", default="blend", help="blend or cover_g<g>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, lead = {}, None
    for p in [*a.eval, *a.dinosaur]:
        r = json.load(open(p))
        lead = r["lead_hours"]
        for k, v in r["rmse"].items():
            res.setdefault(k, v)
    if a.kalman:
        r = json.load(open(a.kalman))
        for k, v in r["rmse"].items():
            res["kg:" + k] = v
        res["kg:kalman"] = r["rmse"][a.kalman_arm]
    days = [h / 24 for h in lead]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(16, 4.4), constrained_layout=True)
    for ax, (var, title) in zip(axes, PANELS):
        for key, label, color, ls in SERIES:
            if key in res and var in res[key]:
                ax.plot(days, res[key][var], ls, color=color, lw=2, marker="o", ms=3.5, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("lead (days, daily-mean states)")
        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()  # one legend under the panels, clear of the lines
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="outside lower center", ncol=4)
    fig.suptitle("ERA5 2018, 48 initial dates, 5.625°: 10-day forecasts from one-day steps", fontsize=11)
    fig.savefig(a.out, dpi=150)
    print("| 모델 | " + " | ".join(f"{d:.0f}일" for d in days) + " |")
    for var, _ in PANELS:
        print(f"\n**{var}**\n")
        print("| 모델 | " + " | ".join(f"{d:.0f}일" for d in days) + " |")
        print("|---|" + "---:|" * len(days))
        for key, label, *_ in SERIES:
            if key in res and var in res[key]:
                fmt = (lambda x: f"{x:.0f}") if var in ("z500", "sp") else (lambda x: f"{x:.2f}")
                print(f"| {label} | " + " | ".join(fmt(x) for x in res[key][var]) + " |")


if __name__ == "__main__":
    main()
