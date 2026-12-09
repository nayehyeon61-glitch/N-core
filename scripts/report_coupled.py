"""Figures and markdown tables for the coupled experiment (scripts/coupled_experiment.py results.json).

    python scripts/report_coupled.py runs/coupled/results.json [runs/coupled_ft/results.json ...] --out docs/figures/coupled
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# validated categorical order (light surface); every series also has its own marker (no color-only identity)
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GRAY = "#8a8a8a"
INK, INK2 = "#1f1f1f", "#6b6b6b"
SERIES = [  # (key template, label, color, marker)
    ("LR/{m}", "5.625° core (mesh 4)", COL[0], "o"),
    ("D/{m}", "D → 2.8125° core → U", COL[1], "s"),
    ("bilin/{m}", "bilinear → 2.8125° core → U", COL[2], "^"),
    ("oracle/{m}", "ERA5 2.8125° → core → U (oracle)", COL[3], "D"),
    ("D/{m}/inc", "D → core, increment U", COL[4], "v"),
]
UNITS = {"z": "m²/s²", "t": "K", "u": "m/s", "v": "m/s", "q": "g/kg"}
HEAD = ["z500", "t850", "u850", "v500", "q700"]


def merge(paths):
    res = json.load(open(paths[0]))
    for p in paths[1:]:
        r = json.load(open(p))
        for k, v in r.items():
            if isinstance(v, dict) and k in res and isinstance(res[k], dict):
                res[k].update(v)
    return res


def series(res, metric, key, ch):
    if key not in res[metric]:
        return None
    a = np.array([[np.nan if z is None else z for z in row] for row in res[metric][key]], dtype=float)[:, ch]
    return a * (1000 if res["channels"][ch].startswith("q") else 1)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def rmse_figure(res, m, out, metric_grid=("rmse_lr", "rmse_hr"), vars_=("z500", "t850", "u850", "q700")):
    ci = {c: i for i, c in enumerate(res["channels"])}
    lead = np.array(res["lead_hours"]) / 24
    fig, axes = plt.subplots(len(vars_), 2, figsize=(9, 2.3 * len(vars_)), sharex=True)
    for r, c in enumerate(vars_):
        for col, metric in enumerate(metric_grid):
            ax = axes[r, col]
            style(ax)
            p = series(res, metric, "persistence", ci[c])
            if p is not None:
                ax.plot(lead, p, color=GRAY, lw=1.5, ls="--", label="persistence")
            for key, lab, color, mk in SERIES:
                y = series(res, metric, key.format(m=m), ci[c])
                if y is None or np.all(np.isnan(y)):
                    continue
                ok = ~np.isnan(y)
                ax.plot(lead[ok], y[ok], color=color, lw=2, marker=mk, ms=4, markevery=4, label=lab)
            if metric == "rmse_hr":
                y = series(res, metric, f"LR/{m}+D", ci[c])
                if y is not None:
                    ok = ~np.isnan(y)
                    ax.plot(lead[ok], y[ok], color=COL[0], lw=1.5, ls=":", marker="x", ms=5,
                            label="5.625° core, then D (post-hoc)")
            unit = UNITS[c[0]]
            ax.set_title(f"{c} RMSE ({unit}) vs ERA5 {'5.625°' if metric == 'rmse_lr' else '2.8125°'}",
                         fontsize=9, color=INK, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("lead (days)", fontsize=8, color=INK2)
    h, lab = [], []
    for ax in axes.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def highk_figure(res, m, out, vars_=("z500", "t850", "u850", "q700")):
    ci = {c: i for i, c in enumerate(res["channels"])}
    lead = np.array(res["lead_hours"]) / 24
    fig, axes = plt.subplots(1, len(vars_), figsize=(11, 2.8), sharex=True)
    for ax, c in zip(axes, vars_):
        style(ax)
        ax.axhline(1, color=GRAY, lw=1, ls="--")
        for key, lab, color, mk in SERIES[:4]:
            y = series(res, "highk_ratio_hr", key.format(m=m), ci[c])
            if y is None:
                continue
            ok = ~np.isnan(y)
            ax.plot(lead[ok], y[ok], color=color, lw=2, marker=mk, ms=4, markevery=4, label=lab)
        ax.set_yscale("log")
        ax.set_title(f"{c}: k>32 power / ERA5", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("lead (days)", fontsize=8, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def table(res, metric, keys, leads_h=(6, 24, 72, 120, 240), vars_=HEAD):
    ci = {c: i for i, c in enumerate(res["channels"])}
    li = [res["lead_hours"].index(h) for h in leads_h if h in res["lead_hours"]]
    lines = ["| 변수 | 실험 | " + " | ".join(f"{res['lead_hours'][i]} h" for i in li) + " |",
             "|---|---|" + "---|" * len(li)]
    for c in vars_:
        for j, k in enumerate(keys):
            y = series(res, metric, k, ci[c])
            if y is None:
                continue
            cells = ["–" if np.isnan(y[i]) else f"{y[i]:.3g}" for i in li]
            lines.append(f"| {c if j == 0 else ''} | {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="docs/figures/coupled")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = merge(a.results)
    models = sorted({k.split("/")[1] for k in res["rmse_hr"] if k.count("/") >= 1 and not k.endswith("+D")})
    md = [f"초기시각 {res['n_ics']}개 (2018), 앙상블 {res['n_ens']}, mesh {res['mesh_hr']}. q는 g/kg.\n"]
    for m in models:
        rmse_figure(res, m, os.path.join(a.out, f"rmse_{m}.png"))
        highk_figure(res, m, os.path.join(a.out, f"highk_{m}.png"))
        keys = ["persistence", f"LR/{m}", f"D/{m}/inc", f"D/{m}", f"bilin/{m}", f"oracle/{m}"]
        md += [f"### {m}: RMSE vs ERA5 5.625°\n", table(res, "rmse_lr", keys), ""]
        keys = ["persistence", f"LR/{m}", f"LR/{m}+D", f"D/{m}", f"bilin/{m}", f"oracle/{m}"]
        md += [f"### {m}: RMSE vs ERA5 2.8125°\n", table(res, "rmse_hr", keys), ""]
        keys = [f"LR/{m}+D", f"D/{m}", f"bilin/{m}", f"oracle/{m}"]
        md += [f"### {m}: 작은 스케일 성분 x − up(U x)의 RMSE (2.8125°)\n", table(res, "rmse_fine_hr", keys), ""]
        md += [f"### {m}: CRPS (2.8125°, 앙상블)\n", table(res, "crps_hr", [f"LR/{m}+D", f"D/{m}"]), ""]
        md += [f"### {m}: 앙상블 산포 (2.8125°)\n", table(res, "spread_hr", [f"LR/{m}+D", f"D/{m}"]), ""]
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
