"""Figure of the day-10 loop (design.md §49): z500 RMSE by lead of the start and the best runs, the day-10 z500 RMSE
after each step, and the date-mean error maps of z500 and u250 at day 10 of one run.

    python scripts/plot_d10loop.py OUT.png STEPS.json MAP_RESULT.json MAP_MEAN.npy [MAP_NAME]

STEPS.json: {"lines": [[label, diag.json, name], ...], "bars": [[label, diag.json, name], ...]} where diag.json is an
output of scripts/longrange_diag.py and name a run in it. Data directory: $NCORE_DATA or data/era5_5p625_daily."""
import datetime as dt
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

D = os.environ.get("NCORE_DATA", "data/era5_5p625_daily")
VARS, L = ("u", "v", "t", "z", "q"), 13
LEADS = (1, 3, 5, 7, 10)
SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1–3 (validated all-pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def mean_error(result, mean, var, p, lead):
    st = np.load(f"{D}/static.npz")
    lev = list(st["levels"])
    dates = json.load(open(result))["meta"]["dates"]
    doy = [(dt.date.fromisoformat(d) - dt.date(2018, 1, 1)).days for d in dates]
    F = np.load(mean, mmap_mode="r")
    a = np.load(f"{D}/2018/{var}.npy", mmap_mode="r")
    c = VARS.index(var) * L + lev.index(p)
    T = np.stack([np.asarray(a[d + lead, lev.index(p)], np.float64) for d in doy])
    return (np.asarray(F[:, lead - 1, c], np.float64) - T).mean(0), st


def main():
    out, steps, result, mean = sys.argv[1:5]
    map_name = sys.argv[5] if len(sys.argv) > 5 else "c1"
    S = json.load(open(steps))
    font = os.environ.get("NCORE_FONT", "/tmp/v6doc/NanumGothic.ttf")
    if os.path.exists(font):
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.unicode_minus": False})
    base = os.path.dirname(os.path.abspath(steps))
    fig = plt.figure(figsize=(11, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.38, wspace=0.5)

    ax = fig.add_subplot(gs[0, 0])
    clim, ends = None, []
    for (label, f, name), col in zip(S["lines"], SERIES):
        d = json.load(open(os.path.join(base, f)))
        y = [d[f"z500_d{k}"][name]["rmse"] for k in LEADS]
        clim = [d[f"z500_d{k}"]["clim"] for k in LEADS]
        ax.plot(LEADS, y, color=col, lw=2, marker="o", ms=4, label=label)
        ends.append(y[-1])
    pos = sorted(ends)  # end labels spread to at least 32 units apart
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + 32)
    for v, yp in zip(sorted(ends), pos):
        ax.annotate(f"{v:.0f}", (LEADS[-1], v), xytext=(LEADS[-1] + 0.35, yp), va="center", color=TEXT, fontsize=8)
    ax.plot(LEADS, clim, color=TEXT2, lw=1.2, ls="--", label="기후값")
    ax.set_xticks(LEADS)
    ax.set_xlabel("예보일")
    ax.set_ylabel("z500 RMSE (m²/s²)")
    ax.set_title("(a) 리드별 z500 오차, 48개 날짜(2018)", loc="left", color=TEXT)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(0.6, 11.2)

    ax = fig.add_subplot(gs[0, 1])
    labels, vals = [], []
    for label, f, name in S["bars"]:
        d = json.load(open(os.path.join(base, f)))
        labels.append(label)
        vals.append(d["z500_d10"][name]["rmse"])
        clim10 = d["z500_d10"]["clim"]
    yy = np.arange(len(vals))[::-1]
    ax.barh(yy, vals, height=0.62, color=SERIES[0], edgecolor="white", linewidth=2)
    for y, v in zip(yy, vals):
        ax.text(v + 6, y, f"{v:.0f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(clim10, color=TEXT2, ls="--", lw=1.2)
    ax.text(clim10 - 4, yy[-1] - 0.75, f"기후값 {clim10:.0f}", ha="right", fontsize=8, color=TEXT2)
    ax.set_ylim(yy[-1] - 1.0, yy[0] + 0.5)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(700, max(vals) + 45)
    ax.set_xlabel("z500 10일 RMSE (m²/s²)")
    ax.set_title("(b) 단계별 10일 z500 오차", loc="left", color=TEXT)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    for j, (var, p, unit, lim, title) in enumerate((("z", 500, "m²/s²", 1300, "z500"), ("u", 250, "m/s", 16, "u250"))):
        m, st = mean_error(result, mean, var, p, 10)
        lat, lon = st["lat"], st["lon"]
        ax = fig.add_subplot(gs[1, j])
        lon2 = np.concatenate([lon, [360.0]])
        m2 = np.concatenate([m, m[:, :1]], 1)
        pc = ax.pcolormesh(lon2, lat, m2, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        lsm = np.concatenate([st["land_sea_mask"], st["land_sea_mask"][:, :1]], 1)
        ax.contour(lon2, lat, lsm, levels=[0.5], colors=TEXT2, linewidths=0.6)
        ax.set_xlim(0, 360)
        ax.set_ylim(-90, 90)
        ax.set_xticks(range(0, 361, 60))
        ax.set_yticks(range(-60, 61, 30))
        ax.set_title(f"({'cd'[j]}) {map_name}의 10일 평균 오차, {title}", loc="left", color=TEXT)
        cb = fig.colorbar(pc, ax=ax, orientation="horizontal", pad=0.12, fraction=0.06, aspect=40)
        cb.set_label(f"예보 − ERA5 ({unit}), 48개 날짜 평균", color=TEXT2)
        cb.outline.set_visible(False)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
