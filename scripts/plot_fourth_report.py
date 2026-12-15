"""Figures of the §44–45 report (the two-manifold core next to the vertex core), one per section.

    python scripts/plot_fourth_report.py OUT_DIR

Reads docs/results/weak/ (operators.json, operators_vertex.json, rest.json, jw_steady.json) and docs/results/fourth/
(jw.json, jw_wave_corer.json, forecast6.json, forecast6_corer.json) and writes fig_ops, fig_rest, fig_jw,
fig_fourth_jw and fig_fourth_fc (.png) into OUT_DIR.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FONT = "/tmp/v6doc/NanumGothic.ttf"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DUAL, VERTEX = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated: CVD ΔE 26.6)
RAMP = {"0": INK2, "0.02": "#84b9f3", "0.1": "#338ced", "0.3": "#1b64be", "1": "#0e3d7e"}  # Ω₄/Ω, one hue
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return json.load(f)


def style():
    if os.path.exists(FONT):
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=FONT).get_name(), "DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK2, "font.size": 9,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.titlesize": 9.5})


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plain_log(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def label(ax, x, y, text, dy=0.0, color=INK):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center", fontsize=8, color=color)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)


def fig_ops(out):
    d, v = load("docs/results/weak/operators.json")["levels"], load("docs/results/weak/operators_vertex.json")["levels"]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    lv = sorted(d, key=int)
    x = [int(k) for k in lv]
    for a, src, title, rows in (
            (ax[0], d, "(a) 두 다양체 코어 (TRiSK)",
             (("W", "W (Coriolis 재구성)", DUAL, "-", 3), ("KE", "운동 에너지", DUAL, "-", 4), ("DIV", "DIV", DUAL, "-", -5),
              ("CURL", "CURL", INK2, "--", 0), ("GRAD", "GRAD", INK2, "--", 0))),
            (ax[1], v, "(b) 꼭짓점 코어 (cot 연산자)",
             (("LAP_chi", "라플라시안 Δχ", VERTEX, "-", 4), ("DIVFLUX_f_chi", "div(f grad χ)", VERTEX, "-", -6),
              ("J_psi_f", "J(ψ, f)", INK2, "--", 5), ("KE", "운동 에너지, 바람", INK2, "--", -4), ("WIND", None, INK2, "--", 0)))):
        for key, lab, col, ls, dy in rows:
            y = [100 * src[k][key][1] for k in lv]
            a.plot(x, y, color=col, lw=2, ls=ls, marker="o", ms=3.5)
            if lab:
                label(a, x[-1], y[-1], lab, dy)
        plain_log(a)
        a.set_xticks(x)
        a.set_xlim(x[0] - 0.2, x[-1] + 2.8)
        a.set_xlabel("메시 단계 (4 = 지금 격자)")
        a.set_title(title, loc="left")
        tidy(a)
    ax[0].set_ylabel("최대 상대 오차 (%)")
    save(fig, out, "fig_ops.png")


def fig_rest(out):
    from ncore.manifold import SphereMesh

    r = load("docs/results/weak/rest.json")
    st = np.load(os.path.join(ROOT, "data/era5_5p625_daily/static.npz"))
    zs = st["geopotential_at_surface"] / 9.80665
    glat, glon = st["lat"], st["lon"]
    m = SphereMesh.icosahedral(4)
    lat, lon = np.degrees(m.lat), np.degrees(m.lon) % 360
    fig = plt.figure(figsize=(7.4, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    a = fig.add_subplot(gs[0, :])
    for key, lab, col in (("cored", "두 다양체 코어", DUAL), ("corer", "꼭짓점 코어", VERTEX)):
        dd = r[key]["day"]
        y = [max(w) for w in r[key]["max_wind"]]
        a.plot(dd, y, color=col, lw=2, marker="o", ms=3.5)
        label(a, dd[-1], y[-1], lab)
    a.set_xlim(0.6, 12.2)
    a.set_xticks(range(1, 11))
    a.set_ylim(0, 21)
    a.set_xlabel("날")
    a.set_ylabel("가장 큰 가짜 바람 (m/s)")
    a.set_title("(a) 정지 대기의 가장 큰 바람(모든 층, 참값 0)", loc="left")
    tidy(a)
    cmap = matplotlib.colors.ListedColormap(SEQ)
    norm = matplotlib.colors.BoundaryNorm([0, 0.5, 1, 2, 3, 5, 8, 13], cmap.N)
    for j, (key, lab) in enumerate((("cored", "(b) 두 다양체 코어"), ("corer", "(c) 꼭짓점 코어"))):
        a = fig.add_subplot(gs[1, j])
        w = np.asarray(r[key]["final_lowest_wind"])
        sel = (lat > -10) & (lat < 70) & (lon > 30) & (lon < 160)
        sc = a.scatter(lon[sel], lat[sel], c=w[sel], cmap=cmap, norm=norm, s=22, edgecolors="none")
        a.contour(glon, glat, zs, levels=[1500, 3000], colors=[INK2], linewidths=[0.6, 1.0])
        a.set_xlim(30, 160)
        a.set_ylim(-10, 70)
        a.set_aspect(1.0)
        a.set_title(f"{lab}: 10일째 가장 낮은 층 바람", loc="left")
        a.set_xlabel("경도 (°E)")
        if j == 0:
            a.set_ylabel("위도 (°N)")
        a.spines[["top", "right"]].set_visible(False)
    cb = fig.colorbar(sc, ax=fig.axes[1:], orientation="vertical", fraction=0.025, pad=0.02)
    cb.set_label("m/s (선: 지형 1.5, 3 km)", color=INK2)
    fig.subplots_adjust(left=0.08, right=0.9, top=0.95, bottom=0.08, hspace=0.42, wspace=0.12)
    fig.savefig(os.path.join(out, "fig_rest.png"), dpi=200)
    plt.close(fig)


def fig_jw(out):
    s = load("docs/results/weak/jw_steady.json")
    wv = load("docs/results/fourth/jw.json")["wave"]["ratio_0"]
    wc = load("docs/results/fourth/jw_wave_corer.json")["corer"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    a = ax[0]
    for key, lab, col, i, off, ha in (("cored", "두 다양체", DUAL, 8, (-6, 6), "right"),
                                      ("corer", "꼭짓점", VERTEX, 13, (6, -6), "left")):
        dd, y = s[key]["day"][:20], s[key]["ps_l2_hpa"][:20]
        a.plot(dd, y, color=col, lw=2)
        a.annotate(lab, (dd[i], y[i]), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=8)
    a.axhline(1, color=AXIS, lw=1)
    plain_log(a)
    a.set_xticks(range(5, 21, 5))
    a.set_xlabel("날")
    a.set_ylabel("pₛ 오차 L2 (hPa)")
    a.set_title("(a) 균형 제트, 요동 없음", loc="left")
    tidy(a)
    m = np.arange(1, 9)
    for a, steady, wave, title, col in ((ax[1], s["cored"], wv, "(b) 두 다양체, 10일째", DUAL),
                                       (ax[2], s["corer"], wc, "(c) 꼭짓점, 10일째", VERTEX)):
        a.bar(m - 0.2, steady["wave_ps_amp_hpa"][9][:8], width=0.4, color=col, edgecolor="white", lw=1,
              label="요동 없음 (격자 씨앗)")
        a.bar(m + 0.2, wave["wave_ps_amp_hpa"][9][:8], width=0.4, color=INK2, edgecolor="white", lw=1, label="1 m/s 요동")
        a.set_xticks(m)
        a.set_xlabel("동서 파수 m (35–55°N)")
        a.set_ylim(0, 4.6)
        a.set_title(title, loc="left")
        a.legend(frameon=False, fontsize=7, loc="upper left")
        tidy(a)
    ax[1].set_ylabel("pₛ 진폭 (hPa)")
    save(fig, out, "fig_jw.png")


def fig_fourth_jw(out):
    f4 = load("docs/results/fourth/jw.json")
    s = load("docs/results/weak/jw_steady.json")["corer"]
    wc = load("docs/results/fourth/jw_wave_corer.json")["corer"]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for r in ("0", "0.02", "0.1", "1"):
        q = f4["steady"][f"ratio_{r}"]
        ax[0].plot(q["day"], q["ps_l2_hpa"], color=RAMP[r], lw=2, label=f"두 다양체, Ω₄/Ω = {r}")
        q = f4["wave"][f"ratio_{r}"]
        ax[1].plot(q["day"], q["ps_min_nh_hpa"], color=RAMP[r], lw=2)
    ax[0].plot(s["day"][:20], s["ps_l2_hpa"][:20], color=VERTEX, lw=1.6, ls="--", label="꼭짓점 코어")
    ax[1].plot(wc["day"], wc["ps_min_nh_hpa"], color=VERTEX, lw=1.6, ls="--")
    a = ax[0]
    a.axhline(1, color=AXIS, lw=1)
    plain_log(a)
    a.set_xticks(range(5, 21, 5))
    a.set_xlabel("날")
    a.set_ylabel("pₛ 오차 L2 (hPa)")
    a.set_title("(a) 균형 제트, 요동 없음", loc="left")
    a = ax[1]
    a.set_xticks(range(2, 13, 2))
    a.set_xlabel("날")
    a.set_ylabel("북반구 최저 pₛ (hPa)")
    a.set_title("(b) 1 m/s 요동의 경압파", loc="left")
    for a in ax:
        tidy(a)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=7.5,
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, "fig_fourth_jw.png"), dpi=200)
    plt.close(fig)


def fig_fourth_fc(out):
    fc = load("docs/results/fourth/forecast6.json")
    fv = load("docs/results/fourth/forecast6_corer.json")
    days = np.arange(1, 11)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for name, r in (("base", "0"), ("r01", "0.1"), ("r03", "0.3"), ("r1", "1")):
        ax[0].plot(days, fc[name]["rmse_mean"]["z500"], color=RAMP[r], lw=2, marker="o", ms=3,
                   label=f"두 다양체, Ω₄/Ω = {r}")
        ax[1].plot(days, fc[name]["ke_ratio"]["500"]["n6-12"], color=RAMP[r], lw=2)
    ax[0].plot(days, fv["corer"]["rmse_mean"]["z500"], color=VERTEX, lw=1.6, ls="--", marker="o", ms=3,
               label="꼭짓점 코어")
    ax[1].plot(days, fv["corer"]["ke_ratio"]["500"]["n6-12"], color=VERTEX, lw=1.6, ls="--")
    a = ax[0]
    a.set_ylim(0, 1250)
    a.set_ylabel("z500 RMSE (m²/s²)")
    a.set_title("(a) 6개 날짜 평균 오차", loc="left")
    a = ax[1]
    a.axhline(1, color=AXIS, lw=1)
    a.set_ylim(0, 1.1)
    a.set_ylabel("운동 에너지 / 분석장")
    a.set_title("(b) 500 hPa 종관 규모(n 6–12) 에너지", loc="left")
    for a in ax:
        a.set_xticks(days)
        a.set_xlabel("예보일")
        tidy(a)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=7.5,
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, "fig_fourth_fc.png"), dpi=200)
    plt.close(fig)


def main(out):
    os.makedirs(out, exist_ok=True)
    style()
    for f in (fig_ops, fig_rest, fig_jw, fig_fourth_jw, fig_fourth_fc):
        f(out)


if __name__ == "__main__":
    main(sys.argv[1])
