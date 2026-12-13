"""Figure of design.md §34: where the mesh division still shows at day 10, and what the long-range conditions add.

    python scripts/plot_longrange.py --out docs/results/longrange/longrange.png
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_partition import AQUA, BLUE, GRAY, GRID, ORANGE, TEXT, TEXT2  # noqa: E402

LEADS = (1, 3, 5, 7, 10)


def frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xticks(LEADS)


def main():
    ap = argparse.ArgumentParser()
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "results", "longrange")
    ap.add_argument("--base", default=os.path.join(here, "diag_2018_48.json"))
    ap.add_argument("--cond", default=os.path.join(here, "diag_2018_48_conditions.json"))
    ap.add_argument("--out", default=os.path.join(here, "longrange.png"))
    ap.add_argument("--font", default="/tmp/v6doc/NanumGothic.ttf")
    a = ap.parse_args()
    if os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=a.font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    B, C = json.load(open(a.base)), json.load(open(a.cond))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=200, gridspec_kw={"wspace": 0.26})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.2)

    # (a) anomaly correlation of z500: colour = partition, dash = pure core / v6
    rows = (("old", "기존 분할, 순수 코어", GRAY, (0, (4, 2.5))), ("corer", "두 다양체, 순수 코어", BLUE, (0, (4, 2.5))),
            ("v6old", "기존 분할, v6 (4멤버 평균)", GRAY, "-"), ("v6r", "두 다양체, v6 (4멤버 평균)", BLUE, "-"))
    for k, name, col, ls in rows:
        y = [B[f"z500_d{d}"][k]["acc"] for d in LEADS]
        ax.plot(LEADS, y, color=col, lw=2, ls=ls, marker="o", ms=5.5, mec="white", mew=1.2, label=name, zorder=3)
    for d in (7, 10):  # the gain that is left at the long leads
        y0, y1 = B[f"z500_d{d}"]["v6old"]["acc"], B[f"z500_d{d}"]["v6r"]["acc"]
        ax.annotate(f"+{y1 - y0:.2f}", (d, y1), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
    frame(ax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("예보 일수", fontsize=8.5, color=TEXT2)
    ax.set_ylabel("z500 상관 (ACC)", fontsize=8.5, color=TEXT2)
    ax.set_title("(a) 분할의 효과는 10일에도 상관에 남는다", fontsize=10, color=TEXT, loc="left", pad=10)
    leg = ax.legend(fontsize=8.5, frameon=False, loc="lower left", handlelength=3.2)
    for t in leg.get_texts():
        t.set_color(TEXT)

    # (b) what the conditions add on the two-manifold pure core: paired z500 RMSE change with its interval
    P = C["paired_vs_corer"]
    series = (("corel", "붙이기: 뚜껑 흡수층 + 지표 결합 (13층)", ORANGE, -0.22), ("corer17", "나누기: 75–275 hPa 층을 둘로 (17층, 건조 대류 조절)", AQUA, 0.0),
              ("corel17", "둘 다 (17층)", BLUE, 0.22))
    bx.axhline(0, color=TEXT2, lw=0.8, zorder=2)
    for k, name, col, off in series:
        if k not in P["z500_d1"]:
            continue
        m = np.array([P[f"z500_d{d}"][k]["mean"] for d in LEADS])
        lo = np.array([P[f"z500_d{d}"][k]["lo"] for d in LEADS])
        hi = np.array([P[f"z500_d{d}"][k]["hi"] for d in LEADS])
        x = np.array(LEADS) + off
        bx.errorbar(x, m, yerr=[m - lo, hi - m], color=col, lw=2, marker="o", ms=5.5, mec="white", mew=1.2, capsize=2.5,
                    elinewidth=1.2, label=name, zorder=3)
        left = off < 0  # the first series' end label goes to the left, clear of the neighbours' intervals
        bx.annotate(f"{m[-1]:+.0f}", (x[-1], m[-1]), xytext=(-9, 13) if left else (7, -3), textcoords="offset points",
                    ha="right" if left else "left", fontsize=8.5, color=TEXT)
    frame(bx)
    bx.set_xlim(0.3, 11.3)
    bx.set_xlabel("예보 일수 (막대: 48개 초기일의 95 % 구간)", fontsize=8.5, color=TEXT2)
    bx.set_ylabel("z500 RMSE 변화 (m²/s², 아래가 좋음)", fontsize=8.5, color=TEXT2)
    bx.set_title("(b) 조건을 더하면: 두 다양체 순수 코어 대비", fontsize=10, color=TEXT, loc="left", pad=10)
    leg = bx.legend(fontsize=8.5, frameon=False, loc="lower left", handlelength=2.4)
    for t in leg.get_texts():
        t.set_color(TEXT)
    fig.text(0.065, 0.035, "2018년 48개 초기일, 5.6°. 기후값은 2014–2017년 날짜별 평균. 신경망 없음.", fontsize=8, color=TEXT2, ha="left")
    fig.savefig(a.out, facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
