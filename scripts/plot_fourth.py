"""Figure of design.md §44–45: three weak points of the two-manifold core, and the rotation through the fourth direction.

    python scripts/plot_fourth.py docs/results/weak docs/results/fourth OUT.png

Top row (§44): (a) the largest error of the C-grid operators by mesh level, (b) the largest spurious wind of a stratified
atmosphere at rest over the real orography, (c) the surface-pressure error of the balanced Jablonowski–Williamson jet.
Bottom row (§45, the two-manifold core with the rotation Ω₄ in the plane of the polar axis and the fourth direction):
(d) the same balanced jet, (e) the deepest low of the physical baroclinic wave (the jet with JW06's 1 m/s bump),
(f) z500 RMSE of six real forecasts of 2018.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402

FONT = "/tmp/v6doc/NanumGothic.ttf"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DUAL, VERTEX = "#257de0", "#f47230"  # categorical slots 1, 2
RAMP = {"0": INK2, "0.02": "#84b9f3", "0.1": "#338ced", "0.3": "#1b64be", "1": "#0e3d7e"}  # Ω₄/Ω: control, then one hue


def font():
    try:
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=FONT).get_name(), "DejaVu Sans"]
    except Exception:  # noqa: BLE001
        pass
    plt.rcParams.update({"axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS})


def plain_log(ax):
    """A log axis with plain tick labels (0.1, 1, 10): the mathtext minus has no glyph in the Korean font."""
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def end_label(ax, x, y, text, dy=0.0, **kw):
    ax.annotate(text, (x, y), xytext=(5, dy), textcoords="offset points", va="center", fontsize=8, color=INK, **kw)


def main(weak, fourth, out):
    font()
    ops = json.load(open(os.path.join(weak, "operators.json")))["levels"]
    rest = json.load(open(os.path.join(weak, "rest.json")))
    jw = json.load(open(os.path.join(weak, "jw_steady.json")))
    f4 = json.load(open(os.path.join(fourth, "jw.json")))
    fc = json.load(open(os.path.join(fourth, "forecast6.json")))
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 8.2))

    a = ax[0, 0]  # (a) the largest error by level
    lv = sorted(ops, key=int)
    x = [int(k) for k in lv]
    for name, lab, col, ls, dy in (("W", "W (Coriolis 접선 재구성)", DUAL, "-", 4), ("KE", "운동 에너지", DUAL, "-", 3),
                                   ("DIV", "DIV", DUAL, "-", -6), ("CURL", "CURL (1차 수렴)", INK2, "--", 0),
                                   ("GRAD", "GRAD (2차 수렴)", INK2, "--", 0)):
        y = [100 * ops[k][name][1] for k in lv]
        a.plot(x, y, color=col, lw=2, ls=ls, marker="o", ms=4.5)
        end_label(a, x[-1], y[-1], lab, dy)
    plain_log(a)
    a.set_xticks(x)
    a.set_xlim(x[0] - 0.2, x[-1] + 2.6)
    a.set_xlabel("메시 단계 (4단계 = 지금 격자, 2,562 꼭짓점)")
    a.set_ylabel("최대 상대 오차 (%)")
    a.set_title("(a) 연산자의 최대 오차: 실선 셋은 세분해도 줄지 않는다", fontsize=10, loc="left")

    a = ax[0, 1]  # (b) the atmosphere at rest
    for key, lab, col in (("cored", "두 다양체 코어", DUAL), ("corer", "꼭짓점 코어", VERTEX)):
        d, y = rest[key]["day"], [max(v) for v in rest[key]["max_wind"]]  # over the layers
        a.plot(d, y, color=col, lw=2, marker="o", ms=4.5)
        end_label(a, d[-1], y[-1], lab)
    a.set_xlim(0.6, 13.2)
    a.set_xticks(range(1, 11))
    a.set_ylim(0, 21)
    a.set_xlabel("날")
    a.set_ylabel("가장 큰 가짜 바람 (m/s), 참값 0")
    a.set_title("(b) 실제 지형 위 정지 대기: 티베트에서 바람이 자란다", fontsize=10, loc="left")

    a = ax[0, 2]  # (c) the balanced jet
    for key, lab, col in (("cored", "두 다양체 코어", DUAL), ("corer", "꼭짓점 코어", VERTEX)):
        d, y = jw[key]["day"][:20], jw[key]["ps_l2_hpa"][:20]
        a.plot(d, y, color=col, lw=2)
        i, off, ha = (8, (-7, 6), "right") if key == "cored" else (13, (8, -6), "left")  # where the curves are apart
        a.annotate(lab, (d[i], y[i]), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=8, color=INK)
    a.axhline(1, color=AXIS, lw=1)
    a.text(0.6, 1.12, "1 hPa", fontsize=8, color=INK2)
    plain_log(a)
    a.set_xlim(0.5, 20.5)
    a.set_xticks(range(5, 21, 5))
    a.set_xlabel("날")
    a.set_ylabel("지면 기압 오차 L2 (hPa)")
    a.set_title("(c) 균형 잡힌 제트: 격자의 씨앗으로 7일에 무너진다(꼭짓점 12일)", fontsize=10, loc="left")

    a = ax[1, 0]  # (d) the balanced jet with the fourth rotation
    for r, dy in (("0", 6), ("0.02", -6), ("0.1", 5), ("1", 0)):
        s = f4["steady"][f"ratio_{r}"]
        a.plot(s["day"], s["ps_l2_hpa"], color=RAMP[r], lw=2)
        end_label(a, s["day"][-1], s["ps_l2_hpa"][-1], "Ω₄/Ω = " + r + (" (대조)" if r == "0" else ""), dy)
    a.axhline(1, color=AXIS, lw=1)
    plain_log(a)
    a.set_xlim(0.5, 26.5)
    a.set_xticks(range(5, 21, 5))
    a.set_xlabel("날")
    a.set_ylabel("지면 기압 오차 L2 (hPa)")
    a.set_title("(d) 넷째 회전: Ω₄ = Ω이면 무너짐이 7일 → 15일", fontsize=10, loc="left")

    a = ax[1, 1]  # (e) the physical wave
    for r, lab in (("0", None), ("0.02", None), ("0.1", "Ω₄/Ω = 0, 0.02, 0.1 (겹침)"), ("1", "Ω₄/Ω = 1")):
        s = f4["wave"][f"ratio_{r}"]
        a.plot(s["day"], s["ps_min_nh_hpa"], color=RAMP[r], lw=2)
        if lab:
            end_label(a, s["day"][-1], s["ps_min_nh_hpa"][-1], lab, 4 if r != "1" else 0)
    a.set_xlim(0.5, 17.5)
    a.set_xticks(range(2, 13, 2))
    a.set_ylim(950, 1003)
    a.set_xlabel("날")
    a.set_ylabel("북반구 최저 지면 기압 (hPa)")
    a.set_title("(e) 그러나 진짜 경압파(1 m/s 요동)도 자라지 못한다", fontsize=10, loc="left")

    a = ax[1, 2]  # (f) six real forecasts
    days = np.arange(1, 11)
    for name, r, dy in (("base", "0", 0), ("r01", "0.1", 4), ("r03", "0.3", 5), ("r1", "1", -9)):
        y = fc[name]["rmse_mean"]["z500"]
        a.plot(days, y, color=RAMP[r], lw=2, marker="o", ms=4.5)
        end_label(a, days[-1], y[-1], "Ω₄/Ω = " + r + (" (대조)" if r == "0" else ""), dy)
    a.set_xlim(0.6, 13.4)
    a.set_xticks(days)
    a.set_ylim(0, 1250)
    a.set_xlabel("예보일")
    a.set_ylabel("z500 RMSE (m²/s²)")
    a.set_title("(f) 실제 예보 6개 날짜: 넷째 회전이 클수록 나빠진다", fontsize=10, loc="left")

    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    fig.text(0.008, 0.985, "위: 두 다양체 코어의 새 약점 세 가지 (§44)", fontsize=11, va="top")
    fig.text(0.008, 0.497, "아래: 4차원 회전(극축–넷째 방향 평면)의 2-형식을 더한 두 다양체 코어 (§45)", fontsize=11, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3.2)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:4])
