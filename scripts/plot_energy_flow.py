"""Figure of design.md §39.1: where the kinetic energy of the 13-layer cores goes (6 dates).

    python scripts/plot_energy_flow.py SUMMARY.json OUT.png

(a) Budget of the whole spectrum (W/m², every σ layer, mass-weighted): loss to ∇⁴, loss to the column (surface drag),
and what the dynamics adds (conversion from potential energy); vertex core dashed, two-manifold core solid.
(b) Kinetic energy over the analysis's by band, day 1 and day 10.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/tmp/v6doc/NanumGothic.ttf"
TERMS = [("loss_hyper", "∇⁴ 손실", "#a3307e"), ("loss_column", "지면 마찰 손실", "#e0631c"),
         ("dynamics", "위치 → 운동 에너지 전환", "#1f9e6a")]


def main(path, out):
    try:
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=FONT).get_name(), "DejaVu Sans"]
    except Exception:  # noqa: BLE001
        pass
    plt.rcParams["axes.unicode_minus"] = False
    r = json.load(open(path))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9))
    for key, lab, col in TERMS:
        for core, ls, cl in (("corer", "--", "꼭짓점"), ("cored", "-", "두 다양체")):
            y = np.asarray(r[core]["all"][key])
            x = np.arange(len(y)) if key != "dynamics" else np.arange(1, len(y) + 1) - 0.5
            ax[0].plot(x, y, color=col, ls=ls, lw=2, label=f"{lab} ({cl})")
    ax[0].set_xlabel("예보일")
    ax[0].set_ylabel("W/m² (모든 층, 6개 날짜 평균)")
    ax[0].set_title("(a) 운동 에너지 예산: 실선 두 다양체 코어, 점선 꼭짓점 코어", fontsize=10)
    ax[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    bands = ["n1-5", "n6-12", "n13-24"]
    xb = np.arange(len(bands))
    w = 0.2
    for i, (core, day, col, lab) in enumerate((("corer", 1, "#c4c4c4", "꼭짓점 1일"), ("corer", 10, "#7a7a7a", "꼭짓점 10일"),
                                               ("cored", 1, "#9cc3f0", "두 다양체 1일"), ("cored", 10, "#257de0", "두 다양체 10일"))):
        v = [r[core][b]["ke_ratio"][day] for b in bands]
        ax[1].bar(xb + (i - 1.5) * w, v, w * 0.9, color=col, label=lab)
        for xx, vv in zip(xb + (i - 1.5) * w, v):
            ax[1].text(xx, vv + 0.015, f"{vv:.2f}", ha="center", fontsize=7)
    ax[1].axhline(1, color="#7a7a7a", lw=1)
    ax[1].set_xticks(xb, ["n 1–5", "n 6–12", "n 13–24"])
    ax[1].set_ylabel("운동 에너지 / 분석장")
    ax[1].set_title("(b) 규모별로 남은 운동 에너지", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax[1].set_ylim(0, 1.12)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25, lw=0.6, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
