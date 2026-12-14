"""Figure of design.md §39: complex partners of the two manifolds, one layer, against the ∇⁴ sink.

    python scripts/plot_partner_sw.py JAN_DIR JUL_DIR OUT.png

Per month: correlation of the n 13–24 vorticity with the level-6 references (mean over the references) minus that of
the ∇⁴ run, by day. Memory 2 / 6 / 24 h in one hue (light → dark); the complex and quaternion partners; the control
"weak" (no memory, the complex partner's damping of steady motions) dashed grey.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/tmp/v6doc/NanumGothic.ttf"
SERIES = [("memory2", "기억 2시간", "#9cc3f0", "-"), ("memory", "기억 6시간", "#257de0", "-"),
          ("memory24", "기억 24시간", "#174f8f", "-"), ("complex", "복소 회전 (Ω = |f|)", "#e0631c", "-"),
          ("quaternion", "사원수 (A*↔B*)", "#a3307e", ":"), ("weak", "대조군: 기억 없음, 같은 세기", "#7a7a7a", "--")]


def corr(c, name, band="n13-24"):
    rows = [v["corr"] for k, v in c[name].items() if k.endswith(band)]
    return np.mean(np.asarray(rows), 0)


def main(jan, jul, out):
    try:
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=FONT).get_name(), "DejaVu Sans"]
    except Exception:  # noqa: BLE001
        pass
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, (d, title) in zip(ax, ((jan, "2018-01-15"), (jul, "2018-07-15"))):
        c = json.load(open(os.path.join(d, "compare.json")))
        base = corr(c, "own")
        days = np.arange(len(base))
        for name, lab, col, ls in SERIES:
            a.plot(days[1:], (corr(c, name) - base)[1:], color=col, ls=ls, lw=2, label=lab)
        a.axhline(0, color="#7a7a7a", lw=1)
        a.set_title(f"{title}: n 13–24 소용돌이도 상관, ∇⁴ 대비", fontsize=10)
        a.set_xlabel("예보일")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25, lw=0.6)
    ax[0].set_ylabel("상관 차이 (레벨 6 기준)")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:4])
