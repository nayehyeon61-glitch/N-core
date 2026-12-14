"""Figure of design.md §38: the 13-layer core with both manifolds carrying variables, 48 dates of 2018.

    python scripts/plot_sigma_dual.py EVAL.json EVAL_L.json OUT.png

(a) z500 RMSE of the ensemble-free forecast, two-manifold core minus vertex core, by lead day, with the 95 % interval
of the paired difference over the dates (bootstrap of the per-date squared errors); pure cores and with the long-range
conditions of §34. (b) 500 hPa kinetic energy of the forecast over the analysis's, bands n 6–12 and 13–24.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = "/tmp/v6doc/NanumGothic.ttf"
C = {"vertex": "#7a7a7a", "dual": "#257de0", "vertex_l": "#e0631c", "dual_l": "#1f9e6a"}


def font():
    try:
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=FONT).get_name(), "DejaVu Sans"]
    except Exception:  # noqa: BLE001
        pass
    plt.rcParams["axes.unicode_minus"] = False


def paired(r, a, b, seed=0):
    ea, eb = np.asarray(r[a]["z500_mse_mean_ic"]), np.asarray(r[b]["z500_mse_mean_ic"])  # [dates, days]
    d = np.sqrt(eb.mean(0)) - np.sqrt(ea.mean(0))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(ea), len(ea))
        bs.append(np.sqrt(eb[i].mean(0)) - np.sqrt(ea[i].mean(0)))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return d, lo, hi


def main(ev, evl, out):
    font()
    r, rl = json.load(open(ev)), json.load(open(evl))
    days = np.arange(1, len(r["corer"]["rmse_mean"]["z500"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (res, a, b, key, lab) in ((r, "corer", "cored", "dual", "순수 코어"), (rl, "corel", "coredl", "dual_l", "장기 조건(§34)")):
        d, lo, hi = paired(res, a, b)
        ax[0].fill_between(days, lo, hi, color=C[key], alpha=0.18, lw=0)
        ax[0].plot(days, d, color=C[key], lw=2, marker="o", ms=4, label=lab)
    ax[0].axhline(0, color="#7a7a7a", lw=1)
    ax[0].set_xlabel("예보일")
    ax[0].set_ylabel("z500 RMSE 차이 (m²/s²), 두 다양체 − 꼭짓점")
    ax[0].set_title("(a) 두 다양체 코어 − 꼭짓점 코어, 48개 날짜, 95 % 구간", fontsize=10)
    ax[0].legend(frameon=False, fontsize=9)
    for (res, name, key, lab) in ((r, "corer", "vertex", "꼭짓점 (corer)"), (r, "cored", "dual", "두 다양체 (cored)"),
                                  (rl, "corel", "vertex_l", "꼭짓점 + 장기 조건"), (rl, "coredl", "dual_l", "두 다양체 + 장기 조건")):
        ke = res[name]["ke_ratio"]["500"]
        ax[1].plot(days, ke["n6-12"], color=C[key], lw=2, label=lab + ", n 6–12")
        ax[1].plot(days, ke["n13-24"], color=C[key], lw=2, ls="--")
    ax[1].axhline(1, color="#7a7a7a", lw=1)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("예보일")
    ax[1].set_ylabel("500 hPa 운동 에너지 / 분석장")
    ax[1].set_title("(b) 실선 n 6–12, 점선 n 13–24", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.grid(alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:4])
