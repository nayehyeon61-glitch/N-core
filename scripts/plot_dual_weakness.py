"""Figure of design.md §35: where the two-manifold core loses at long range, and which suspected faults are not it.

Usage: python scripts/plot_dual_weakness.py [--res docs/results/dualweak] [--out docs/results/dualweak/dual_weakness.png]"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

NEW, OLD, REF = "#257de0", "#f47230", "#191919"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT2); ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT2)
    ax.tick_params(labelsize=8, colors=TEXT2, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def paired(new, old, rng=np.random.default_rng(0), n=4000):
    """RMSE difference of two 48-date runs [48, D] (MSE per date) with a 95 % bootstrap interval over the dates."""
    new, old = np.asarray(new), np.asarray(old)
    d = np.sqrt(new.mean(0)) - np.sqrt(old.mean(0))
    idx = rng.integers(0, len(new), (n, len(new)))
    bs = np.sqrt(new[idx].mean(1)) - np.sqrt(old[idx].mean(1))
    return d, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="docs/results/dualweak")
    ap.add_argument("--out", default="docs/results/dualweak/dual_weakness.png")
    ap.add_argument("--font", default="/tmp/v6doc/NanumGothic.ttf")
    a = ap.parse_args()
    if os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=a.font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    pf = "docs/results/pifield"
    v6 = json.load(open(f"{pf}/eval_2018_v6.json")); cr = json.load(open(f"{pf}/eval_2018_corer.json"))
    v6r = json.load(open(f"{pf}/eval_2018_v6r.json"))
    mm = json.load(open(f"{a.res}/mismatch.json")); ms = json.load(open(f"{a.res}/mesh.json"))
    rf = json.load(open(f"{a.res}/reference_2018-01-15.json"))
    sh_old = json.load(open(f"{pf}/fit_v6.json"))["day_ensemble_share_of_residual"]
    sh_new = json.load(open(f"{pf}/fit_v6r_c1.json"))["day_ensemble_share_of_residual"]

    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.27, left=0.05, right=0.985, top=0.9, bottom=0.07)
    fig.suptitle("이중 격자 코어의 약점: 읽는 해상도(마름모)와 계산하는 해상도(A)가 다르다", fontsize=13, color=TEXT, x=0.05, ha="left")

    # (a) where the long-range loss appears
    ax = axs[0, 0]; days = np.arange(1, 11)
    for lab, new, old, col in (("순수 코어 (corer − 처음 코어)", cr["core"], v6["base"], NEW),
                               ("v6 (core6rx4 − core6x4)", v6r["v6r"], v6["v6"], OLD)):
        d, lo, hi = paired(new["z500_mse_mean_ic"], old["z500_mse_mean_ic"])
        ax.fill_between(days, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(days, d, color=col, lw=2, marker="o", ms=4.5, label=lab)
        ax.annotate(f"{d[-1]:+.0f}", (10, d[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, color=TEXT, va="center")
    ax.axhline(0, color="#9c9c9c", lw=1)
    style(ax, "(a) 10일 손해는 Π+Itô를 얹은 뒤에만 나타난다", "예보 일수", "z500 RMSE 차이 (m²/s², 48일, 95 % 구간)")
    ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.set_xlim(0.6, 10.9)

    # (b) the input's extra small scales disappear within days
    ax = axs[0, 1]
    ke = {k: np.array(v) for k, v in mm["ke"].items()}                  # [dates, days+1, 41]
    band = slice(13, 25)
    for k, lab, col in (("new", "두 다양체 입력 (마름모 1-형식)", NEW), ("old_input", "처음 입력 (P1 + 메시 회전)", OLD)):
        r = ke[k][:, :, band].sum(-1) / ke["analysis"][:, :, band].sum(-1)
        x = np.arange(r.shape[1])
        ax.plot(x, r.mean(0), color=col, lw=2, marker="o", ms=4.5, label=lab)
        ax.vlines(x, r.min(0), r.max(0), color=col, lw=1.2, alpha=0.6)
        for i in (0, 1, 3):
            ax.annotate(f"{r.mean(0)[i]:.2f}", (i, r.mean(0)[i]), xytext=(7, 4), textcoords="offset points", fontsize=8.5, color=TEXT)
    style(ax, "(b) 입력이 읽은 n 13–24 에너지의 1/3이 하루에 사라진다", "일 (메시 상태, 6개 날짜, 세로선 = 범위)",
          "n 13–24 운동에너지 / 같은 날 분석")
    ax.set_ylim(0, 1.12); ax.set_xticks(range(4)); ax.legend(fontsize=8, frameon=False, loc="upper right")

    # (c) the ∇⁴ loss at t = 0 by degree
    ax = axs[0, 2]; n = np.arange(41)
    for k, lab, col in (("new", "두 다양체 입력", NEW), ("old_input", "처음 입력", OLD)):
        L = np.array(mm["loss0"][k]).mean(0)
        ax.plot(n[1:], L[1:], color=col, lw=2, label=f"{lab}: n 13–40 합 {L[13:].sum():.2f} W/m²")
    style(ax, "(c) 첫 순간 ∇⁴가 지우는 운동에너지 (2.6배)", "구면조화 차수 n", "∇⁴ 손실 (W/m², 차수별)")
    ax.legend(fontsize=8, frameon=False, loc="upper right"); ax.set_xlim(1, 40)

    # (d) the Itô exchange that returns the loss
    ax = axs[1, 0]; nn = np.arange(1, len(sh_new) + 1)
    ax.plot(nn, sh_old, color=OLD, lw=2, label="처음 코어 위 v6")
    ax.plot(nn, sh_new, color=NEW, lw=2, label="이중 격자 코어 위, Itô 그대로 (c = 1)")
    ax.axhline(1, color="#9c9c9c", lw=1, ls="--"); ax.axvspan(6, 24, color="#f2f2f2", zorder=0)
    ax.annotate("Itô 대역 n 6–24", (6.5, 3.75), fontsize=8, color=TEXT2)
    ax.annotate("1 = 하루 잔차와 같은 크기", (25.3, 0.62), fontsize=8, color=TEXT2)
    style(ax, "(d) 지워진 만큼 돌려주는 Itô 잡음이 잔차를 넘는다", "구면조화 차수 n", "Itô 앙상블 공분산 / 하루 잔차")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93)); ax.set_ylim(0, 4)

    # (e) the correction itself: barotropic 10-day test against level 5
    ax = axs[1, 1]; bands = ["n1-5", "n6-12", "n13-24", "n25-40"]; xb = np.arange(len(bands)); w = 0.36
    for i, (k, lab, col) in enumerate((("first", "처음 코어 (보정 없음)", OLD), ("corrected_local", "c = 1/(4√3) 보정", NEW))):
        v = [rf["barotropic"][k][b]["corr_with_ref"][-1] for b in bands]
        ax.bar(xb + (i - 0.5) * w, v, w * 0.92, color=col, label=lab)
        for xx, vv in zip(xb + (i - 0.5) * w, v):
            ax.annotate(f"{vv:.2f}", (xx, vv), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(xb); ax.set_xticklabels([b.replace("n", "n ") for b in bands])
    style(ax, "(e) 수송 보정 자체는 10일에도 이득이다 (순압 시험)", "규모 (구면조화 차수)", "10일 흐름함수 상관 (5단계 메시 기준)")
    ax.set_ylim(0, 1.25); ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)

    # (f) the pentagons are not a weak spot
    ax = axs[1, 2]; bins = ms["error_by_pentagon_km"]["bins_km"]; mid = 0.5 * (np.array(bins[:-1]) + np.array(bins[1:]))
    for k, lab, col in (("first", "처음 코어", OLD), ("corrected_local", "보정", NEW)):
        ax.plot(mid, ms["error_by_pentagon_km"][k], color=col, lw=2, marker="o", ms=4.5, label=lab)
    style(ax, "(f) 오각형 12곳 근처도 약점이 아니다", "가장 가까운 오각형까지 거리 (km)", "수송 연산자 상대 오차 (n 6–20)")
    ax.legend(fontsize=8, frameon=False, loc="upper right"); ax.set_ylim(0, 0.24)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
