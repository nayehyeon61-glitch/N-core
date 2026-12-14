"""Figure of design.md §37: both manifolds carry variables (TRiSK on A and B) against every variable at A's vertices.

Usage: python scripts/plot_dual_sw.py [--res docs/results/dualsw/jan] [--out docs/results/dualsw/dual_sw.png]"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

AB, AONLY = "#257de0", "#e0631c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"trisk_L6_own": "A·B·마름모 6단계", "vertex_L6_own": "A만 6단계"}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=8)
    ax.set_xlabel(xlabel, fontsize=8.5, color=TEXT2); ax.set_ylabel(ylabel, fontsize=8.5, color=TEXT2)
    ax.tick_params(labelsize=8, colors=TEXT2, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="docs/results/dualsw/jan")
    ap.add_argument("--out", default="docs/results/dualsw/dual_sw.png")
    ap.add_argument("--font", default="/tmp/v6doc/NanumGothic.ttf")
    ap.add_argument("--nu", default="own")
    a = ap.parse_args()
    if os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=a.font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    cmp_ = json.load(open(f"{a.res}/compare.json"))
    runs = {k: json.load(open(f"{a.res}/{k}.json")) for k in (f"trisk_L4_{a.nu}", f"vertex_L4_{a.nu}", "trisk_L4_none", "vertex_L4_none")}
    days = np.arange(0, 11)
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.8))
    fig.subplots_adjust(hspace=0.42, wspace=0.24, left=0.08, right=0.98, top=0.9, bottom=0.07)
    fig.suptitle("두 다양체가 변수를 함께 가질 때 (한 층, 2018-01-15 500 hPa에서 10일, 4단계)", fontsize=13, color=TEXT, x=0.08, ha="left")
    # (a) energy drift, no dissipation
    ax = axs[0, 0]
    for k, lab, col in (("trisk_L4_none", "A·B·마름모 (TRiSK)", AB), ("vertex_L4_none", "A만 (지금 배치)", AONLY)):
        e = np.array(runs[k]["energy"]); ax.plot(days, np.abs(e / e[0] - 1) + 1e-12, color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    style(ax, "(a) 소산 없이 에너지 변화 |ΔE/E| (시간 적분 오차 포함)", "일", "상대 변화 (로그)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    # (b)(c) correlation with the level-6 references, by band, day 10
    for j, ref in enumerate(sorted({k.split(":")[0] for k in cmp_[f"trisk_L4_{a.nu}"]})):
        ax = axs[0, 1] if j == 0 else axs[1, 0]
        bands = ["n1-5", "n6-12", "n13-24", "n25-40"]
        x = np.arange(len(bands))
        for o, (k, lab, col) in enumerate(((f"trisk_L4_{a.nu}", "A·B·마름모", AB), (f"vertex_L4_{a.nu}", "A만", AONLY))):
            vals = [cmp_[k][f"{ref}:{b}"]["corr"][5] for b in bands]
            vals10 = [cmp_[k][f"{ref}:{b}"]["corr"][10] for b in bands]
            ax.bar(x + (o - 0.5) * 0.38, vals, 0.36, color=col, alpha=0.45, label=f"{lab} 5일")
            ax.bar(x + (o - 0.5) * 0.38, vals10, 0.36, color=col, label=f"{lab} 10일")
        ax.set_xticks(x, bands); ax.set_ylim(0, 1.05)
        style(ax, f"({'b' if j == 0 else 'c'}) 소용돌이도 상관 (∇⁴ 자기 격자 3시간), 기준 = {NAME[ref]}", "차수 대역", "상관")
        ax.legend(fontsize=7.5, frameon=True, framealpha=0.9, edgecolor="none", loc="upper right", ncol=2)
    # (d) KE n13–24 / reference by day
    ax = axs[1, 1]
    refs = sorted({k.split(":")[0] for k in cmp_[f"trisk_L4_{a.nu}"]})
    for k, lab, col in ((f"trisk_L4_{a.nu}", "A·B·마름모", AB), (f"vertex_L4_{a.nu}", "A만", AONLY)):
        for r, ls in zip(refs, ("-", "--")):
            ax.plot(days, cmp_[k][f"{r}:n13-24"]["ke"], color=col, lw=2, ls=ls, label=f"{lab} / 기준 {NAME[r]}")
    ax.axhline(1, color="#bdbdbd", lw=1)
    style(ax, "(d) 운동에너지 n 13–24 / 6단계 기준", "일", "비")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    import matplotlib.ticker  # noqa: F401
    main()
