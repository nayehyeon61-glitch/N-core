"""Figure of design.md §36: the spectral cover over the two manifolds, what it does on the mesh and in the forecast.

Usage: python scripts/plot_spectral_cover.py [--res docs/results/cover] [--out docs/results/cover/spectral_cover.png]"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FIRST, CORR, COVER, COVERE, COVERD = "#e0631c", "#7a7a7a", "#257de0", "#a3307e", "#1f9e6a"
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
    new, old = np.asarray(new), np.asarray(old)
    d = np.sqrt(new.mean(0)) - np.sqrt(old.mean(0))
    idx = rng.integers(0, len(new), (n, len(new)))
    bs = np.sqrt(new[idx].mean(1)) - np.sqrt(old[idx].mean(1))
    return d, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="docs/results/cover")
    ap.add_argument("--out", default="docs/results/cover/spectral_cover.png")
    ap.add_argument("--font", default="/tmp/v6doc/NanumGothic.ttf")
    a = ap.parse_args()
    if os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=a.font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ms = json.load(open(f"{a.res}/mesh.json"))
    tr = json.load(open(f"{a.res}/trial.json"))
    td = json.load(open(f"{a.res}/trial_dissipation.json")) if os.path.exists(f"{a.res}/trial_dissipation.json") else None
    te = json.load(open(f"{a.res}/trial_eta.json")) if os.path.exists(f"{a.res}/trial_eta.json") else None

    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.8))
    fig.subplots_adjust(hspace=0.42, wspace=0.24, left=0.07, right=0.98, top=0.9, bottom=0.07)
    fig.suptitle("스펙트럴 덮개: 미분은 정확해졌지만, 작은 규모를 지우는 것은 수송이 아니라 소산", fontsize=13, color=TEXT,
                 x=0.07, ha="left")

    # (a) transport speed / true by degree
    ax = axs[0, 0]
    ns = sorted(int(n) for n in ms["speed"])
    for key, lab, col in (("first_point", "처음 Jacobian (A)", FIRST), ("corrected_point", "보정 c = 1/(4√3)", CORR),
                          ("cover_cell", "덮개 n ≤ 30", COVER)):
        ax.plot(ns, [ms["speed"][str(n)][key]["speed"] for n in ns], color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.axvline(30, color="#bdbdbd", lw=1, ls="--"); ax.text(30.4, 0.25, "덮개의 끝 n = 30", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 1.08)
    style(ax, "(a) 수송 속도 / 참값 (고체 회전, Y_n^m)", "차수 n", "속도 비")
    ax.legend(fontsize=8, frameon=False, loc="lower left")

    # (b) ∇⁴ damping per day by degree
    ax = axs[0, 1]
    dm = ms["damping"]["per_day"]
    ax.plot(dm["n"], dm["mesh"], color=FIRST, lw=2, label="지금 코어의 ∇⁴ (메시)")
    ax.plot(dm["n"], dm["cover_k"], color=COVERD, lw=2, label=f"덮개가 넘기는 소산 (k = {ms['damping']['k']:g})")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for n in (16, 20, 24):
        i = dm["n"].index(n)
        ax.annotate(f"n {n}: {dm['mesh'][i]:.2f}/일", (n, dm["mesh"][i]), textcoords="offset points", xytext=(-62, 6),
                    fontsize=7.5, color=TEXT2)
    style(ax, "(b) 진폭 감쇠율 (δ 기준; ζ는 그 절반)", "차수 n", "1/일 (로그)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # (c) KE at 500 hPa n13–24 / ERA5 by lead
    ax = axs[1, 0]; days = np.arange(1, 11)
    curves = [("corer", tr, "지금 코어 (corer)", FIRST), ("cover30", tr, "덮개 n ≤ 30 (수송)", COVER)]
    if te:
        curves.append(("cover30eta", te, "덮개 n ≤ 30 (η 항 네 개)", COVERE))
    if td:
        curves.append(("cover30d2", td, "덮개 n ≤ 30 (수송 + 소산)", COVERD))
    for key, src, lab, col in curves:
        ax.plot(days, src[key]["ke_ratio"]["500"]["n13-24"], color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.axhline(1, color="#bdbdbd", lw=1)
    ax.set_ylim(0, 1.15)
    style(ax, "(c) 500 hPa 운동에너지 n 13–24 / ERA5 (6개 날짜)", "예보일", "비")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    # (d) z500 RMSE difference against corer
    ax = axs[1, 1]
    base = tr["corer"]["z500_mse_member_ic"]
    rows = ([("cover30", tr, "덮개 (수송)", COVER)] + ([("cover30eta", te, "덮개 (η 항 네 개)", COVERE)] if te else [])
            + ([("cover30d2", td, "덮개 (수송 + 소산)", COVERD)] if td else []))
    for j, (key, src, lab, col) in enumerate(rows):
        d, lo, hi = paired(src[key]["z500_mse_member_ic"], base)
        x = days + (j - (len(rows) - 1) / 2) * 0.18
        ax.errorbar(x, d, yerr=[d - lo, hi - d], color=col, lw=0, elinewidth=1.4, marker="o", ms=4.5, capsize=0, label=lab)
    ax.axhline(0, color=TEXT2, lw=1)
    style(ax, "(d) z500 RMSE 차이: 지금 코어 대비 (m²/s², 95 % 날짜 부트스트랩)", "예보일", "차이 (음수 = 좋아짐)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
