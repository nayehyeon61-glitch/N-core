"""Figure of design.md §29: uniform, learned static, connectivity-changing and state-following partitions; the
equidistribution functional of each monitor (2017) and the forecast error against the uniform partition (2018 trial).

    python scripts/plot_partition.py --runs /home/user/runs/partition --out docs/results/partition/partition.png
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
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.manifold import SphereMesh  # noqa: E402
from ncore.manifold.partition import load_partition  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
RAMP = LinearSegmentedColormap.from_list("blue", ["#e4f0fe", "#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"])


def view_matrix(lon0, lat0):
    lo, la = np.deg2rad(lon0), np.deg2rad(lat0)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])                       # east at the view centre → x of the picture
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])   # north → y
    c = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])     # out of the picture
    return np.stack([e, n, c])


def draw_mesh(ax, mesh, R, title, norm, ref_area, mark_valence=False):
    xyz = np.asarray(mesh.xyz, dtype=np.float64) / mesh.radius
    faces = np.asarray(mesh.faces)
    p = xyz @ R.T
    tri = p[faces]                                                      # [F, 3, 3]
    vis = tri[:, :, 2].mean(1) > 0.02
    a = np.asarray(mesh.mass, dtype=np.float64)
    dens = (ref_area / a)[faces].mean(1)                                # vertex density relative to the uniform partition
    pc = PolyCollection(tri[vis][:, :, :2], array=dens[vis], cmap=RAMP, norm=norm, edgecolors="white", linewidths=0.35)
    ax.add_collection(pc)
    for lat in (0, 30, 60):                                             # parallels for orientation
        lon = np.deg2rad(np.linspace(-180, 180, 361))
        q = np.stack([np.cos(np.deg2rad(lat)) * np.cos(lon), np.cos(np.deg2rad(lat)) * np.sin(lon),
                      np.full_like(lon, np.sin(np.deg2rad(lat)))], 1) @ R.T
        q[q[:, 2] < 0] = np.nan
        ax.plot(q[:, 0], q[:, 1], color=TEXT, lw=0.7, alpha=0.55)
        k = np.nanargmin(np.where(np.isnan(q[:, 0]), np.inf, np.abs(q[:, 0] + 0.02)))
        ax.text(q[k, 0], q[k, 1] + 0.015, rf"${lat}^{{\circ}}$N" if lat else "적도", fontsize=7, color=TEXT, ha="center", va="bottom")
    if mark_valence:
        val = np.bincount(faces.ravel(), minlength=len(xyz))
        for v, mk, col in ((5, "o", ORANGE), (7, "^", TEXT)):
            s = (val == v) & (p[:, 2] > 0.02)
            ax.scatter(p[s, 0], p[s, 1], s=16, marker=mk, color=col, zorder=3, linewidths=0)
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec=GRAY, lw=0.6))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    return pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/home/user/runs/partition")
    ap.add_argument("--results", default="docs/results/partition")
    ap.add_argument("--out", default="docs/results/partition/partition.png")
    ap.add_argument("--font", default="/tmp/v6doc/NanumGothic.ttf")
    ap.add_argument("--date", default="2018-01-01")
    a = ap.parse_args()
    if os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=a.font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    base = SphereMesh.icosahedral(4)
    ref_area = float(np.asarray(base.mass).mean())
    R = view_matrix(-30.0, 32.0)
    norm = LogNorm(0.55, 1.9)
    fig = plt.figure(figsize=(13.6, 8.0), dpi=200)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.78], hspace=0.22, wspace=0.06, left=0.035, right=0.985, top=0.955, bottom=0.085)
    meshes = [
        (base, "(a) 균일 분할: 정이십면체를 4번 나눈 것", False),
        (load_partition(os.path.join(a.runs, "warp_p033.npz")), "(b) 고정 학습 분할: 꼭짓점만 옮김", False),
        (load_partition(os.path.join(a.runs, "cvt_p050.npz")), "(c) 연결도 바꾼 분할: 5각(●)·7각(▲) 꼭짓점", True),
        (load_partition(os.path.join(a.runs, "state", f"{a.date}.npz")), f"(d) {a.date} 상태로 신경 연산자가 준 분할", False),
    ]
    for i, (m, title, mark) in enumerate(meshes):
        pc = draw_mesh(fig.add_subplot(gs[0, i]), m, R, title, norm, ref_area, mark)
    cax = fig.add_axes([0.36, 0.505, 0.28, 0.012])
    cb = fig.colorbar(pc, cax=cax, orientation="horizontal", ticks=[0.6, 0.8, 1.0, 1.25, 1.6])
    cb.ax.set_xticklabels(["0.6", "0.8", "1 (균일)", "1.25", "1.6"], fontsize=7.5, color=TEXT2)
    cb.outline.set_visible(False)
    cb.ax.set_title("꼭짓점 밀도 (균일 분할 = 1, 진할수록 삼각형이 작음)", fontsize=8, color=TEXT2, pad=3)

    # (e) the functional of each monitor on the held-out year
    mon = json.load(open(os.path.join(a.results, "monitor_2017.json")))["E"]
    ax = fig.add_subplot(gs[1, 0:2].subgridspec(1, 2, width_ratios=[0.82, 1.0])[0, 1])
    rows = [("균일 분할", 1.0, GRAY), ("에너지가 큰 곳만 촘촘히 (그날의 운동에너지)", mon["energy_alone"]["test"], GRAY),
            ("고정 분할 (오차 밀도, 최적화)", mon["static_opt"]["test"], BLUE), ("달마다 다른 고정 분할", mon["monthly_opt"]["test"], BLUE),
            ("신경 연산자: 그날의 상태 → 밀도", mon["operator"]["test"], ORANGE),
            ("상한: 그날의 오차를 미리 안다면", mon["oracle_opt"]["test"], GRAY)]
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, col) in zip(y, rows):                              # dots, not bars: the scale does not start at 0
        ax.plot([v, 1.0], [yy, yy], color=GRID, lw=2.0, zorder=1)
        ax.scatter([v], [yy], s=70, color=col, zorder=3, linewidths=0)
        ax.text(v - 0.008, yy, f"{v:.3f}", va="center", ha="right", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=TEXT)
    ax.set_xlim(0.72, 1.02)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("오차 범함수 E (균일 = 1, 낮을수록 좋음)\n2017년, 학습에 쓰지 않은 해", fontsize=8, color=TEXT2, linespacing=1.6)
    fig.text(0.035, 0.455, "(e) 밀도를 정하는 규칙에 따른 하루 예측 오차의 기대값", fontsize=9.5, color=TEXT, ha="left", va="bottom")
    ax.tick_params(axis="x", labelsize=7.5, colors=TEXT2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)

    # (f) forecast error against the uniform partition by lead time
    sc = json.load(open(os.path.join(a.results, "state_trial_5dates.json")))["z500|globe"]
    ax = fig.add_subplot(gs[1, 2:4])
    lead = np.arange(1, 11)
    u = np.array(sc["uniform"])
    ax.axhline(0, color=GRAY, lw=1.0)
    ax.text(0.78, 0.12, "균일 분할 = 0", fontsize=8, color=TEXT2, va="bottom")
    ends = {}
    for key, lab, col, ls in (("static", "고정 학습 분할", BLUE, "-"), ("other_day", "다른 날의 분할", AQUA, "--"), ("own_day", "그날의 분할 (신경 연산자)", ORANGE, "-")):
        v = 100 * (np.array(sc[key]) / u - 1)
        ax.plot(lead, v, color=col, lw=2.0, ls=ls, marker="o", ms=4, label=lab)
        ends[key] = (v, lab, col)
    leg = ax.legend(fontsize=8.5, frameon=False, loc="lower right", handlelength=2.6)
    for t in leg.get_texts():
        t.set_color(TEXT)
    ax.set_xticks(lead)
    ax.set_xlim(0.7, 10.3)
    ax.set_ylim(-5.0, 1.0)
    ax.set_xlabel("예보 일수 (2018년 5개 초기일, 순수 코어, 같은 물리 소산)", fontsize=8, color=TEXT2)
    ax.set_ylabel("z500 RMSE 변화 (%)", fontsize=8, color=TEXT2)
    ax.set_title("(f) 균일 분할 대비 z500 예보 오차", fontsize=9.5, color=TEXT, loc="left")
    ax.tick_params(labelsize=7.5, colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(a.out, facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
