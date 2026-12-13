"""Figure of design.md §30: the shape a metric asks for, the partitions that hold it, and what they do to the forecast.

    python scripts/plot_partition_tensor.py --runs /home/user/runs/partition --out docs/results/partition/tensor.png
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
from matplotlib.collections import EllipseCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plot_partition import AQUA, BLUE, GRAY, GRID, ORANGE, TEXT, TEXT2, draw_mesh, view_matrix  # noqa: E402

from ncore.manifold import SphereMesh  # noqa: E402
from ncore.manifold.partition import ShapeField, fibonacci_sphere, load_partition, tangent_frame  # noqa: E402


def draw_shape(ax, S, base, R, title):
    """The cells a metric asks for: ellipses with the axes of Â^(-1/2) (short where distances count more)."""
    xyz0 = base.xyz / base.radius
    shape = ShapeField.fit(xyz0, S, np.asarray(base.mass, dtype=np.float64), lmax=6, cap=1.5, by_trace=True, samples=20_000)
    q = fibonacci_sphere(520)
    A = shape(q)
    e1, e2 = tangent_frame(q)
    a = np.einsum("ni,nij,nj->n", e1, A, e1)
    b = np.einsum("ni,nij,nj->n", e1, A, e2)
    c = np.einsum("ni,nij,nj->n", e2, A, e2)
    th = 0.5 * np.arctan2(2 * b, a - c)
    l1 = (a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + b * b)
    short = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2          # direction of the large eigenvalue: the short axis
    p, s = q @ R.T, short @ R.T
    vis = p[:, 2] > 0.12
    ratio = l1[vis]                                                      # det 1: l1 = long/short of the cell
    ang = np.degrees(np.arctan2(s[vis, 1], s[vis, 0])) + 90              # long axis of the cell on the picture
    size = 0.052
    ec = EllipseCollection(size * np.sqrt(ratio), size / np.sqrt(ratio), ang, units="xy", offsets=p[vis, :2],
                           offset_transform=ax.transData, facecolors="none", edgecolors=BLUE, linewidths=0.9)
    ax.add_collection(ec)
    for lat in (0, 30, 60):
        lon = np.deg2rad(np.linspace(-180, 180, 361))
        g = np.stack([np.cos(np.deg2rad(lat)) * np.cos(lon), np.cos(np.deg2rad(lat)) * np.sin(lon),
                      np.full_like(lon, np.sin(np.deg2rad(lat)))], 1) @ R.T
        g[g[:, 2] < 0] = np.nan
        ax.plot(g[:, 0], g[:, 1], color=TEXT, lw=0.7, alpha=0.55)
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec=GRAY, lw=0.6))
    ax.set_xlim(-1.03, 1.03)
    ax.set_ylim(-1.03, 1.03)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/home/user/runs/partition")
    ap.add_argument("--results", default="docs/results/partition")
    ap.add_argument("--out", default="docs/results/partition/tensor.png")
    ap.add_argument("--font", default="/tmp/v6doc/NanumGothic.ttf")
    a = ap.parse_args()
    if os.path.exists(a.font):
        font_manager.fontManager.addfont(a.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=a.font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    base = SphereMesh.icosahedral(4)
    ref_area = float(np.asarray(base.mass).mean())
    R = view_matrix(-30.0, 32.0)
    norm = LogNorm(0.55, 1.9)
    T = os.path.join(a.runs, "tensor")
    fig = plt.figure(figsize=(13.6, 8.0), dpi=200)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.78], hspace=0.22, wspace=0.06, left=0.035, right=0.985, top=0.955, bottom=0.085)
    S = np.load(os.path.join(T, "fields.npz"))["structure_tensor"]
    draw_shape(fig.add_subplot(gs[0, 0]), S, base, R, "(a) 오차가 요구하는 셀 모양 (잔차의 구조 텐서)")
    meshes = [(load_partition(os.path.join(a.runs, "warp_p033.npz")), "(b) 스칼라 분할: 크기만 (§29)", False),
              (load_partition(os.path.join(T, "tensor_res.npz")), "(c) 텐서 분할: 크기 + 모양, 5각(●)·7각(▲)", True),
              (load_partition(os.path.join(T, "dz_terrain.npz")), "(d) 가상 dz 분할: z = α × 지형 고도", True)]
    for i, (m, title, mark) in enumerate(meshes):
        pc = draw_mesh(fig.add_subplot(gs[0, i + 1]), m, R, title, norm, ref_area, mark)
    cax = fig.add_axes([0.48, 0.505, 0.28, 0.012])
    cb = fig.colorbar(pc, cax=cax, orientation="horizontal", ticks=[0.6, 0.8, 1.0, 1.25, 1.6])
    cb.ax.set_xticklabels(["0.6", "0.8", "1 (균일)", "1.25", "1.6"], fontsize=7.5, color=TEXT2)
    cb.outline.set_visible(False)
    cb.ax.set_title("꼭짓점 밀도 (균일 분할 = 1, 진할수록 삼각형이 작음)", fontsize=8, color=TEXT2, pad=3)

    # (e) how uniform each partition is in the residual's metric, and the monitors with terrain
    q = json.load(open(os.path.join(a.results, "tensor_quality.json")))
    mon = json.load(open(os.path.join(a.results, "monitor_terrain_2017.json")))
    ax = fig.add_subplot(gs[1, 0:2].subgridspec(1, 2, width_ratios=[0.82, 1.0])[0, 1])
    s12 = mon["scale_12"]
    rows = [("가상 dz(지형)만으로 정한 밀도", s12["dz_alone"], GRAY), ("고정 분할 (오차 밀도)", s12["static_opt"], BLUE),
            ("고정 분할 × 가상 dz 밀도", s12["static_dz"], GRAY), ("신경 연산자: 상태 → 밀도", s12["operator"], ORANGE),
            ("신경 연산자: 상태 + 지형·육지·해안 → 밀도", s12["operator_terrain"], ORANGE)]
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, col) in zip(y, rows):
        ax.plot([v, 1.0], [yy, yy], color=GRID, lw=2.0, zorder=1)
        ax.scatter([v], [yy], s=70, color=col, zorder=3, linewidths=0)
        ax.text(v - 0.008 if v < 1 else v + 0.008, yy, f"{v:.3f}", va="center", ha="right" if v < 1 else "left", fontsize=8.5, color=TEXT)
    ax.axvline(1.0, color=GRAY, lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=TEXT)
    ax.set_xlim(0.72, 1.05)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("오차 범함수 E (균일 = 1, 낮을수록 좋음)\n2017년, 학습에 쓰지 않은 해, 평활 규모 12", fontsize=8, color=TEXT2, linespacing=1.6)
    fig.text(0.035, 0.455, "(e) 지형을 분할의 조건으로 주었을 때 하루 예측 오차의 기대값", fontsize=9.5, color=TEXT, ha="left", va="bottom")
    ax.tick_params(axis="x", labelsize=7.5, colors=TEXT2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)

    # (f) forecast error against the uniform partition
    tr = json.load(open(os.path.join(a.results, "tensor_trial_6ic.json")))
    sc, s72 = tr["scores"], tr["substeps_72"]["scores"]
    ax = fig.add_subplot(gs[1, 2:4])
    lead = np.array(tr["meta"]["leads_days"])
    u = np.array(sc["base"]["z500"])
    ax.axhline(0, color=GRAY, lw=1.0)
    series = [(sc["isoc"]["z500"], u, "스칼라 분할: 같은 밀도, 둥근 셀", BLUE, "-", "o"),
              (sc["tres"]["z500"], u, "텐서 분할: 잔차의 모양", ORANGE, "-", "o"),
              (sc["tterr"]["z500"], u, "텐서 분할: 지형의 모양", AQUA, "--", "s"),
              (s72["dzter"]["z500"], np.array(s72["base"]["z500"]), "가상 dz 분할: 지형만 (20분 부분 단계)", GRAY, "-", "^")]
    for v, ref, lab, col, ls, mk in series:
        ax.plot(lead, 100 * (np.array(v) / ref - 1), color=col, lw=2.0, ls=ls, marker=mk, ms=5, label=lab)
    leg = ax.legend(fontsize=8.5, frameon=False, loc="best", handlelength=2.6)
    for t in leg.get_texts():
        t.set_color(TEXT)
    ax.set_xticks(lead)
    ax.set_xlim(0.7, 10.3)
    ax.set_xlabel("예보 일수 (2018년 6개 초기일, 순수 코어, 60분 부분 단계, 같은 물리 소산)", fontsize=8, color=TEXT2)
    ax.set_ylabel("z500 RMSE 변화 (%)", fontsize=8, color=TEXT2)
    ax.set_title("(f) 균일 분할 대비 z500 예보 오차 (균일 분할 = 0)", fontsize=9.5, color=TEXT, loc="left")
    ax.tick_params(labelsize=7.5, colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(a.out, facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
