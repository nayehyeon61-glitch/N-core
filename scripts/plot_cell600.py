"""Figure of design.md §43: the 600-cell seen from one vertex (its shells are the core's A, B and rhombi), and the
ladder of shells with the links between them.

    python scripts/plot_cell600.py OUT.png    ($NCORE_FONT: a font file with Hangul)"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from ncore.manifold.cell600 import SHELLS, Cell600  # noqa: E402

COL = {"A": "#257de0", "B": "#f47230", "E": "#00b894", "P": "#666666"}
INK, INK2, GRID = "#191919", "#666666", "#c2c2c2"


def main(out):
    font = os.environ.get("NCORE_FONT", "/tmp/v6doc/NanumGothic.ttf")
    if os.path.exists(font):
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    c = Cell600()
    fig = plt.figure(figsize=(12.4, 5.6), facecolor="white")
    a = fig.add_axes([0.01, 0.02, 0.40, 0.86])
    b = fig.add_axes([0.43, 0.02, 0.56, 0.86])
    # left: the hemisphere w ≥ 0 dropped into R³ (nested shells), an oblique view
    keep = c.vertices[:, 0] > -1e-9
    az, el = np.deg2rad(24), np.deg2rad(18)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    p = c.vertices[:, 1:] @ (rx @ rz).T
    depth = p[:, 1]
    for i, j in c.edges:
        if keep[i] and keep[j]:
            d = (depth[i] + depth[j]) / 2
            a.plot([p[i, 0], p[j, 0]], [p[i, 2], p[j, 2]], color=GRID, lw=0.5, alpha=0.35 + 0.3 * (d < 0), zorder=1)
    order = np.argsort(-depth)
    for i in order:
        if keep[i]:
            a.scatter(p[i, 0], p[i, 2], s=46 if depth[i] < 0 else 26, color=COL[c.kind[i]], edgecolor="white",
                      linewidth=1.0, zorder=3 if depth[i] < 0 else 2, alpha=1.0 if depth[i] < 0 else 0.55)
    a.set_aspect("equal")
    a.axis("off")
    a.set_title("600포체의 한쪽 반(넷째 좌표 w ≥ 0)을 3차원에 내린 모습", color=INK, fontsize=11)
    for kind, lab, y in (("A", "A: 이십면체 꼭짓점 (껍질 2개)", 0.115), ("B", "B: 면 중심, 쌍대 (껍질 1개)", 0.065),
                         ("E", "마름모: 변 중점 (껍질 1개)", 0.015)):
        a.scatter([0.03], [y + 0.012], s=40, color=COL[kind], transform=a.transAxes, clip_on=False)
        a.text(0.065, y, lab, transform=a.transAxes, color=INK, fontsize=9)
    # right: the ladder of shells along the fourth direction
    from matplotlib.patches import Arc
    xs = {chi: 1.25 * k for k, (chi, _) in enumerate(SHELLS)}
    n = {chi: len(c.shell(chi)) for chi, _ in SHELLS}
    rad = {chi: 0.17 + 0.05 * np.sqrt(n[chi]) for chi, _ in SHELLS}
    for chi, kind in SHELLS:
        b.add_patch(plt.Circle((xs[chi], 0), rad[chi], color=COL[kind], zorder=3, ec="white", lw=1.5))
        b.text(xs[chi], 0, str(n[chi]), ha="center", va="center", color="#0b0b0b" if kind == "E" else "white",
               fontsize=10, zorder=4)
        b.text(xs[chi], -1.85, f"{chi}°", ha="center", color=INK2, fontsize=9)
        b.text(xs[chi], -2.2, {"P": "극", "A": "A", "B": "B", "E": "마름모"}[kind], ha="center", color=INK, fontsize=10)
    for chi, cnt in {36: 30, 60: 30, 90: 60, 120: 30, 144: 30}.items():  # links inside a shell
        b.text(xs[chi], rad[chi] + 0.1, f"안 {cnt}", ha="center", va="bottom", color=INK2, fontsize=8.5)
    chis = [chi for chi, _ in SHELLS]
    for ca, cb in zip(chis[:-1], chis[1:]):  # neighbouring shells
        cnt = int(c.links(ca, cb).sum())
        b.plot([xs[ca], xs[cb]], [0, 0], color=INK2, lw=1.6, zorder=1)
        b.text((xs[ca] + rad[ca] + xs[cb] - rad[cb]) / 2, -0.09, str(cnt), ha="center", va="top", color=INK, fontsize=9)
    for ca, cb, up, lab in ((36, 72, 1, "12"), (72, 108, 1, "12  같은 꼭짓점"), (108, 144, 1, "12"),
                            (60, 90, -1, "60"), (90, 120, -1, "60  면–변")):
        x0, x1 = xs[ca], xs[cb]
        w, h = x1 - x0, 1.9
        b.add_patch(Arc(((x0 + x1) / 2, 0), w, h, theta1=0 if up > 0 else 180, theta2=180 if up > 0 else 360,
                        color=INK2, lw=1.2, zorder=1))
        b.text((x0 + x1) / 2, up * (h / 2 + 0.08), lab, ha="center", va="bottom" if up > 0 else "top", color=INK,
               fontsize=9)
    notes = ["A–B 60: 면 중심과 그 세 꼭짓점. 코어의 연 모양 평균(꼭짓점 ↔ 면)",
             "A–마름모 60: 변 중점과 양 끝 꼭짓점. 발산·기울기",
             "B–마름모 60: 변 중점과 양옆 면 중심. 회전과 그 짝(SKEW)",
             "A–A 12: 같은 꼭짓점의 다음 껍질.   안: 같은 껍질 안의 변(A의 변, B의 변, 삼각형을 함께 갖는 마름모)"]
    for k, t in enumerate(notes):
        b.text(-0.3, -2.95 - 0.36 * k, t, color=INK2, fontsize=8.8, va="center")
    b.set_xlim(-0.5, 10.5)
    b.set_ylim(-4.3, 1.6)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title("넷째 방향으로 본 껍질과 그 사이의 변 (원 안: 꼭짓점 수, 선: 변의 수, 모두 720개)", color=INK, fontsize=11)
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main(sys.argv[1])
