"""Figures of the final version (core6rx4): structure, two manifolds, one day by parts, forecast vs ERA5."""
import json, math, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
sys.path.insert(0, "/home/user/N-core")
for f in ("/tmp/v6doc/NanumGothic.ttf", "/tmp/v6doc/NanumGothicBold.ttf"):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "NanumGothic", "axes.unicode_minus": False, "font.size": 10,
                     "mathtext.fontset": "dejavusans", "savefig.facecolor": "white"})
INK, QUIET, EDGE = "#1f2328", "#59636e", "#8c959f"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
OUT = "/home/user/finaldoc"
G = 9.80665
which = sys.argv[1:] or ["1", "2", "3", "4"]

# ================================================================ figure 1: one equation, one day
if "1" in which:
    fig = plt.figure(figsize=(8.4, 6.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 84); ax.set_ylim(0, 66); ax.axis("off")
    def box(x, y, w, h, title, body, fc="#f6f8fa", ec=EDGE, tc=INK, fs=8.6, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=fs + 0.8, color=tc, fontweight="bold")
        ax.text(x + w / 2, y + h - 4.1, body, ha="center", va="top", fontsize=fs, color=QUIET, linespacing=1.45)
    def arrow(p, q, color=QUIET, rad=0.0, lw=1.1):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    ax.text(42, 63.2, r"$dx = [\,\mathrm{Dyn}(x) + \Pi(x,t)\,]\,dt + \mathcal{I}(x,r)\,dW$", ha="center", va="center",
            fontsize=15, color=INK)
    ax.text(42, 59.6, "최종 버전: 두 다양체 코어 위의 v6 (core6rx4). 신경망 없음. 하루 안에서 각 항이 일하는 순서",
            ha="center", va="center", fontsize=9.5, color=QUIET)
    # row 1: grid → two-manifold input → mesh state
    box(2, 44, 22, 12, "ERA5 일평균 격자", "5.625°, 32 × 64칸, 13층\nu, v, T, z, q, 지표 기압")
    box(31, 44, 23, 12, "두 다양체 입력", "바람을 마름모 위 1-형식으로 읽음\n(B 변을 따라 순환, 가로질러 플럭스)\nStokes·Gauss로 셀마다 ζ, δ", ec=ORANGE, lw=1.1)
    box(61, 44, 21, 12, "메시 상태 x", "꼭짓점 2,562개 × 13층\n" + r"$\zeta,\ \delta,\ T,\ q,\ \ln p_s$" + "\n둘째 날부터는 어제 끝난 상태", ec=BLUE, lw=1.1)
    arrow((24.6, 50), (30.4, 50)); arrow((54.6, 50), (60.4, 50))
    # row 2: the day loop
    ax.add_patch(FancyBboxPatch((2, 14.5), 80, 25, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=INK, lw=1.0))
    ax.text(4, 37.6, "하루 = 90분 소단계 × 16", ha="left", va="center", fontsize=10, color=INK, fontweight="bold")
    arrow((71.5, 43.4), (71.5, 40.2), color=BLUE)
    W, H, Y = 17.6, 14.6, 19.6
    xs = [4.0, 23.6, 43.2, 62.8]
    box(xs[0], Y, W, H, "① Π 장", r"원천 $J$ (계절)" + "\n" + r"소멸·유도 $B\,[x',\,\partial_\lambda x']$" + "\n" + r"자발 생성 $Q$" + "\n" + r"$\zeta,\ T,\ \ln p_s$에 작용", fc="#fff6f0", ec=ORANGE)
    box(xs[1], Y, W, H, "② Itô 공급", r"$\nabla^4$가 지운 에너지" + "\n" + r"$\to$ 저장고 $r$" + "\n" + r"(지운 양의 $c$ = 0.27)", fc="#f0f6ff", ec=VIOLET)
    box(xs[2], Y, W, H, "③ Dyn", "구조 보존 동역학\n" + r"수송 (보정 $c = 1/(4\sqrt{3})$)" + "\n" + r"중력파, $\nabla^4$, 뉴턴 완화", fc="#f6f8fa", ec=BLUE)
    box(xs[3], Y, W, H, "④ Itô 방출", r"저장고 $\to\ \mathcal{I}(x,r)\,dW$" + "\n" + r"차수 $n$ = 6–24 띠" + "\n멤버마다 다른 잡음", fc="#f0f6ff", ec=VIOLET)
    for i in range(3):
        arrow((xs[i] + W + 0.4, Y + H / 2), (xs[i + 1] - 0.4, Y + H / 2))
    yl = 16.6
    ax.plot([xs[3] + W / 2, xs[3] + W / 2, xs[0] + W / 2], [Y - 0.5, yl, yl], color=EDGE, lw=0.9, solid_capstyle="round")
    arrow((xs[0] + W / 2, yl), (xs[0] + W / 2, Y - 0.5), color=EDGE, lw=0.9)
    ax.text((xs[1] + xs[2] + W) / 2, yl, "  다음 소단계로 반복  ", ha="center", va="center", fontsize=8.6, color=QUIET,
            bbox=dict(fc="white", ec="none", pad=0.5))
    # row 3: integrals each term changes
    ax.text(2, 9.6, "적분이 바뀌는 세 길", ha="left", va="center", fontsize=9.8, color=INK, fontweight="bold")
    cols = [(ORANGE, "내부 원천 (①)", "열을 더하고 뺌. 전 질량과 전 순환은 0"),
            (BLUE, "경계·Stokes (③)", "셀 사이로 옮기기만 함. 질량과 순환 보존"),
            (VIOLET, "2차 변분 (②④)", r"에너지만. $dW\cdot dW = Q\,dt$")]
    for k, (c, t, b) in enumerate(cols):
        x = 2 + k * 27.3
        ax.add_patch(plt.Rectangle((x, 1.3), 0.8, 6.2, color=c))
        ax.text(x + 2, 6.0, t, ha="left", va="center", fontsize=9, color=INK, fontweight="bold")
        ax.text(x + 2, 2.9, b, ha="left", va="center", fontsize=8.4, color=QUIET)
    # output
    arrow((40, 14.1), (40, 12.4), color=INK)
    ax.text(41.2, 12.9, "16번 뒤: 면 스펙트럴 출력 → 격자 예보 (멤버 4개의 평균과 퍼짐)", ha="left", va="center", fontsize=8.6, color=QUIET)
    fig.savefig(f"{OUT}/final_structure.png"); plt.close(fig)

# ================================================================ figure 2: the two staggered manifolds
if "2" in which:
    import torch
    from ncore.forecast import Forecaster
    fcs = Forecaster("/home/user/data/era5_5p625_daily", {"core": "corer"})
    mesh = fcs.models["core"].mesh
    xyz = np.asarray(mesh.xyz, np.float64); xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    faces = np.asarray(mesh.faces)
    a, b, c = xyz[faces[:, 0]], xyz[faces[:, 1]], xyz[faces[:, 2]]
    cc = np.cross(b - a, c - a); cc /= np.linalg.norm(cc, axis=1, keepdims=True)
    cc *= np.sign((cc * (a + b + c)).sum(1))[:, None]
    ed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]); fid = np.tile(np.arange(len(faces)), 3)
    key = np.sort(ed, 1); order = np.lexsort((key[:, 1], key[:, 0])); key, fid = key[order], fid[order]
    E = key[0::2]; F2 = np.stack([fid[0::2], fid[1::2]], 1)
    assert (key[0::2] == key[1::2]).all()
    print("A vertices", len(xyz), "A faces", len(faces), "edges", len(E), "B vertices", len(cc))
    lat0, lon0 = 38.0, 127.0
    la, lo = math.radians(lat0), math.radians(lon0)
    cen = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    e_ = np.array([-math.sin(lo), math.cos(lo), 0.0]); n_ = np.cross(cen, e_)
    P = lambda p: (p @ e_, p @ n_, p @ cen)  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.5), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax = axs[0]
    xa, ya, za = P(xyz); xb, yb, zb = P(cc)
    R = 0.36
    visA = (za[E] > 0.8).all(1); visB = (zb[F2] > 0.8).all(1)
    segA = np.stack([np.stack([xa[E[visA, 0]], ya[E[visA, 0]]], -1), np.stack([xa[E[visA, 1]], ya[E[visA, 1]]], -1)], 1)
    segB = np.stack([np.stack([xb[F2[visB, 0]], yb[F2[visB, 0]]], -1), np.stack([xb[F2[visB, 1]], yb[F2[visB, 1]]], -1)], 1)
    # one dual cell (around the A vertex nearest the centre) and its six rhombi
    i0 = int(np.argmax(xyz @ cen))
    fi = np.nonzero((faces == i0).any(1))[0]
    ang = np.arctan2(yb[fi] - ya[i0], xb[fi] - xa[i0]); fi = fi[np.argsort(ang)]
    ax.add_patch(Polygon(np.stack([xb[fi], yb[fi]], 1), closed=True, fc="#fde3d4", ec="none"))
    eidx = np.nonzero((E == i0).any(1))[0]
    rh = []
    for k in eidx:
        i, j = E[k]; f1, f2 = F2[k]
        rh.append([(xa[i], ya[i]), (xb[f1], yb[f1]), (xa[j], ya[j]), (xb[f2], yb[f2])])
    ax.add_collection(PolyCollection(rh, facecolors="none", edgecolors=INK, linewidths=0.9, linestyles=(0, (2, 1.5))))
    ax.add_collection(LineCollection(segA, colors=BLUE, linewidths=0.7))
    ax.add_collection(LineCollection(segB, colors=ORANGE, linewidths=0.7))
    m = (za > 0.8) & (np.abs(xa) < R) & (np.abs(ya) < R); ax.plot(xa[m], ya[m], "o", ms=2.2, color=BLUE)
    m = (zb > 0.8) & (np.abs(xb) < R) & (np.abs(yb) < R); ax.plot(xb[m], yb[m], "o", ms=1.6, color=ORANGE)
    # coastline from the land-sea mask
    st = np.load("/home/user/data/era5_5p625_daily/static.npz")
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(EDGE); sp.set_linewidth(0.6)
    ax.set_title("한반도 주변의 두 다양체 (실제 메시)", fontsize=11, color=INK, fontweight="bold", pad=7)
    ax.text(0, -0.39, "파랑 A: 삼각분할 (꼭짓점 2,562개)\n주황 B: 쌍대 (삼각형 외심 5,120개)\n점선: 한 셀을 이루는 마름모 6개 (전체 7,680개)",
            transform=ax.transData, ha="center", va="top", fontsize=8.8, color=QUIET, linespacing=1.5, clip_on=False)
    # schematic of one rhombus
    ax = axs[1]; ax.set_xlim(-1.62, 2.05); ax.set_ylim(-1.3, 1.05); ax.set_aspect("equal"); ax.axis("off")
    vi, vj = np.array([-1.0, 0.0]), np.array([1.0, 0.0]); b1, b2 = np.array([0.0, 0.62]), np.array([0.0, -0.62])
    ax.add_patch(Polygon([vi, b1, vj, b2], closed=True, fc="#f6f8fa", ec=INK, lw=0.9, ls=(0, (3, 2))))
    ax.plot(*zip(vi, vj), color=BLUE, lw=2.2); ax.plot(*zip(b1, b2), color=ORANGE, lw=2.2)
    for p_, cl, sz in ((vi, BLUE, 7), (vj, BLUE, 7), (b1, ORANGE, 6), (b2, ORANGE, 6)):
        ax.plot(*p_, "o", ms=sz, color=cl, mec="white", mew=1.2)
    ax.add_patch(FancyArrowPatch((0.1, -0.42), (0.1, 0.42), arrowstyle="-|>", mutation_scale=12, color=ORANGE, lw=1.6))
    ax.add_patch(FancyArrowPatch((-0.42, -0.17), (0.42, -0.17), arrowstyle="-|>", mutation_scale=12, color=BLUE, lw=1.6))
    ax.text(0.2, 0.86, r"$\Gamma_e=\int u\cdot dl$", color=INK, fontsize=10.5, ha="left", va="center")
    ax.text(0.2, 0.7, "B 변을 따라 순환 (주황 화살표)", color=QUIET, fontsize=8.6, ha="left", va="center")
    ax.text(0.62, -0.5, r"$F_e=\int u\cdot n\,dl$", color=INK, fontsize=10.5, ha="left", va="center")
    ax.text(0.62, -0.66, "B 변을 가로지르는 플럭스\n(파랑 화살표)", color=QUIET, fontsize=8.6, ha="left", va="top", linespacing=1.4)
    ax.text(-1.08, 0.0, "A 꼭짓점 i", color=BLUE, fontsize=9, ha="right", va="center")
    ax.text(1.08, 0.0, "A 꼭짓점 j", color=BLUE, fontsize=9, ha="left", va="center")
    ax.text(-0.08, 0.68, "B 꼭짓점 (외심)", color=ORANGE, fontsize=9, ha="right", va="bottom")
    ax.text(0.37, -1.05, "A 변과 B 변은 서로 수직이고, 마름모 면적 = 두 변 곱의 절반.\n"
            r"셀 $i$에서 $\zeta_i = \sum_e \Gamma_e / M_i$ (Stokes),  $\delta_i = \sum_e F_e / M_i$ (Gauss)",
            ha="center", va="top", fontsize=8.8, color=QUIET, linespacing=1.6)
    ax.set_title("마름모 하나: 바람은 1-형식으로 산다", fontsize=11, color=INK, fontweight="bold", pad=7)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.17, wspace=0.04)
    fig.savefig(f"{OUT}/final_two_manifolds.png"); plt.close(fig)

# ================================================================ figures 3 and 4: maps
if "3" in which or "4" in which:
    D = np.load(f"{OUT}/fields_final.npz"); N = json.load(open(f"{OUT}/numbers_final.json"))
    lat, lon = D["lat"], D["lon"]; o = np.argsort(lat); lat = lat[o]
    st = np.load("/home/user/data/era5_5p625_daily/static.npz")
    glat = st["lat"]; og = np.argsort(glat); lsm = st["land_sea_mask"][og]; glat = glat[og]; glon = st["lon"]
    lonc = np.concatenate([glon, [360.0]]); lsmc = np.concatenate([lsm, lsm[:, :1]], 1)
    def g(a): return np.asarray(a)[o]
    def frame(ax, xt=True, yt=True):
        ax.contour(lonc, glat, lsmc, levels=[0.5], colors="#3a3f45", linewidths=0.4)
        ax.set_xticks([0, 90, 180, 270] if xt else []); ax.set_yticks([-60, 0, 60] if yt else [])
        if xt: ax.set_xticklabels(["0°", "90°E", "180°", "90°W"], fontsize=7, color=QUIET)
        if yt: ax.set_yticklabels(["60°S", "0°", "60°N"], fontsize=7, color=QUIET)
        ax.tick_params(length=2, color=EDGE); ax.set_xlim(lon[0] - 2.8125, lon[-1] + 2.8125)
        for sp in ax.spines.values(): sp.set_color(EDGE); sp.set_linewidth(0.6)
    def cbar(fig, im, axes, unit, ticks=None):
        cb = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.025, pad=0.015, ticks=ticks)
        cb.ax.tick_params(labelsize=7, length=2, color=EDGE, labelcolor=QUIET); cb.outline.set_linewidth(0.4)
        cb.ax.set_title(unit, fontsize=7.5, color=QUIET, pad=4)

if "3" in which:
    S = N["one_date"]; S48 = N["dates48"]
    fig = plt.figure(figsize=(10.4, 4.6), dpi=200)
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 0.035, 0.2, 1, 1, 1, 0.035], wspace=0.07, hspace=0.42,
                          left=0.05, right=0.955, top=0.88, bottom=0.12)
    rows = [("z500", 1 / G, "m", "500 hPa 지위고도", 99.0), ("t850", 1.0, "K", "850 hPa 기온", 99.0)]
    for r, (v, sc, unit, vname, q) in enumerate(rows):
        dyn, pi, noise, miss = (g(D[f"{v}_{k}"]) * sc for k in ("dyn", "pi", "noise", "miss"))
        s1 = np.percentile(np.abs(dyn), q); s2 = np.percentile(np.abs(miss), q)
        st_ = S[v]
        titles = [f"(가) Dyn: 하루 변화\nRMS {st_['rms_dyn'] * sc:.1f} {unit}",
                  f"(나) Π + Itô 평균\nRMS {st_['rms_pi'] * sc:.1f} {unit}",
                  f"(다) 멤버 잡음 하나\nRMS {st_['rms_noise'] * sc:.1f} {unit}",
                  f"(라) ERA5 - 순수 코어\nRMS {st_['rms_miss'] * sc:.1f} {unit}"]
        ims = []
        for k, (f, s_, col) in enumerate(((dyn, s1, 0), (pi, s2, 3), (noise, s2, 4), (miss, s2, 5))):
            ax = fig.add_subplot(gs[r, col])
            im = ax.pcolormesh(lon, lat, f, cmap="RdBu_r", vmin=-s_, vmax=s_, shading="auto", rasterized=True); ims.append(im)
            frame(ax, xt=(r == 1), yt=(k == 0))
            ax.set_title(titles[k], fontsize=8.6, color=INK, loc="left", pad=4, linespacing=1.35)
            if k == 0:
                ax.set_ylabel(vname, fontsize=9, color=INK, labelpad=4)
        for im, col in ((ims[0], 1), (ims[3], 6)):
            cax = fig.add_subplot(gs[r, col]); cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=7, length=2, color=EDGE, labelcolor=QUIET); cb.outline.set_linewidth(0.4)
            cb.ax.set_title(unit, fontsize=7.5, color=QUIET, pad=4)
    fig.text(0.5, 0.015,
             f"2018-01-16 시작, 하루. (나)와 (라)의 상관: 지위고도 {S['z500']['corr_pi_miss']:.2f}, 기온 {S['t850']['corr_pi_miss']:.2f}. "
             f"48개 날짜 평균 {S48['z500']['mean_corr']:.2f}, {S48['t850']['mean_corr']:.2f} (48개 모두 양수). "
             f"(다)와 (라)의 상관 {S['z500']['corr_noise_miss']:.2f}, {S['t850']['corr_noise_miss']:.2f}.",
             ha="center", va="bottom", fontsize=8.4, color=QUIET)
    fig.savefig(f"{OUT}/final_one_day.png"); plt.close(fig)

if "4" in which:
    S = N["one_date"]
    fig = plt.figure(figsize=(10.4, 6.3), dpi=200)
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.03], wspace=0.06, hspace=0.32, left=0.045, right=0.95, top=0.95, bottom=0.08)
    lv = np.arange(470, 600, 8); s = 200.0
    for c, d in enumerate((1, 5, 10)):
        tru = g(D[f"z500_truth_d{d}"]) / G; v6 = g(D[f"z500_v6_d{d}"]) / G; co = g(D[f"z500_core_d{d}"]) / G
        ax = fig.add_subplot(gs[0, c])
        ax.pcolormesh(lon, lat, tru / 10, cmap="Blues_r", vmin=480, vmax=600, shading="auto", rasterized=True, alpha=0.55)
        ax.contour(lon, lat, tru / 10, levels=lv, colors=INK, linewidths=0.5)
        frame(ax, xt=False, yt=(c == 0)); ax.set_title(f"ERA5, {d}일", fontsize=9.5, color=INK, loc="left", pad=4)
        for r, (f, name, key) in enumerate(((v6, "최종 v6 (멤버 4개 평균)", "rmse_v6"), (co, "순수 코어 (corer)", "rmse_core")), 1):
            ax = fig.add_subplot(gs[r, c])
            im = ax.pcolormesh(lon, lat, f - tru, cmap="RdBu_r", vmin=-s, vmax=s, shading="auto", rasterized=True)
            ax.contour(lon, lat, f / 10, levels=lv, colors=INK, linewidths=0.5)
            frame(ax, xt=(r == 2), yt=(c == 0))
            ax.set_title(f"{name}, {d}일 · 오차 RMS {S[f'z500_d{d}'][key] / G:.1f} m", fontsize=9, color=INK, loc="left", pad=4)
    cax = fig.add_subplot(gs[1:, 3]); cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7, length=2, color=EDGE, labelcolor=QUIET); cb.outline.set_linewidth(0.4)
    cb.ax.set_title("m", fontsize=7.5, color=QUIET, pad=4)
    fig.text(0.5, 0.012, "선: 500 hPa 지위고도 (8 dam 간격). 색: 예보 - ERA5 (m). 2018-01-16 시작 (48개 검증 날짜 중 하나).",
             ha="center", va="bottom", fontsize=8.6, color=QUIET)
    fig.savefig(f"{OUT}/final_forecast.png"); plt.close(fig)
print("ok", which)
