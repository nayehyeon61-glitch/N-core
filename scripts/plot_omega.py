"""Figure of design.md §24: T→ω causality (QG ω equation, do-interventions), condensation and its double counting.

    python scripts/plot_omega.py --static ERA5=runs/omega/era5_2018.json "core v6=runs/omega/core6.json" ... \
        --do docs/results/omega/do_6ic.json ... --trial docs/results/omega/trial_6ic.json \
        --eval docs/results/omega/eval_2018.json --clim docs/results/kalman_graph_v3/kalman_graph_2018.json \
        --out docs/results/omega/omega_causal.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORDER = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e5cd9", "#d94c8a", "#5b6b7f"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"


def style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    ax.set_ylabel(ylabel, fontsize=8, color=TEXT2)


def pairs(s):
    out = []
    for item in s:
        k, _, v = item.partition("=")
        out.append((k.replace("|", "\n"), v if v.endswith(".json") or "::" in v else v.replace("|", "\n")))
    return out


PALETTE: dict = {}


def colour(label):
    """Colour follows the entity: the same model keeps its colour in every panel."""
    if label not in PALETTE:
        PALETTE[label] = ORDER[len(PALETTE) % len(ORDER)]
    return PALETTE[label]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", nargs="+", required=True, metavar="NAME=JSON", help="first one is ERA5")
    ap.add_argument("--do", nargs="+", required=True, metavar="LABEL=JSON::WORLD")
    ap.add_argument("--trial", required=True)
    ap.add_argument("--trial-names", nargs="+", required=True, metavar="VARIANT=LABEL")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--eval-names", nargs="+", required=True, metavar="VARIANT=LABEL")
    ap.add_argument("--clim", default=None)
    ap.add_argument("--conv", nargs="*", default=[], metavar="NAME=JSON",
                    help="static JSONs with conversion_n8_14 per lead; the first is ERA5 on the same dates")
    ap.add_argument("--ident", default=None, help="omega_ident.py JSON (moist world first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extra = bool(a.conv)
    fig, axs = plt.subplots(2, 4 if extra else 3, figsize=(20 if extra else 15, 8.4))
    axs = axs.ravel()
    if extra:  # (a)(b)(c)(g) on the top row, (d)(e)(f)(h) below
        order = [0, 1, 2, 4, 5, 6, 3, 7]
        axs = [axs[i] for i in order]

    # (a) moist amplification: slope of ω on the dry QG ω, 30–65°N, n 6–12
    ax = axs[0]
    st = pairs(a.static)
    vals = []
    for n, f in st:
        p = json.load(open(f))["pairs"]
        v = p.get("w_cont|N mid|n6-12|dry")
        vals.append(v["slope"] if v else np.nan)
    y = np.arange(len(st))[::-1]
    cols = [REF] + [colour(n) for n, _ in st[1:]]
    ax.barh(y, vals, 0.6, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
    ax.axvline(1.0, color=TEXT2, lw=0.8, ls=":")
    ax.set_yticks(y, [n for n, _ in st])
    ax.set_xlim(0.8, max(vals) * 1.12)
    style(ax, "(a) ω regressed on dry QG ω (30–65°N, n 6–12)", xlabel="slope (1 = dry QG; > 1 = moist amplification)")

    # (b) do(T): mediated (condensation) share and δω/δω_QG slope at 24 h
    ax = axs[1]
    rows = []
    for lab, spec in pairs(a.do):
        f, _, w = spec.partition("::")
        h = json.load(open(f))["worlds"][w]["response"]
        h = h[[k for k in h if k.startswith("24")][0]]
        rows.append((lab, 100 * (1 - h.get("share_direct", 1.0)), h["slope_vs_qg"]))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], 0.6, color=ORDER[4])
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.2, yi, f"{r[1]:.1f} %  (slope {r[2]:.2f})", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, max(r[1] for r in rows) * 1.9 + 1)
    style(ax, "(b) do(T ± 0.5 K): share of δω mediated by condensation, 24 h",
          xlabel="indirect share (%)  [slope of δω on δω_QG]")

    # (c) 10-day trial: planetary low-level KE and synoptic mid-level KE (ratio to ERA5, day 10)
    ax = axs[2]
    T = json.load(open(a.trial))
    tn = pairs(a.trial_names)
    x = np.arange(len(tn))
    k1 = [T[v]["ke_ratio"]["850"]["n1-5"][9] for v, _ in tn]
    k2 = [T[v]["ke_ratio"]["500"]["n6-12"][9] for v, _ in tn]
    ax.bar(x - 0.2, k1, 0.38, color=ORDER[5], label="KE 850 hPa, n 1–5 (planetary)")
    ax.bar(x + 0.2, k2, 0.38, color=ORDER[6], label="KE 500 hPa, n 6–12 (synoptic)")
    ax.axhline(1.0, color=TEXT2, lw=0.8, ls=":")
    ax.set_xticks(x, [lab for _, lab in tn], fontsize=7)
    style(ax, "(c) 10-day trial (6 dates): kinetic energy / ERA5 at day 10", ylabel="ratio to ERA5")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    # (d–f) 2018 evaluation, 48 dates × 4 members
    R = json.load(open(a.eval))
    C = json.load(open(a.clim))["rmse"]["clim"] if a.clim else None
    en = pairs(a.eval_names)
    for ax, (var, unit, sc, title) in zip(axs[3:], (("t850", "K", 1.0, "(d) t850"), ("q700", "g/kg", 1000.0, "(e) q700"),
                                                     ("z500", "m²/s²", 1.0, "(f) z500"))):
        lead = None
        for k, (v, lab) in enumerate(en):
            yv = np.array(R[v]["rmse_mean"][var]) * sc
            lead = np.arange(1, len(yv) + 1)
            ax.plot(lead, yv, color=colour(lab), lw=1.8, marker="o", ms=3, label=lab)
        if C is not None and var in C:
            yc = np.array(C[var][: len(lead)]) * (sc if np.nanmax(C[var]) < 0.1 else 1.0)
            ax.plot(lead, yc, color=REF, lw=1.6, ls="--", label="climatology")
        style(ax, f"{title} RMSE, 2018 (ensemble mean)", xlabel="lead (days)", ylabel=unit)
        ax.legend(fontsize=7, frameon=False)
    if extra:
        # (g) the ω→Q feedback gain λ: least squares on closed-loop data vs the instrumental-variable estimate
        ax = axs[6]
        cv = pairs(a.conv)
        rows = []
        e = json.load(open(st[0][1]))["feedback_lambda_n6_12"]  # ERA5 of the whole year (has the analysed-ω rows)
        for reg in ("N mid", "S mid"):
            if f"{reg} (analysed ω)" in e:
                rows.append((f"ERA5 {reg[0]}H, analysed ω", e[f"{reg} (analysed ω)"]))
            rows.append((f"ERA5 {reg[0]}H, continuity ω", e[reg]))
        for n, f in cv[1:]:
            l = json.load(open(f))["feedback_lambda_n6_12"]
            for reg in ("N mid", "S mid"):
                rows.append((f"{n} {reg[0]}H", l[reg]))
        y = np.arange(len(rows))[::-1]
        ax.barh(y + 0.2, [r[1]["ols"] for r in rows], 0.38, color=ORDER[5], label="least squares (closed loop)")
        ax.barh(y - 0.2, [r[1]["iv"] for r in rows], 0.38, color=ORDER[6], label="instrument: dry QG ω")
        if a.ident:
            I = json.load(open(a.ident))["worlds"]
            nm = list(I)[-1]
            lam = I[nm]["response"]["mid n6-12"]["eps=0.5"]["lambda_day"]
            ax.axvline(lam, color=TEXT, lw=1.0, ls="--", label=f"do(T), model sub-steps: {lam:.2f}")
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
        ax.set_xlim(-0.45, 1.3)
        style(ax, "(g) ω→Q feedback gain λ, 30–65°, n 6–12", xlabel="λ = −⟨Q₁z⟩/⟨S_p ω z⟩ (share of adiabatic cooling given back)")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        # (h) synoptic baroclinic conversion relative to ERA5 on the same dates and leads
        ax = axs[7]
        ce = json.load(open(cv[0][1]))["conversion_n8_14"]
        for n, f in cv[1:]:
            c = json.load(open(f))["conversion_n8_14"]
            leads = sorted(int(k) for k in c if k in ce)
            ax.plot(np.array(leads) + 0.5, [c[str(k)]["C"] / ce[str(k)]["C"] for k in leads], color=colour(n), lw=1.8,
                    marker="o", ms=3, label=n)
        ax.axhline(1.0, color=TEXT2, lw=0.8, ls=":")
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(lo_, hi_ + 0.35 * (hi_ - lo_))  # head room for the legend
        style(ax, "(h) synoptic conversion −(R/p)⟨ωT⟩ / ERA5", xlabel="lead (days); n 8–14, 300–700 hPa", ylabel="ratio to ERA5")
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
