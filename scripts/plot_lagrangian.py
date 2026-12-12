"""Figure of design.md §27: energy conversion of temperature, water vapour, wind and the sun, and the Lagrangian Π law.

  python scripts/plot_lagrangian.py --conv docs/results/lagrangian/conversion_era5_core71.json \
      --conv8 docs/results/lagrangian/conversion_era5_core8.json --fit docs/results/pifield/fit_v8.json \
      --paired docs/results/lagrangian/paired_v8_vs_v71.json --out docs/results/lagrangian/lagrangian.png
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_ERA, C_V71, C_V8 = "#5b6b7f", "#257de0", "#f47230"
OPC = {"dyn": "#5b6b7f", "hyper": "#9a9a9a", "clim": "#d94c8a", "surf": "#00b894", "comm": "#8e5cd9",
       "pi_src": "#f4b030", "pi_state": "#f47230", "cond": "#257de0", "obs": "#191919"}
OPN = {"dyn": "dynamics", "hyper": "∇⁴ diffusion", "clim": "relaxation − closure", "surf": "surface", "comm": "commutator",
       "pi_src": "Π source J", "pi_state": "Π state law", "cond": "condensation", "obs": "observed change"}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", required=True)
    ap.add_argument("--conv8", default=None)
    ap.add_argument("--fit", default=None)
    ap.add_argument("--paired", default=None)
    ap.add_argument("--contact", default=None, help="contact_check.py output")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = json.load(open(a.conv))
    c8 = json.load(open(a.conv8)) if a.conv8 and os.path.exists(a.conv8) else None
    fit = json.load(open(a.fit)) if a.fit and os.path.exists(a.fit) else None
    pr = json.load(open(a.paired)) if a.paired and os.path.exists(a.paired) else None
    ct = json.load(open(a.contact)) if a.contact and os.path.exists(a.contact) else None
    bands = c["bands"][:3]
    fig, axes = plt.subplots(2, 4 if ct else 3, figsize=(22.5 if ct else 17, 9.6))

    # (a) global thermodynamic throughput
    ax = axes[0, 0]
    g = c["global_mean_W_m2"]
    rows = [("evaporation", g["E_era5"], g["E_model"]), ("sensible heat", g["SH_era5"], g["SH_model"]),
            ("condensation L·P", g["LP_era5"], g["LP_model"]),
            ("radiative cooling role", -(g["LP_era5"] + g["SH_era5"]), g["clim_heat"]),
            ("Π source heating", 0.0, g["pi_src_heat"])]
    y = np.arange(len(rows))
    ax.barh(y - 0.18, [r[1] for r in rows], 0.34, color=C_ERA, label="ERA5 2018 (radiation: −(L·P + SH))")
    ax.barh(y + 0.18, [r[2] for r in rows], 0.34, color=C_V71, label="core v7.1 operators on the same states")
    for i, r in enumerate(rows):
        for v, dy in ((r[1], -0.18), (r[2], 0.18)):
            if v:
                ax.text(v + (2 if v >= 0 else -2), i + dy, f"{v:.0f}", va="center", ha="left" if v >= 0 else "right",
                        fontsize=7, color=TEXT2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlim(-130, 130)
    ax.invert_yaxis()
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    style(ax, "(a) global mean energy flows (W/m²), 24 dates", "W/m²")

    # (b) APE → KE conversion by band
    ax = axes[0, 1]
    x = np.arange(len(bands))
    o = c["observed"]
    ax.bar(x - 0.2, o["C_era5"][:3], 0.38, color=C_ERA, label="ERA5, analysed ω")
    ax.bar(x + 0.2, o["C_model"][:3], 0.38, color=C_V71, label="core, its own σ-level ω")
    for i in range(3):
        ax.text(i - 0.2, o["C_era5"][i] + 0.02, f"{o['C_era5'][i]:.2f}", ha="center", fontsize=7, color=TEXT2)
        ax.text(i + 0.2, o["C_model"][i] + 0.02, f"{o['C_model'][i]:.2f}", ha="center", fontsize=7, color=TEXT2)
    ax.set_xticks(x, bands)
    ax.legend(fontsize=7, frameon=False)
    style(ax, "(b) conversion APE → KE, −⟨ω′α′⟩ (W/m²)", "total wavenumber band", "W/m²")

    # (c) zonal-mean planetary APE budget by operator (A_Z)
    ax = axes[0, 2]
    ops = ["pi_src", "cond", "comm", "surf", "hyper", "pi_state", "clim", "dyn"]
    tz = c["total_work"]["zonal"]
    v71 = [tz[k]["APE"][0] for k in ops]
    yy = np.arange(len(ops) + 1)
    ax.barh(yy[:-1] - (0.18 if c8 else 0), v71, 0.34 if c8 else 0.6, color=[OPC[k] for k in ops],
            label="v7.1" if c8 else None)
    if c8:
        t8 = c8["total_work"]["zonal"]
        ax.barh(yy[:-1] + 0.18, [t8[k]["APE"][0] for k in ops], 0.34, color=[OPC[k] for k in ops], alpha=0.45,
                hatch="//", edgecolor="white", label="v8")
    s71 = sum(v71)
    ax.barh(yy[-1] - (0.18 if c8 else 0), s71, 0.34 if c8 else 0.6, color=TEXT)
    ax.text(s71 - 0.03, yy[-1] - (0.18 if c8 else 0), f"{s71:+.2f}", va="center", ha="right", fontsize=7, color=TEXT)
    if c8:
        s8 = sum(c8["total_work"]["zonal"][k]["APE"][0] for k in ops)
        ax.barh(yy[-1] + 0.18, s8, 0.34, color=TEXT, alpha=0.45, hatch="//", edgecolor="white")
        ax.text(s8 - 0.03, yy[-1] + 0.18, f"{s8:+.2f}", va="center", ha="right", fontsize=7, color=TEXT)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.axvline(tz["obs"]["APE"][0], color=TEXT2, lw=1, ls="--")
    ax.set_yticks(yy, [OPN[k] for k in ops] + ["sum (observed: dashed)"])
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.invert_yaxis()
    style(ax, "(c) zonal-mean APE of n1–5 (A_Z): who keeps the gradient", "W/m²")

    # (d) synoptic eddy work by reservoir
    ax = axes[1, 0]
    res = ["KE_rot", "KE_div", "APE", "LE"]
    ops_d = ["dyn", "cond", "surf", "hyper", "clim", "pi_state", "obs"]
    te = c["total_work"]["eddy"]
    w = 0.8 / len(ops_d)
    for j, k in enumerate(ops_d):
        vals = [te[k][r][1] for r in res]
        ax.bar(np.arange(len(res)) - 0.4 + (j + 0.5) * w, vals, w * 0.9, color=OPC[k], label=OPN[k])
    ax.set_xticks(np.arange(len(res)), ["KE_rot (co-exact)", "KE_div (exact)", "APE (T)", "LE (q)"])
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper right")
    style(ax, "(d) synoptic eddies n6–12: work on each reservoir (W/m², v7.1)", "", "W/m²")

    # (e) the Lagrangian law: conversion (antisymmetric) between reservoirs, flow form, n6–12 and all bands
    ax = axes[1, 1]
    if fit is not None and "conversion_flow" in fit:
        cv = fit["conversion_flow"]
        rr = cv["reservoirs"]
        M = np.array(cv["n6-12"]["conversion"])
        lim = np.abs(M).max() or 1.0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(len(rr)):
            for j in range(len(rr)):
                if i != j:
                    ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(M[i, j]) > 0.6 * lim else TEXT)
        gen = cv["n6-12"]["via_generation"]
        ax.set_xticks(range(len(rr)), rr, fontsize=7)
        ax.set_yticks(range(len(rr)), [f"{r}  (Γ {gen[r]:+.3f})" for r in rr], fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
        style(ax, "(e) Π v8 law, n6–12: conversion Ω into row from column (W/m²)", "from reservoir")
        ax.grid(False)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Π v8 law: fit pending", ha="center", va="center", color=TEXT2)

    # (f) forecasts: v8 − v7.1, paired over the 48 initial dates of 2018
    ax = axes[1, 2]
    if pr is not None:
        d = np.arange(1, len(pr["z500"]["diff"]) + 1)
        for k, col, sc, lab in (("z500", C_V71, 1 / 789.0, "z500"), ("t850", C_V8, 1 / 3.32, "t850"),
                                ("t500", "#d94c8a", 1 / 3.08, "t500"), ("q700", "#00b894", 1 / 0.0021, "q700"),
                                ("u850", "#8e5cd9", 1 / 5.65, "u850")):
            if k not in pr:
                continue
            dd, lo, hi = (np.array(pr[k][s]) for s in ("diff", "lo", "hi"))
            base = np.array(pr[k]["b"])
            ax.plot(d, 100 * dd / base, color=col, lw=2, label=lab)
            ax.fill_between(d, 100 * lo / base, 100 * hi / base, color=col, alpha=0.15, lw=0)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.legend(fontsize=7, frameon=False)
        style(ax, "(f) v8 − v7.1, ensemble-mean RMSE (% of v7.1, 95 % band)", "forecast day", "%")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "48-date evaluation pending", ha="center", va="center", color=TEXT2)

    if ct is not None:
        # (g) and (h) contact geometry: is the temperature–water exchange a move along dm = 0 (m = c_p T + L q)?
        parts = [("observed residual D", "observed residual", C_ERA), ("source J", "Π source J", OPC["pi_src"]),
                 ("flow: state law B x", "Π state law", OPC["pi_state"]),
                 ("flow: cross terms (T<-q, q<-T)", "Π cross terms T↔q", "#8e5cd9")]
        parts = [p for p in parts if p[0] in ct]
        bl = ["n1-5", "n6-12", "n13-24"]
        for ax, key, xs, title in (
                (axes[0, 3], "band", bl, "(g) corr(c_p δT, L δq) by scale, all levels"),
                (axes[1, 3], "layer", ["lower (σ > 0.7)", "middle (0.4–0.7)", "upper (σ < 0.4)"],
                 "(h) corr(c_p δT, L δq) by layer, n1–24")):
            w = 0.8 / len(parts)
            for j, (k, lab, col) in enumerate(parts):
                if key == "band":
                    vals = [ct[k].get(b, {}).get("all levels", {}).get("rho", np.nan) for b in xs]
                else:
                    vals = [np.nan] * len(xs)
                    tot = ct[k].get("n1-24") or ct[k].get("total", {})
                    vals = [tot.get(x, {}).get("rho", np.nan) for x in xs]
                ax.bar(np.arange(len(xs)) - 0.4 + (j + 0.5) * w, vals, w * 0.9, color=col, label=lab)
            ax.axhline(-1, color=OPC["cond"], lw=1.2, ls="--", label="condensation (dm = 0)")
            ax.axhline(0, color=TEXT2, lw=0.8)
            ax.set_ylim(-1.1, 1.0)
            ax.set_xticks(np.arange(len(xs)), xs, fontsize=7)
            ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2)
            style(ax, title, "", "correlation")

    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
