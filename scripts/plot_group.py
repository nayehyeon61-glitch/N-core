"""Figure of design.md §51: the orientation group integral.

    python scripts/plot_group.py OUT.png JW.json PURE_DESIGN.json PURE_RANDOM_VS_DESIGN.json [V6.json [V6G.json [K]]]

Panels: (a) the JW steady state: rms departure of pₛ of one orientation and of 4-orientation means; (b) pure core z500
RMSE gain of the 4-orientation mean over the default orientation (paired, 95 %); (c, optional) v6 ensembles built of
one-member runs of the hybrid v6 world (Π·Itô fitted over 4 orientations): orientation members against
seed-only members (ensemble mean and CRPS of 4 members; V6G: ensemble mean of K members, K = 6 or 8)."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GRAY, GREEN = "#2a6fdb", "#e07b39", "#8a8f98", "#2f9e72"


def main():
    out, jw, pd, prd = sys.argv[1:5]
    v6 = sys.argv[5] if len(sys.argv) > 5 else None
    v6g = sys.argv[6] if len(sys.argv) > 6 else None
    K6 = int(sys.argv[7]) if len(sys.argv) > 7 else 6  # members of the V6G ensembles
    n = 3 if v6 else 2
    fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 3.8), dpi=150)
    j = json.load(open(jw))
    days = np.arange(1, j["days"] + 1)
    singles = np.array(list(j["single_rms"].values()))
    ax[0].fill_between(days, singles.min(0), singles.max(0), color=GRAY, alpha=0.25, lw=0, label="one orientation (7)")
    ax[0].plot(days, j["mean_rms"]["default"], color=GRAY, lw=2, label="default orientation")
    ax[0].plot(days, j["mean_rms"]["design4"], color=BLUE, lw=2, label="mean of 4, designed")
    ax[0].plot(days, j["mean_rms"]["random4"], color=ORANGE, lw=2, ls="--", label="mean of 4, random")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("day")
    ax[0].set_ylabel("rms of pₛ − 1000 hPa (hPa)")
    ax[0].set_title("(a) JW steady jet on turned meshes", loc="left", fontsize=10)
    ax[0].legend(fontsize=7, frameon=False)
    d = json.load(open(pd))["z500"]["paired"]["mean"]
    r = json.load(open(prd))["z500"]["paired"]["mean"]
    x = np.arange(1, len(d) + 1)
    for rows, col, lab, off in ((d, BLUE, "designed 4 − default", -0.12),):
        v = np.array(rows)
        ax[1].errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, fmt="o-", ms=4,
                       lw=1.5, capsize=2, label=lab)
    v = np.array(r)
    ax[1].errorbar(x + 0.12, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=ORANGE, fmt="s--", ms=4,
                   lw=1.5, capsize=2, label="designed 4 − random 4")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xlabel("lead (days)")
    ax[1].set_ylabel("Δ RMSE z500 (m²/s²)")
    ax[1].set_title("(b) pure core, 48 dates of 2018", loc="left", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False)
    if v6:
        s = json.load(open(v6))["z500"]["paired"]
        for key, col, mk, lab in (("mean", BLUE, "o-", "ensemble mean"), ("crps", GREEN, "s--", "CRPS")):
            v = np.array(s[key])
            ax[2].errorbar(x[:len(v)], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, fmt=mk,
                           ms=4, lw=1.5, capsize=2, label=f"{lab} of 4")
        if v6g:
            s = json.load(open(v6g))["z500"]["paired"]
            v = np.array(s["mean"])
            ax[2].errorbar(x[:len(v)] + 0.15, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=ORANGE,
                           fmt="^-.", ms=4, lw=1.5, capsize=2,
                           label=f"ensemble mean of {K6}: orientations − seeds")
        ax[2].axhline(0, color="k", lw=0.6)
        ax[2].set_xlabel("lead (days)")
        ax[2].set_ylabel("Δ z500 (m²/s²)")
        ax[2].set_title("(c) hybrid v6 with Π: orientations − seeds", loc="left", fontsize=10)
        ax[2].legend(fontsize=7, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main()
