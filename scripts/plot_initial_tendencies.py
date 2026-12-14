"""Zonal-mean initial-tendency bias (ERA5 − model after one day) for several physics configurations (§14).

    python scripts/plot_initial_tendencies.py --runs none=runs/physics/it_2016_none_bias.npz \
        drag=runs/physics/it_2016_drag_bias.npz --out docs/results/physics_initial_tendencies.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
# diverging pair of the reference palette: blue ↔ red through a neutral gray
CMAP = LinearSegmentedColormap.from_list("div", ["#123f73", "#257de0", "#efefef", "#ec4647", "#8f1d1e"])
PANELS = [("t", 1.0, "T (K/day)", 1.5), ("u", 1.0, "u (m/s per day)", 2.0), ("q", 1e3, "q (g/kg per day)", 0.8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="LABEL=NPZ")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.runs]
    lat = np.linspace(-87.1875, 87.1875, 32)
    fig, axes = plt.subplots(len(runs), len(PANELS), figsize=(13, 2.7 * len(runs)), sharex=True, sharey=True,
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, (label, path) in enumerate(runs):
        d = np.load(path)
        for j, (v, scale, title, lim) in enumerate(PANELS):
            zm = d[v].mean(-1) * scale  # [L, H]
            ax = axes[i, j]
            im = ax.pcolormesh(lat, LEVELS, zm, cmap=CMAP, vmin=-lim, vmax=lim, shading="nearest")
            ax.set_ylim(1000, 50)
            ax.set_yscale("log")
            ax.set_yticks([1000, 850, 700, 500, 300, 200, 100, 50])
            ax.set_yticklabels(["1000", "850", "700", "500", "300", "200", "100", "50"])
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=0.2, lw=0.5)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{label}\npressure (hPa)", fontsize=9)
            if i == len(runs) - 1:
                ax.set_xlabel("latitude")
                fig.colorbar(im, ax=axes[:, j], orientation="horizontal", fraction=0.04, pad=0.02,
                             label=f"ERA5 − model, {title}")
    fig.suptitle("Initial-tendency bias after one day (2016, 48 dates): what the physics still has to supply",
                 fontsize=11)
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
