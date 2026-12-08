"""Merge results_*.json of a run into a markdown table and figures."""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

UNITS = {"t2m": "K", "u10": "m/s", "v10": "m/s", "z500": "m²/s²", "t850": "K"}
LABEL = {
    "interp": "bilinear",
    "reg": "회귀 E(y) (CorrDiff 1단계)",
    "fm_gaussian": "FM, μ=N(E(y),I) (CorrDiff형)",
    "fm_mu2nu": "FM, μ=N(E(y),σ_ML²) 선형",
    "fm_mu2nu_spectral": "FM, μ=N(E(y),σ_ML²) 스펙트럼",
}
ORDER = list(LABEL)


def main(run):
    run = Path(run)
    res, samples, truth = {}, {}, None
    for f in sorted(glob.glob(str(run / "results_*.json"))):
        r = json.loads(Path(f).read_text())
        ch, lat = r.pop("channels"), np.array(r.pop("lat"))
        res.update(r)
        s = torch.load(f.replace("results_", "samples_").replace(".json", ".pt"))
        samples.update(s["samples"])
        truth = s["truth"]
    names = [n for n in ORDER if n in res]
    lines = ["| 모델 | " + " | ".join(f"{c} RMSE / CRPS" for c in ch) + " | SSR (평균) |",
             "|---" * (len(ch) + 2) + "|"]
    for n in names:
        r = res[n]
        cells = [f"{r['rmse'][i]:.3g} / {r['crps'][i]:.3g}" for i in range(len(ch))]
        ssr = f"{np.mean(r['ssr']):.2f}" if "ssr" in r else "–"
        lines.append(f"| {LABEL[n]} | " + " | ".join(cells) + f" | {ssr} |")
    # high-wavenumber power ratio: zonal wavenumbers above LR Nyquist (k>32)
    lines += ["", "고파수(k>32, 저해상도에 없는 스케일) 파워 비 (모델/정답, 1이 이상적):", "",
              "| 모델 | " + " | ".join(ch) + " |", "|---" * (len(ch) + 1) + "|"]
    for n in names:
        sp, st = np.array(res[n]["spectrum"]), np.array(res[n]["spectrum_truth"])
        ratio = sp[:, 33:].sum(1) / st[:, 33:].sum(1)
        lines.append(f"| {LABEL[n]} | " + " | ".join(f"{x:.2f}" for x in ratio) + " |")
    (run / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
    fig, axs = plt.subplots(1, len(ch), figsize=(4 * len(ch), 3.4))
    for i, c in enumerate(ch):
        st = np.array(res[names[0]]["spectrum_truth"])[i]
        k = np.arange(len(st))
        axs[i].loglog(k[1:], st[1:], "k", lw=2, label="ERA5 2.8125°")
        for n in names:
            axs[i].loglog(k[1:], np.array(res[n]["spectrum"])[i, 1:], lw=1, label=n)
        axs[i].axvline(32, color="gray", ls=":")
        axs[i].set_title(c)
        axs[i].set_xlabel("zonal wavenumber")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run / "spectra.png", dpi=130)

    for ci in (0, 1):
        cols = ["truth"] + names
        fig, axs = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 2.2))
        tv = truth[0, ci].numpy()
        vmin, vmax = np.percentile(tv, [1, 99])
        for a, n in zip(axs, cols):
            img = tv if n == "truth" else samples[n][0, 0, ci].numpy()
            a.imshow(img, origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax)
            a.set_title(n, fontsize=8)
            a.axis("off")
        fig.tight_layout()
        fig.savefig(run / f"sample_{ch[ci]}.png", dpi=130)


if __name__ == "__main__":
    main(sys.argv[1])
