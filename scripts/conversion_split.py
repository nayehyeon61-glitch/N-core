"""Split the baroclinic conversion C(n) into ω amplitude, T amplitude and their cospectral correlation.

    C_B(p) = −(R/p) Σ_{n∈B} Σ_m ω̂ T̂ = −(R/p) a_B b_B r_B,   a_B² = Σ ω̂²,  b_B² = Σ T̂²   (band B, level p)

so C_model / C_ERA5 = (a_m/a_e)(b_m/b_e)(r_m/r_e): an amplitude deficit (a: vertical motion, b: temperature
waves) or a phase deficit (r: warm air not rising). Reads the spectra npz of ``evaluate.py --spectra-out``
(components "A", "C", "W"); averages are over ICs, so r_B is the variance-weighted correlation.

    python scripts/conversion_split.py runs/hybrid_v4/spectra.npz --band 8 14 --levels 300 700
"""
import argparse
import json

import numpy as np

R = 287.05


def split(d, name, band, lev_sel):
    comps = list(d["components"])
    e = d[f"E_{name}"]  # [lead, comp, level, n]
    p = np.asarray(d["levels"], dtype=float) * 100
    ca = R / (p * d["stability"])
    sl = slice(band[0], band[1] + 1)
    a2 = 2 * e[:, comps.index("W"), :, sl].sum(-1)  # Σ ω̂²  [lead, level]
    b2 = 2 * e[:, comps.index("A"), :, sl].sum(-1) / ca  # Σ T̂²
    cov = -e[:, comps.index("C"), :, sl].sum(-1) * p / R  # Σ ω̂ T̂
    c = e[:, comps.index("C"), :, sl].sum(-1)
    w = np.gradient(p)[lev_sel]  # mass weights over the chosen levels
    avg = lambda x: (x[:, lev_sel] * w).sum(-1) / w.sum()  # noqa: E731
    a, b = np.sqrt(avg(a2)), np.sqrt(avg(b2))
    r = avg(cov) / np.sqrt(avg(a2) * avg(b2) + 1e-300)
    return {"a": a, "b": b, "r": r, "C": avg(c)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--band", type=int, nargs=2, default=[8, 14])
    ap.add_argument("--levels", type=float, nargs=2, default=[300, 700], help="hPa range (inclusive)")
    ap.add_argument("--leads", type=int, nargs="*", default=[1, 3, 5, 10])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = np.load(a.npz, allow_pickle=True)
    lev = np.asarray(d["levels"], dtype=float)
    sel = np.where((lev >= a.levels[0]) & (lev <= a.levels[1]))[0]
    names = [k[2:] for k in d.files if k.startswith("E_")]
    ref = split(d, "era5", a.band, sel)
    out = {}
    print(f"band n={a.band[0]}–{a.band[1]}, {a.levels[0]:.0f}–{a.levels[1]:.0f} hPa; ratios to ERA5 at the same lead")
    print(f"{'model':<60} lead  a/aE   b/bE   r     rE    C/CE")
    for n in names:
        s = split(d, n, a.band, sel)
        out[n] = {}
        for k in a.leads:
            row = {"a_ratio": s["a"][k] / ref["a"][k], "b_ratio": s["b"][k] / ref["b"][k], "r": s["r"][k],
                   "r_era5": ref["r"][k], "C_ratio": s["C"][k] / ref["C"][k]}
            out[n][k] = {q: float(v) for q, v in row.items()}
            print(f"{n[:60]:<60} {k:>4}  {row['a_ratio']:.2f}  {row['b_ratio']:.2f}  {row['r']:.3f} {row['r_era5']:.3f} "
                  f"{row['C_ratio']:.2f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
