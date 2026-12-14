"""Temperature flow and temperature–wind coupling of ERA5 and of model forecasts (design.md §23).

Everything is computed the same way for ERA5 and for the models, from pairs of daily-mean states one day apart on the
5.625° pressure-level grid (x₀, x₁): tendencies are (x₁ − x₀)/1 day, everything else is evaluated at ½(x₀ + x₁).

1. One-day heat budget (thermodynamic energy equation, Wallace & Hobbs 7.36; Yanai et al. 1973 apparent heat source):
       Q₁/c_p = ∂T/∂t + V·∇T − S_p ω,    S_p = κT/p − ∂T/∂p  (static stability, > 0 for a stable column)
   with ω from the continuity equation integrated down from the top and O'Brien-corrected to vanish at pₛ. For a model
   Q₁ is its effective heating: what its column physics, Π field and numerics add to the dynamics.
2. Wind → temperature: horizontal advection, the vertical term S_p ω (descent warms), the eddy heat fluxes [v*T*] and
   [ω*T*], and ε = −cov(Q₁*, S_p ω*)/var(S_p ω*): the fraction of the adiabatic cooling of rising air (warming of sinking
   air) that the diabatic heating cancels (latent heat released in ascent; O'Gorman 2011's effective static stability).
3. Temperature → wind: thermal wind. The geostrophic shear between 850 and 300 hPa against the one implied by the layer
   temperature, −(R/f) ln(850/300) k × ∇T̄ (eddy parts, 25–70°): slope and correlation.
4. Causality: Liang (2014, 2021) information flow among the eddy (zonal-deviation) variables T̄ (850–300 hPa layer),
   v₈₅₀, ω₅₀₀ and ζ₅₀₀ in latitude bands. Linear estimator from the day pairs: A = C(x, ẋ)ᵀ C⁻¹,
   T_{j→i} = a_ij C_ij / C_ii (nats/day), normalised by Z_i = |a_ii| + Σ_j |T_{j→i}| + g_ii/(2 C_ii).

Sufficient statistics are kept per block (a month of ERA5, an initial date of a forecast) so that confidence intervals
come from resampling blocks.

    python scripts/heat_flow.py era5 --years 2015 2016 2017 --out runs/heat/era5_1517.npz
    python scripts/heat_flow.py era5 --dates-of runs/heat/members --out runs/heat/era5_matched.npz
    python scripts/heat_flow.py model --members runs/heat/members/core6.npy --out runs/heat/core6.npz
    python scripts/heat_flow.py report runs/heat/era5_1517.npz runs/heat/core6.npz ...
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import numpy as np

DATA = "/home/user/data/era5_5p625_daily"
LEV = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000], float)
P = LEV * 100.0
A, OMEGA, R, CP = 6.371e6, 7.292e-5, 287.04, 1004.6
KAP = R / CP
DAY = 86400.0
LAT = np.linspace(-87.1875, 87.1875, 32)
PHI = np.deg2rad(LAT)
COS = np.cos(PHI)
DLAM = np.deg2rad(5.625)
DPHI = np.deg2rad(5.625)
W_AREA = COS / COS.sum()
F_COR = 2 * OMEGA * np.sin(PHI)
BANDS = {"S polar": (-90, -60), "S mid": (-60, -30), "tropics": (-20, 20), "N mid": (30, 60), "N polar": (60, 90)}
CAUSAL_BANDS = {"S mid": (-65, -30), "tropics": (-20, 20), "N mid": (30, 65)}
CAUSAL_VARS = ("T", "v850", "w500", "z500")
REG_LEVELS = (300, 500, 700, 850)


def unpack(x):
    """[..., 66, 32, 64] → dict of u, v, t, z, q [..., 13, 32, 64] and sp [..., 32, 64]."""
    out = {k: x[..., 13 * i:13 * (i + 1), :, :] for i, k in enumerate(("u", "v", "t", "z", "q"))}
    out["sp"] = x[..., 65, :, :]
    return out


def ddx(f):
    return (np.roll(f, -1, -1) - np.roll(f, 1, -1)) / (2 * DLAM * A * COS[:, None])


def ddphi(f):
    return np.gradient(f, DPHI, axis=-2)


def divergence(u, v):
    return ddx(u) + ddphi(v * COS[:, None]) / (A * COS[:, None])


def vorticity(u, v):
    return ddx(v) - ddphi(u * COS[:, None]) / (A * COS[:, None])


def omega(u, v, sp):
    """ω (Pa/s) on the levels from −∂ω/∂p = ∇·V, integrated down from ω(0) = 0, levels below the ground carrying no
    divergence, then O'Brien (1970) corrected so that ω(pₛ) = 0."""
    D = divergence(u, v)
    below = P[:, None, None] > sp[..., None, :, :]
    D = np.where(below, 0.0, D)
    w = np.zeros_like(D)
    w[..., 0, :, :] = -D[..., 0, :, :] * P[0]
    for k in range(1, len(P)):
        w[..., k, :, :] = w[..., k - 1, :, :] - 0.5 * (D[..., k, :, :] + D[..., k - 1, :, :]) * (P[k] - P[k - 1])
    # ω at the surface: continue the last level above ground down to pₛ
    k_last = np.clip((~below).sum(-3) - 1, 0, len(P) - 1)
    w_last = np.take_along_axis(w, k_last[..., None, :, :], -3)[..., 0, :, :]
    d_last = np.take_along_axis(D, k_last[..., None, :, :], -3)[..., 0, :, :]
    w_s = w_last - d_last * (sp - P[k_last])
    w = w - (P[:, None, None] / sp[..., None, :, :]) * w_s[..., None, :, :]
    return np.where(below, 0.0, w)


def fields(x0, x1):
    """Heat-budget terms and coupling variables of day pairs [N, 66, 32, 64] (float64, per second)."""
    a, b = unpack(x0.astype(np.float64)), unpack(x1.astype(np.float64))
    m = {k: 0.5 * (a[k] + b[k]) for k in a}
    u, v, t, sp = m["u"], m["v"], m["t"], m["sp"]
    w = omega(u, v, sp)
    dTdp = np.gradient(t, P, axis=-3)
    S = KAP * t / P[:, None, None] - dTdp
    tend = (b["t"] - a["t"]) / DAY
    adv = -(u * ddx(t) + v * ddphi(t) / A)
    vert = S * w
    q1 = tend - adv - vert
    above = P[:, None, None] < sp[..., None, :, :] - 1000.0
    # layer temperature 850–300 hPa (weights Δ ln p) and its thermal wind
    ks = [list(LEV).index(p) for p in (300, 400, 500, 600, 700, 850)]
    wl = np.gradient(np.log(P[ks]))
    tbar = (t[..., ks, :, :] * wl[:, None, None]).sum(-3) / wl.sum()
    ln = np.log(850.0 / 300.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ut = -(R / F_COR[:, None]) * ln * ddphi(tbar) / A
        vt = (R / F_COR[:, None]) * ln * ddx(tbar)
    i3, i8, i5 = list(LEV).index(300), list(LEV).index(850), list(LEV).index(500)
    return dict(tend=tend, adv=adv, vert=vert, q1=q1, S=S, w=w, above=above, t=t, u=u, v=v,
                tbar=tbar, ut=ut, vt=vt, du=u[..., i3, :, :] - u[..., i8, :, :], dv=v[..., i3, :, :] - v[..., i8, :, :],
                zeta500=vorticity(u[..., i5, :, :], v[..., i5, :, :]),
                tbar1=None, a=a, b=b, sp=sp)


def eddy(f):
    return f - f.mean(-1, keepdims=True)


def band_mask(lo, hi):
    return (LAT >= lo) & (LAT <= hi)


def causal_vars(x):
    """Eddy causal variables of single states [N, 66, 32, 64] → [N, 4, 32, 64]."""
    d = unpack(x.astype(np.float64))
    ks = [list(LEV).index(p) for p in (300, 400, 500, 600, 700, 850)]
    wl = np.gradient(np.log(P[ks]))
    tbar = (d["t"][..., ks, :, :] * wl[:, None, None]).sum(-3) / wl.sum()
    i8, i5 = list(LEV).index(850), list(LEV).index(500)
    w = omega(d["u"], d["v"], d["sp"])[..., i5, :, :]
    z = vorticity(d["u"][..., i5, :, :], d["v"][..., i5, :, :])
    return np.stack([eddy(tbar), eddy(d["v"][..., i8, :, :]), eddy(w), eddy(z)], 1)


def block_stats(x0, x1):
    """Sufficient statistics of one block of day pairs."""
    f = fields(x0, x1)
    out = {}
    ab = f["above"]
    wlat = COS[:, None] * np.ones(64)
    # 1. heat budget profiles by band (K/day, area weighted, above ground)
    for name, (lo, hi) in BANDS.items():
        bm = band_mask(lo, hi)[:, None] * np.ones(64, bool)
        wgt = (ab & bm) * wlat
        out[f"prof_w|{name}"] = wgt.sum((0, 2, 3))
        for k in ("tend", "adv", "vert", "q1"):
            out[f"prof_{k}|{name}"] = (f[k] * DAY * wgt).sum((0, 2, 3))
    wg = ab * wlat
    out["prof_w|global"] = wg.sum((0, 2, 3))
    for k in ("tend", "adv", "vert", "q1"):
        out[f"prof_{k}|global"] = (f[k] * DAY * wg).sum((0, 2, 3))
    # zonal-mean Q1 and vertical term at 500 hPa by latitude
    i5 = list(LEV).index(500)
    out["zm_q1_500"] = (f["q1"][:, i5] * DAY).mean(-1).sum(0)
    out["zm_vert_500"] = (f["vert"][:, i5] * DAY).mean(-1).sum(0)
    out["zm_n"] = np.full(32, x0.shape[0], float)
    # 2. ε: Q1* on (S ω)* by band, level, sign of ω (eddy parts)
    for name, (lo, hi) in BANDS.items():
        bm = band_mask(lo, hi)
        for p in REG_LEVELS:
            k = list(LEV).index(p)
            X = eddy(f["vert"][:, k]) * DAY
            Y = eddy(f["q1"][:, k]) * DAY
            ok = f["above"][:, k] & bm[:, None]
            for sgn, sel in (("up", f["w"][:, k] < 0), ("down", f["w"][:, k] >= 0), ("all", np.ones_like(ok))):
                s = ok & sel
                xs, ys = X[s], Y[s]
                out[f"eps|{name}|{p}|{sgn}"] = np.array([s.sum(), xs.sum(), ys.sum(), (xs * xs).sum(), (xs * ys).sum(),
                                                       (ys * ys).sum()])
    # 3. thermal wind (eddy parts), 25–70° both hemispheres
    for name, (lo, hi) in (("S", (-70, -25)), ("N", (25, 70))):
        bm = band_mask(lo, hi)
        X = np.concatenate([eddy(f["ut"])[:, bm].ravel(), eddy(f["vt"])[:, bm].ravel()])
        Y = np.concatenate([eddy(f["du"])[:, bm].ravel(), eddy(f["dv"])[:, bm].ravel()])
        out[f"tw|{name}"] = np.array([X.size, X.sum(), Y.sum(), (X * X).sum(), (X * Y).sum(), (Y * Y).sum()])
    # eddy fluxes by latitude
    for p in (850, 500):
        k = list(LEV).index(p)
        ts, vs, ws = eddy(f["t"][:, k]), eddy(f["v"][:, k]), eddy(f["w"][:, k])
        out[f"vT_{p}"] = (vs * ts).mean(-1).sum(0)
        out[f"wT_{p}"] = (ws * ts).mean(-1).sum(0)
        out[f"TT_{p}"] = (ts * ts).mean(-1).sum(0)
        out[f"vv_{p}"] = (vs * vs).mean(-1).sum(0)
        out[f"ww_{p}"] = (ws * ws).mean(-1).sum(0)
    # 4. causality: eddy variables at x0 and their one-day change
    c0, c1 = causal_vars(x0), causal_vars(x1)
    for name, (lo, hi) in CAUSAL_BANDS.items():
        bm = band_mask(lo, hi)
        X = np.moveaxis(c0[:, :, bm], 1, -1).reshape(-1, 4)
        dX = np.moveaxis((c1 - c0)[:, :, bm], 1, -1).reshape(-1, 4)  # per day
        out[f"liang|{name}"] = np.concatenate([[X.shape[0]], X.sum(0), dX.sum(0), (X.T @ X).ravel(),
                                               (X.T @ dX).ravel(), (dX.T @ dX).ravel()])
    return out


# ------------------------------------------------------------------ statistics from summed blocks

def regress(s):
    n, sx, sy, sxx, sxy, syy = s
    cxx = sxx / n - (sx / n) ** 2
    cxy = sxy / n - sx * sy / n ** 2
    cyy = syy / n - (sy / n) ** 2
    return cxy / cxx, cxy / np.sqrt(cxx * cyy)


def liang(s, dt_days=1.0):
    """Information flows T[i, j] = T_{j→i} (nats/day) and normalised τ[i, j] from summed sufficient statistics."""
    d = 4
    n = s[0]
    mx, md = s[1:1 + d] / n, s[1 + d:1 + 2 * d] / n
    o = 1 + 2 * d
    Sxx = s[o:o + d * d].reshape(d, d) / n - np.outer(mx, mx)
    Sxd = s[o + d * d:o + 2 * d * d].reshape(d, d) / n - np.outer(mx, md)
    Sdd = s[o + 2 * d * d:o + 3 * d * d].reshape(d, d) / n - np.outer(md, md)
    Sxd, Sdd = Sxd / dt_days, Sdd / dt_days ** 2
    Am = np.linalg.solve(Sxx, Sxd).T  # ẋ ≈ A x : A = C(ẋ, x) C⁻¹
    T = Am * Sxx / np.diag(Sxx)[:, None]  # T[i, j] = a_ij C_ij / C_ii
    resid = Sdd - Am @ Sxd - Sxd.T @ Am.T + Am @ Sxx @ Am.T
    g = dt_days * np.diag(resid)
    Tn = T.copy()
    np.fill_diagonal(Tn, 0.0)
    Z = np.abs(np.diag(Am)) + np.abs(Tn).sum(1) + g / (2 * np.diag(Sxx))
    return Tn, Tn / Z[:, None], Am


def summarise(blocks, idx=None):
    keys = blocks[0].keys()
    sel = blocks if idx is None else [blocks[i] for i in idx]
    return {k: sum(b[k] for b in sel) for k in keys}


def headline(S):
    """The numbers reported in design.md §23 from summed statistics."""
    out = {}
    for name in list(BANDS) + ["global"]:
        wsum = S[f"prof_w|{name}"]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"profile|{name}"] = {k: (S[f"prof_{k}|{name}"] / wsum).tolist() for k in ("tend", "adv", "vert", "q1")}
    for name in BANDS:
        for p in REG_LEVELS:
            for sgn in ("up", "down", "all"):
                b, r = regress(S[f"eps|{name}|{p}|{sgn}"])
                out[f"eps|{name}|{p}|{sgn}"] = [-b, -r]
    for h in ("S", "N"):
        out[f"thermal_wind|{h}"] = list(regress(S[f"tw|{h}"]))
    n = S["zm_n"]
    for p in (850, 500):
        out[f"vT_{p}"] = (S[f"vT_{p}"] / n).tolist()
        out[f"wT_{p}"] = (S[f"wT_{p}"] / n).tolist()
        out[f"corr_wT_{p}"] = (S[f"wT_{p}"] / np.sqrt(S[f"ww_{p}"] * S[f"TT_{p}"])).tolist()
        out[f"corr_vT_{p}"] = (S[f"vT_{p}"] / np.sqrt(S[f"vv_{p}"] * S[f"TT_{p}"])).tolist()
        out[f"sdT_{p}"] = np.sqrt(S[f"TT_{p}"] / n).tolist()
        out[f"sdw_{p}"] = np.sqrt(S[f"ww_{p}"] / n).tolist()
    out["zm_q1_500"] = (S["zm_q1_500"] / n).tolist()
    out["zm_vert_500"] = (S["zm_vert_500"] / n).tolist()
    for name in CAUSAL_BANDS:
        T, tau, Am = liang(S[f"liang|{name}"])
        out[f"liang_T|{name}"] = T.tolist()
        out[f"liang_tau|{name}"] = tau.tolist()
    return out


def bootstrap(blocks, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    nb = len(blocks)
    reps = [headline(summarise(blocks, rng.integers(0, nb, nb))) for _ in range(n_boot)]
    lo, hi = {}, {}
    for k in reps[0]:
        if isinstance(reps[0][k], dict):
            continue
        a = np.array([r[k] for r in reps], float)
        lo[k] = np.nanpercentile(a, 2.5, 0).tolist()
        hi[k] = np.nanpercentile(a, 97.5, 0).tolist()
    return lo, hi


def save(path, blocks, meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    head = headline(summarise(blocks))
    lo, hi = bootstrap(blocks)
    json.dump({"meta": meta, "value": head, "lo": lo, "hi": hi, "n_blocks": len(blocks)},
              open(path.replace(".npz", ".json"), "w"))
    np.savez(path, **{f"{i}::{k}": v for i, b in enumerate(blocks) for k, v in b.items()})
    print("saved", path, len(blocks), "blocks", flush=True)


def load_year(y, var):
    return np.load(os.path.join(DATA, str(y), f"{var}.npy"), mmap_mode="r")


def era5_states(y, idx):
    arrs = [load_year(y, v)[idx] for v in ("u", "v", "t", "z", "q")]
    sp = load_year(y, "sp")[idx][:, None]
    return np.concatenate(arrs + [sp], 1).astype(np.float32)


def run_era5(a):
    blocks = []
    if a.dates_of:
        times = np.load(os.path.join(a.dates_of, "times.npy"))
        for t in times:
            d0 = dt.datetime.fromtimestamp(float(t), dt.timezone.utc)
            j = (d0 - dt.datetime(d0.year, 1, 1, tzinfo=dt.timezone.utc)).days
            idx = np.arange(j + 1, min(j + 11, 365))  # valid days 1..10 as for the forecasts' own pairs
            x = era5_states(d0.year, idx)
            blocks.append(block_stats(x[:-1], x[1:]))
        meta = {"source": "ERA5", "dates_of": a.dates_of, "pairs": "valid days 1→2 … 9→10 of each initial date"}
    else:
        for y in a.years:
            n = load_year(y, "t").shape[0]
            for m0 in range(0, n - 1, 30):
                idx = np.arange(m0, min(m0 + 31, n))
                x = era5_states(y, idx)
                blocks.append(block_stats(x[:-1], x[1:]))
                print(y, m0, flush=True)
        meta = {"source": "ERA5", "years": a.years, "pairs": "consecutive days, 30-day blocks"}
    save(a.out, blocks, meta)


def run_model(a):
    mem = np.load(a.members, mmap_mode="r")  # [N, M, D, 66, 32, 64]
    blocks = []
    for i in range(mem.shape[0]):
        x = np.asarray(mem[i], np.float32)  # [M, D, C, H, W]
        x0 = x[:, :-1].reshape(-1, *x.shape[2:])
        x1 = x[:, 1:].reshape(-1, *x.shape[2:])
        blocks.append(block_stats(x0, x1))
        print(os.path.basename(a.members), i, flush=True)
    save(a.out, blocks, {"source": a.members, "members": int(mem.shape[1]), "pairs": "forecast days 1→2 … 9→10"})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("era5")
    e.add_argument("--years", type=int, nargs="*", default=[2015, 2016, 2017])
    e.add_argument("--dates-of", default=None, help="a members directory: use the valid days of its forecasts")
    e.add_argument("--out", required=True)
    m = sub.add_parser("model")
    m.add_argument("--members", required=True)
    m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"era5": run_era5, "model": run_model}[a.cmd](a)


if __name__ == "__main__":
    main()
