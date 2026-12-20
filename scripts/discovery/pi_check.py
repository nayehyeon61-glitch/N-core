"""Basic check before distilling Π_T into formulas: how much of the integral PINN's temperature forcing can LOCAL terms
explain at all? Least squares on a generous library (global coefficients, then one coefficient per layer), fitted on
2016 states and scored on 2017 (area × layer-mass weighted R²)."""
import argparse, json, os, time
import numpy as np, torch
from ncore.discovery.pi_target import PiTarget
from ncore.dynamics.primitive import KAPPA

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--out", default="runs/discovery/pi_check.json")
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--part", default="all", choices=["all", "law"], help="law = Π_T minus its seasonal source")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
t0 = time.time()
P = PiTarget(a.data)
core = P.core
print(f"world built {time.time() - t0:.0f} s", flush=True)

def dates(year, n):
    return [str(np.datetime64(f"{year}-01-03") + np.timedelta64(int(d), "D")) for d in np.linspace(0, 355, n).astype(int)]

def collect(dd):
    X, Y, W = [], [], []
    for i in range(0, len(dd), 4):
        s, doy, _, _ = P.states(dd[i:i + 4])
        y = P.forcing_T(s, doy)
        if a.part == "law":
            y = y - P.source_T(doy)
        cap = {}
        core.adiabatic_mode, core.adiabatic_fn = "candidate", lambda c: (cap.update(c), KAPPA * c["T"] * c["omega_p"])[1]
        with torch.no_grad():
            core.tendency(s)
        core.adiabatic_mode, core.adiabatic_fn = "original", None
        Ta = P.anomaly_T(s, doy)
        lap = core.lap_cells
        D = core.DIV(s.u)
        T, w, q = cap["T"], cap["omega_p"], s.q
        feats = {"Ta": Ta, "lap Ta": lap(Ta), "lap2 Ta": lap(lap(Ta)), "T omega_p": T * w, "Ta omega_p": Ta * w,
                 "omega_p": w, "D": D, "T D": T * D, "q": q, "lap q": lap(q), "one": torch.ones_like(T)}
        X.append(torch.stack([f.double() for f in feats.values()], -1))
        Y.append(y.double())
        dp = core.layer_dp(torch.exp(s.lnps)) if core.hybrid is not None else torch.exp(s.lnps).unsqueeze(-2) * core.dsigma[:, None]
        W.append((core.area_cell * dp).double())
    return torch.cat(X), torch.cat(Y), torch.cat(W), list(feats)

Xtr, Ytr, Wtr, names = collect(dates(2016, a.n))
Xva, Yva, Wva, _ = collect(dates(2017, a.n // 2))
print(f"data {time.time() - t0:.0f} s  Π_T rms {float(Ytr.pow(2).mean().sqrt()):.3e} K/s", flush=True)

def r2(pred, y, w):
    return float(1 - (w * (y - pred) ** 2).sum() / (w * (y - (w * y).sum() / w.sum()) ** 2).sum())

def fit(cols, per_level):
    Xt, Xv = Xtr[..., cols], Xva[..., cols]
    sc = Xt.pow(2).mean((0, 1, 2)).sqrt().clamp_min(1e-30)
    Xt, Xv = Xt / sc, Xv / sc
    if not per_level:
        sw = Wtr.sqrt()[..., None]
        c = torch.linalg.lstsq((Xt * sw).reshape(-1, len(cols)), (Ytr * Wtr.sqrt()).reshape(-1, 1)).solution
        return r2((Xt @ c)[..., 0], Ytr, Wtr), r2((Xv @ c)[..., 0], Yva, Wva)
    pt, pv = torch.zeros_like(Ytr), torch.zeros_like(Yva)
    for k in range(Ytr.shape[1]):
        sw = Wtr[:, k].sqrt()[..., None]
        c = torch.linalg.lstsq((Xt[:, k] * sw).reshape(-1, len(cols)), (Ytr[:, k] * Wtr[:, k].sqrt()).reshape(-1, 1)).solution
        pt[:, k], pv[:, k] = (Xt[:, k] @ c)[..., 0], (Xv[:, k] @ c)[..., 0]
    return r2(pt, Ytr, Wtr), r2(pv, Yva, Wva)

res = {"names": names, "single": {}, "all": {}}
for j, n in enumerate(names):
    if n == "one":
        continue
    res["single"][n] = {"global": fit([j, names.index("one")], False), "per_level": fit([j, names.index("one")], True)}
allc = list(range(len(names)))
res["all"] = {"global": fit(allc, False), "per_level": fit(allc, True)}
# Π_T by layer (rms) and the fraction of its variance that is the per-cell time mean (a fixed source, no formula)
res["rms_by_level"] = Ytr.pow(2).mean((0, 2)).sqrt().tolist()
mean_field = Ytr.mean(0, keepdim=True)
res["time_mean_fraction_val"] = r2(mean_field.expand_as(Yva), Yva, Wva)
json.dump(res, open(a.out, "w"), indent=1)
for k, v in res["single"].items():
    print(f"{k:12s} R² train/val global {v['global'][0]:.3f}/{v['global'][1]:.3f}  per-level {v['per_level'][0]:.3f}/{v['per_level'][1]:.3f}")
print("all", res["all"], "time-mean field val R²", round(res["time_mean_fraction_val"], 3), f"({time.time() - t0:.0f} s)")
