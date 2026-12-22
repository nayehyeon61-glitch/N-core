"""Skill of stored ensemble-mean forecasts by total-wavenumber band, in measures that do not reward a damped field:
anomaly correlation (ACC), the amplitude of the forecast anomaly against the analysed one, RMSE against climatology
and the share of the systematic (date-mean) error. Anomalies are against the day-of-year climatology of the
climatology years; bands are those of the mesh's Laplace–Beltrami eigenbasis.

  python -I scripts/scale_skill.py --data data/era5_5p625_daily --runs v6=runs/pifield_v6/eval/v6.mean.npy \
      kp=runs/complex/final/kp.mean.npy --out docs/results/complex/scale_skill.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ncore.forecast import Forecaster, to_arr  # noqa: E402
from ncore.stochastic.pifield import degrees  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-24": (13, 24), "all": (1, 999)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=MEAN.npy",
                    help="ensemble-mean arrays [dates, days, channels, H, W] saved by scripts/ito_exchange.py")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--ic-stride", type=int, default=1, help="every k-th of those dates (as scripts/ito_exchange.py)")
    ap.add_argument("--channels", nargs="+", default=["z500", "t850"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    fc = Forecaster(a.data, {"w": "core+sp"})
    m = fc.models["w"]
    core = m.core
    deg = degrees(core.hm_mu, float(core.ops.mesh.radius)).numpy()
    fwd = core.hm_fwd.double()
    order = ["u", "v", "t", "z", "q"]
    ch = {c: order.index(c[0]) * fc.L + fc.levels.index(int(c[1:])) for c in a.channels}
    arrs = {k: np.load(v, mmap_mode="r") for k, v in (s.split("=", 1) for s in a.runs)}
    D = next(iter(arrs.values())).shape[1]
    ics = np.linspace(0, 354, a.n_ics).astype(int)[::a.ic_stride]
    dates = [(dt.date(a.year, 1, 1) + dt.timedelta(days=int(i))).isoformat() for i in ics]

    def coef(x):  # [n, D, H, W] → [n, D, modes]
        n = x.shape[0]
        msh = m.remap.scalar_to_mesh(torch.as_tensor(np.ascontiguousarray(x.reshape(n * D, 1, *x.shape[2:]))).float())
        return (msh[:, 0].double() @ fwd).numpy().reshape(n, D, -1)

    store = {}
    for i0 in range(0, len(dates), 6):
        x0, t0 = fc.initial_state(dates[i0:i0 + 6])
        tr = np.asarray(fc.truth(t0, D))
        cl = np.stack([np.asarray(fc.climatology((t0 + 86400.0 * (d + 1)).tolist())) for d in range(D)], 1)
        a0 = np.asarray(to_arr(x0))
        for v, c in ch.items():
            o = coef(tr[:, :, c] - cl[:, :, c])
            fcs = {k: np.asarray(arr[i0:i0 + 6][:, :, c]) - cl[:, :, c] for k, arr in arrs.items()}
            fcs["persistence"] = np.repeat(a0[:, None, c], D, 1) - cl[:, :, c]
            for k, f in fcs.items():
                store.setdefault((v, k), {"f": [], "o": []})
                store[(v, k)]["f"].append(coef(f))
                store[(v, k)]["o"].append(o)
    res = {}
    for (v, k), d in store.items():
        F, O = np.concatenate(d["f"]), np.concatenate(d["o"])  # [dates, D, modes]
        E = F - O
        for b, (lo, hi) in BANDS.items():
            s = (deg >= lo) & (deg <= hi)
            mse = (E[..., s] ** 2).sum(-1).mean(0)
            f2, o2 = (F[..., s] ** 2).sum(-1), (O[..., s] ** 2).sum(-1)
            acc = ((F[..., s] * O[..., s]).sum(-1) / (np.sqrt(f2 * o2) + 1e-30)).mean(0)
            res.setdefault(v, {}).setdefault(k, {})[b] = {
                "acc": acc.round(4).tolist(), "amplitude": np.sqrt(f2.mean(0) / o2.mean(0)).round(4).tolist(),
                "rmse_over_clim": np.sqrt(mse / o2.mean(0)).round(4).tolist(),
                "systematic_share": ((E[..., s].mean(0) ** 2).sum(-1) / mse).round(4).tolist()}
    names = list(arrs)
    if len(names) == 2:  # paired bootstrap over the dates of the ACC difference (first − second)
        rng = np.random.default_rng(0)
        for v in ch:
            for b, (lo, hi) in BANDS.items():
                s = (deg >= lo) & (deg <= hi)
                per = []
                for k in names:
                    F, O = np.concatenate(store[(v, k)]["f"]), np.concatenate(store[(v, k)]["o"])
                    per.append((F[..., s] * O[..., s]).sum(-1) / (np.sqrt((F[..., s] ** 2).sum(-1) * (O[..., s] ** 2).sum(-1)) + 1e-30))
                dd = per[0] - per[1]
                boot = dd[rng.integers(0, len(dd), (4000, len(dd)))].mean(1)
                res[v].setdefault("acc_paired", {})[b] = {"a": names[0], "b": names[1], "diff": dd.mean(0).round(4).tolist(),
                                                           "lo": np.percentile(boot, 2.5, 0).round(4).tolist(),
                                                           "hi": np.percentile(boot, 97.5, 0).round(4).tolist()}
    res["meta"] = {"year": a.year, "dates": dates, "runs": dict(s.split("=", 1) for s in a.runs)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    pick = [i for i in (0, 2, 4, 6, 9) if i < D]
    for v in ch:
        for b in BANDS:
            print(f"{v} {b}")
            for k in names + ["persistence"]:
                r = res[v][k][b]
                print(f"  {k:12s} ACC {' '.join(f'{r['acc'][i]:.3f}' for i in pick)} | amplitude {' '.join(f'{r['amplitude'][i]:.2f}' for i in pick)}"
                      f" | RMSE/clim {' '.join(f'{r['rmse_over_clim'][i]:.2f}' for i in pick)}")
            if "acc_paired" in res[v]:
                p = res[v]["acc_paired"][b]
                print(f"  ACC {p['a']} − {p['b']}: " + " ".join(
                    f"{p['diff'][i]:+.3f}{'*' if p['lo'][i] > 0 or p['hi'][i] < 0 else ''}" for i in pick))
    print("→", a.out)


if __name__ == "__main__":
    main()
