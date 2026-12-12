"""Seasonal mean of the state-dependent condensation heating (design.md §24.4).

The Newtonian relaxation of the column physics pulls T towards the ERA5 climatology. That climatology is the balance of
all mean heating, latent heating included, so adding the full condensation heating counts its mean twice (6-IC trial:
planetary low-level circulation doubled by day 10). This script runs the condensation scheme on ERA5 daily states (no
time integration: one sub-step from each analysed state), fits the heating rate per cell and level to an annual +
semi-annual harmonic series, and saves it for ``RiemannianGCM(condensation={..., "heat_clim": "era5"})``, which then
heats with the departure Q(x) − Q̄(season) only.

    python scripts/condensation_clim.py --data /home/user/data/era5_5p625_daily --years 2015 2016 2017 \
        --config '{"scheme": "ascent", "rh_crit": 0.3, "gain": 2.0}' --out docs/results/moist/heating_clim.npz

``--world SPEC`` (design.md §25, residual closure): the conditional mean is the model's own. The world runs free
forecasts of ``--days`` days from ``--n-ics`` initial states spread over the training years, and the heating rate of
its condensation scheme (before any cut or closure) is averaged over every day of every forecast and fitted to the
same harmonic series. ERA5 states give the scheme the analysed ω; the model's forecasts give it its own, weaker ω
and its own moisture, which is the heating the relaxation has to give back in the model.

    python scripts/condensation_clim.py --world core6m --n-ics 36 --days 10 \
        --out docs/results/moist/heating_clim_model.npz
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.forecast import CORE_E2, Forecaster  # noqa: E402
from ncore.physics.moist import CondensationField  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--years", type=int, nargs="+", default=[2015, 2016, 2017])
    ap.add_argument("--stride", type=int, default=1, help="every k-th day")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--config", default='{"scheme": "ascent", "rh_crit": 0.3, "gain": 2.0}')
    ap.add_argument("--out", default="docs/results/moist/heating_clim.npz")
    ap.add_argument("--world", default=None, help="collect from free forecasts of this world spec (core6m, core:{...})")
    ap.add_argument("--n-ics", type=int, default=36)
    ap.add_argument("--days", type=int, default=10)
    a = ap.parse_args()
    if a.world is not None:
        return collect_world(a)
    cfg = json.loads(a.config)
    for k in ("heat_clim", "heat_min_degree"):
        cfg.pop(k, None)
    fc = Forecaster(a.data, {"w": "core:" + json.dumps({**CORE_E2, "structure_preserving": True, "conservation": []})})
    model = fc.models["w"]
    core = model.core
    if cfg.get("omega_sd") == "era5":
        cfg["omega_sd"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "results", "moist",
                                       "sigma_omega_2017.npz")
    cf = CondensationField(core, mesh_lat=model.mesh.lat, **cfg)
    dts = model.step_seconds / model.n_substeps
    dates = []
    for y in a.years:
        n = (dt.date(y, 12, 31) - dt.date(y, 1, 1)).days + 1
        dates += [dt.date(y, 1, 1) + dt.timedelta(days=d) for d in range(0, n, a.stride)]
    rates, doys = [], []
    t0 = time.time()
    for i in range(0, len(dates), a.batch):
        chunk = dates[i:i + a.batch]
        x0, _ = fc.initial_state([d.isoformat() for d in chunk])
        with torch.no_grad():
            s = model.encode(x0)
            dT, dq = cf.increments(core, s, dts)
        rates.append((dT / dts).float())
        doys += [(d - dt.date(d.year, 1, 1)).days for d in chunk]
        if (i // a.batch) % 10 == 0:
            pr = float(-(dq * core.dsigma[:, None]).sum(-2).mul(torch.exp(s.lnps)).mean() / 9.80665 / dts * 86400)
            print(f"{i + len(chunk)}/{len(dates)} days, {time.time() - t0:.0f} s, precip {pr:.2f} mm/day", flush=True)
    Q = torch.cat(rates).double()  # [N, L, V] K/s
    w = 2 * math.pi * torch.as_tensor(doys, dtype=torch.float64) / 365.25
    G = torch.stack([torch.ones_like(w), torch.cos(w), torch.sin(w), torch.cos(2 * w), torch.sin(2 * w)], -1)  # [N, 5]
    coef = torch.linalg.lstsq(G, Q.reshape(len(doys), -1)).solution.reshape(5, *Q.shape[1:])
    fit = torch.einsum("nh,hlv->nlv", G, coef)
    area = core.ops.mass.diagonal() if core.ops.mass.dim() == 2 else core.ops.mass
    area = area.double() / area.double().sum()
    var = lambda x: float((x.square() * area).sum() / x.shape[0] / x.shape[1])  # noqa: E731
    ex = 1 - var(Q - fit) / var(Q - Q.mean(0)) if var(Q - Q.mean(0)) > 0 else 0.0
    mean_kday = float((coef[0] * area).sum(-1).mean()) * 86400
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, coef=coef.float().numpy(), sigma=core.sigma.double().numpy(), config=json.dumps(cfg),
             years=np.array(a.years), stride=a.stride)
    rep = {"days": len(doys), "heating_mean_K_day": mean_kday,
           "heating_rms_K_day": float(math.sqrt(var(Q))) * 86400,
           "seasonal_mean_rms_K_day": float(math.sqrt(var(fit))) * 86400,
           "variance_explained_by_seasonal_mean_about_time_mean": ex, "config": cfg, "seconds": time.time() - t0}
    json.dump(rep, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


def harmonic_fit(Q, doys):
    w = 2 * math.pi * torch.as_tensor(doys, dtype=torch.float64) / 365.25
    G = torch.stack([torch.ones_like(w), torch.cos(w), torch.sin(w), torch.cos(2 * w), torch.sin(2 * w)], -1)
    coef = torch.linalg.lstsq(G, Q.reshape(len(doys), -1)).solution.reshape(5, *Q.shape[1:])
    return coef, torch.einsum("nh,hlv->nlv", G, coef)


def collect_world(a):
    fc = Forecaster(a.data, {"w": a.world})
    model = fc.models["w"]
    core = model.core
    cond = model.condensation
    if cond is None:
        raise SystemExit("the world has no condensation")
    days0 = []
    for y in a.years:
        n = (dt.date(y, 12, 31) - dt.date(y, 1, 1)).days + 1
        days0 += [dt.date(y, 1, 1) + dt.timedelta(days=d) for d in range(n)]
    pick = np.linspace(0, len(days0) - 11, a.n_ics).astype(int)
    dates = [days0[i] for i in pick]
    area = core.ops.mass.double() / core.ops.mass.double().sum()
    wl = (core.dsigma.double() * 1.0e5 / 9.80665)[:, None]
    rates, doys, leads, failed = [], [], [], 0
    by_lead = {k: [] for k in range(1, a.days + 1)}
    t_start = time.time()
    for i in range(0, len(dates), a.batch):
        chunk = dates[i:i + a.batch]
        x, t0 = fc.initial_state([d.isoformat() for d in chunk])
        if getattr(model, "condensation", None) is not None:
            model.condensation.lead = 0
        if getattr(model, "exchange", None) is not None:
            model.exchange.reset()
        if getattr(model, "pi", None) is not None:
            model.pi.reset()
        cond.collect = True
        ok = torch.ones(len(chunk), dtype=torch.bool)
        for k in range(1, a.days + 1):
            cond.full_sum, cond.full_n = None, 0
            with torch.no_grad():
                y = model(x, {"time": t0 + 86400.0 * (k - 1), "cosz_offsets_h": fc.cosz})
            r = cond.full_sum / max(cond.full_n, 1)  # K/s [B, L, V], mean over the day's sub-steps
            ok &= torch.isfinite(r).flatten(1).all(1) & torch.isfinite(y["t"]).flatten(1).all(1)
            for j, d in enumerate(chunk):
                if ok[j]:
                    rates.append(r[j].float())
                    doys.append((d - dt.date(d.year, 1, 1)).days + k - 0.5)
                    leads.append(k)
                    by_lead[k].append(float(((r[j] * 1004.0 * wl).sum(0) * area).sum()))
            y.setdefault("sp", x["sp"])
            y["t2m"] = x["t2m"]
            x = {kk: torch.nan_to_num(v) for kk, v in y.items()}
        failed += int((~ok).sum())
        cond.collect = False
        print(f"{i + len(chunk)}/{len(dates)} forecasts, {time.time() - t_start:.0f} s, failed {failed}, heating "
              f"d1 {np.mean(by_lead[1]):.1f} d{a.days} {np.mean(by_lead[a.days]):.1f} W/m2", flush=True)
    Q = torch.stack(rates).double()
    coef, fit = harmonic_fit(Q, doys)
    var = lambda x: float((x.square() * area).sum() / x.shape[0] / x.shape[1])  # noqa: E731
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, coef=coef.float().numpy(), sigma=core.sigma.double().numpy(), world=a.world[:2000],
             years=np.array(a.years), n_ics=a.n_ics, days=a.days)
    rep = {"forecasts": len(dates), "days": a.days, "samples": len(doys), "failed": failed,
           "dates": [d.isoformat() for d in dates],
           "column_heating_W_m2_by_lead": {k: float(np.mean(v)) for k, v in by_lead.items() if v},
           "heating_rms_K_day": float(math.sqrt(var(Q))) * 86400,
           "seasonal_mean_rms_K_day": float(math.sqrt(var(fit))) * 86400,
           "world": a.world[:2000], "seconds": time.time() - t_start}
    json.dump(rep, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("dates", "world")}), flush=True)


if __name__ == "__main__":
    main()
