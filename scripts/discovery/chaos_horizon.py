"""How chaotic the core is: its largest Lyapunov exponent and time horizon (design.md §62.17).

Strogatz (Nonlinear Dynamics and Chaos, §9.3): two states that start a tiny δ₀ apart separate as ‖δ(t)‖ ~ ‖δ₀‖ e^{λt}
until the separation reaches the size of the attractor, and a forecast within a tolerance a is lost after

    t_horizon ~ (1/λ) ln(a / ‖δ₀‖).

Twin forecasts of the deterministic world (the same start, one with a small smooth temperature perturbation) give
ln‖δ(t)‖ per day; its slope is λ. The world with the LLM equation is measured next to R0: an equation that changes the
static stability of moist rising air changes how fast errors grow, and a training loss through the core is only a
loss on the equation while its lead stays well inside the horizon (beyond it the loss measures the chaos, and a
deterministic loss there rewards damping: §61.8's double penalty). The horizon printed here uses the world's own
one-day forecast error as δ₀ and half the saturation level (√2 × the climatological standard deviation) as a.

    python -I scripts/discovery/chaos_horizon.py --world EQ=runs/eqipinn/kcomp2/best@qcap --out runs/eqipinn/chaos.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.discovery.eq_integral import Attached, EquationIntegral  # noqa: E402
from ncore.discovery.pi_target import PiTarget, r0_world  # noqa: E402
from ncore.model.riemann_gcm import day_of_year  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--world", nargs="*", default=[], help="NAME=DIR[@qcap][@nopi][@neutral] of eq_ipinn.py runs (R0 always runs)")
ap.add_argument("--year", type=int, default=2017)
ap.add_argument("--n-ics", type=int, default=6)
ap.add_argument("--days", type=int, default=10)
ap.add_argument("--amp", type=float, default=0.1, help="rms of the temperature perturbation, K")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fit-days", type=int, nargs=2, default=[2, 8], help="lead days of the slope (after the adjustment)")
ap.add_argument("--no-r0", action="store_true", help="only the worlds of --world")
ap.add_argument("--out", default="runs/eqipinn/chaos.json")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
ics = np.linspace(10, 354 - a.days, a.n_ics).astype(int)
dates = [str(np.datetime64(f"{a.year}-01-01") + np.timedelta64(int(i), "D")) for i in ics]
res = {"dates": dates, "days": a.days, "amp": a.amp}


def smooth_noise(shape, g):
    """A smooth random field on the latitude–longitude grid (a few grid lengths wide), unit rms."""
    z = torch.randn(shape, generator=g)
    for _ in range(4):
        z = (z + torch.roll(z, 1, -1) + torch.roll(z, -1, -1)) / 3
        z = torch.cat([z[..., :1, :], (z[..., :-2, :] + z[..., 1:-1, :] + z[..., 2:, :]) / 3, z[..., -1:, :]], -2)
    return z / z.square().mean((-2, -1), keepdim=True).sqrt()


@torch.no_grad()
def twin(P, att):
    fc = P.fc
    L, lev = fc.L, list(fc.levels)
    ch = {"z500": 3 * L + lev.index(500), "t850": 2 * L + lev.index(850)}
    w = np.cos(np.deg2rad(fc.lat))[:, None]
    w = w / w.mean()
    x0, t0 = fc.initial_state(dates)
    g = torch.Generator().manual_seed(a.seed)
    xp = {k: v.clone() for k, v in x0.items()}
    xp["t"] = xp["t"] + a.amp * smooth_noise(xp["t"].shape, g).to(xp["t"].dtype)
    xx = {k: torch.cat([x0[k], xp[k]]) for k in x0}
    tt = torch.cat([t0, t0])
    if att is None:
        out = fc.run(xx, tt, a.days)["r0"]
    else:
        def step_log(msg):
            att.doy = day_of_year(tt + 86400.0 * int(msg.split()[1].split("/")[0]))
        att.doy = day_of_year(tt)
        out = fc.run(xx, tt, a.days, log=step_log)["r0"]
    N = len(dates)
    tr = fc.truth(t0, a.days)
    cl = np.stack([fc.climatology((t0 + 86400.0 * k).tolist()).numpy() for k in range(1, a.days + 1)], 1)
    r = {"failed": int(fc.failed["r0"])}
    for k, c in ch.items():
        d = out[N:, :, c] - out[:N, :, c]
        r[k] = {"delta": np.sqrt((d ** 2 * w).mean((-2, -1))).tolist(),  # [N, days] the twins' separation
                "error": np.sqrt(((out[:N, :, c] - tr[:, :, c]) ** 2 * w).mean((-2, -1))).tolist(),
                "sat": float(np.sqrt(2 * ((tr[:, :, c] - cl[:, :, c]) ** 2 * w).mean())),
                # the forecast's own anomaly size over the analysis's, per lead day (1 = as active as the atmosphere)
                "activity": (np.sqrt(((out[:N, :, c] - cl[:, :, c]) ** 2 * w).mean((0, -2, -1)))
                             / np.sqrt(((tr[:, :, c] - cl[:, :, c]) ** 2 * w).mean((0, -2, -1)))).tolist()}
    return r


def summary(name):
    r = res[name]
    lo, hi = a.fit_days
    line, sel = [], sorted({i for i in (0, 2, 4, a.days - 1) if i < a.days})
    for k in ("z500", "t850"):
        d = np.log(np.array(r[k]["delta"]))  # [N, days]
        t = np.arange(lo, hi + 1)
        lam = np.array([np.polyfit(t, d[i, lo - 1:hi], 1)[0] for i in range(len(d))])  # per start day, 1/day
        rng = np.random.default_rng(0)
        bs = lam[rng.integers(0, len(lam), (2000, len(lam)))].mean(1)
        d0 = float(np.sqrt((np.array(r[k]["error"])[:, 0] ** 2).mean()))  # the world's own one-day error as δ₀
        tol = 0.5 * r[k]["sat"]
        r[k].update(lam=float(lam.mean()), lam_ic=lam.tolist(),
                    lam_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    doubling_days=float(np.log(2) / lam.mean()), delta0=d0, tolerance=tol,
                    horizon_days=float(1 + np.log(tol / d0) / lam.mean()))
        line.append(f"{k}: λ {lam.mean():.3f}/day [{r[k]['lam_ci'][0]:.3f}, {r[k]['lam_ci'][1]:.3f}] doubling "
                    f"{r[k]['doubling_days']:.2f} d, δ day 1…{a.days} "
                    f"{np.exp(d.mean(0))[sel].round(3).tolist()}, one-day error {d0:.1f}, "
                    f"saturation {r[k]['sat']:.0f} → horizon {r[k]['horizon_days']:.1f} d, activity day "
                    f"{[i + 1 for i in sel]} {np.round(np.array(r[k]['activity'])[sel], 3).tolist()}")
    print(f"{name}: " + "\n      ".join(line) + (f"  FAILED {r['failed']}" if r["failed"] else ""), flush=True)


t_start = time.time()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
if os.path.exists(a.out):  # worlds already measured on the same days are kept
    old = json.load(open(a.out))
    if (old.get("dates"), old.get("days"), old.get("amp")) == (dates, a.days, a.amp):
        res.update({k: v for k, v in old.items() if isinstance(v, dict)})


def save():
    json.dump(res, open(a.out, "w"), indent=1)


def paired(name, base="R0"):
    """λ of a world against R0's on the same days and the same perturbations."""
    if base not in res or name == base:
        return
    for k in ("z500", "t850"):
        d = np.array(res[name][k]["lam_ic"]) - np.array(res[base][k]["lam_ic"])
        bs = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
        res[name][k]["dlam_vs_" + base] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        print(f"      {k}: λ − {base} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] "
              f"({int((d < 0).sum())}/{len(d)} days slower)", flush=True)


if not a.no_r0 and "R0" not in res:
    P = PiTarget(a.data)
    res["R0"] = twin(P, None)
    summary("R0")
    save()
    del P
for spec in a.world:
    name, _, d = spec.partition("=")
    d, *flags = d.split("@")
    if name in res:
        summary(name)
        paired(name)
        continue
    P = PiTarget(a.data, r0_world(os.path.join(d, "pi_field.pt"), os.path.join(d, "h.pt")))
    if "nopi" in flags:
        P.core.pi = None
    att = None
    if os.path.exists(os.path.join(d, "eq.pt")):  # a control run (Π only) has no equation
        eq = EquationIntegral.load(P, torch.load(os.path.join(d, "eq.pt"), weights_only=False))
        if "qcap" in flags:
            eq.q_cap = True
        if "neutral" in flags:  # §62.18: without the part of the equation that only shrinks the anomalies
            eq.neutral = "damping"
        att = Attached(P, eq)
    res[name] = twin(P, att)
    summary(name)
    paired(name)
    save()
    del P, att
save()
print(f"done ({time.time() - t_start:.0f} s)")
