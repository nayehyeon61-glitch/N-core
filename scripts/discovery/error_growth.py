"""Model error or chaos: the two parts of a world's forecast-error curve (design.md §62.17).

Leith (1978) and Dalcher & Kalnay (1987, Tellus 39A) write the growth of the forecast-error variance v (as a fraction
of its saturation value) as

    dv/dt = (α v + s)(1 − v)

α: the rate at which an existing error grows by the flow's own instability (the butterfly effect: Strogatz §9.3, the
variance grows as e^{2λt}, so α = 2λ); s: the error the model itself creates per day (its missing or wrong physics).
A forecast that starts from the verifying analysis has v(0) = 0, and

    v(t) = s (e^{(α+s)t} − 1) / (α + s e^{(α+s)t}).

Fitting (α, s) to a world's error curve says where its next gain is: s is what an equation and the integral structure
can still remove; α is the atmosphere's and can only be met by an ensemble. An equation that lowers the day-10 error by
lowering α (a smoother, less active core) has not understood the chaos; one that lowers s has.

    python -I scripts/discovery/error_growth.py --core /mnt/project-files/ncore-eqipinn/core_10d_2018.json \
        --worlds R0 CTRL COMPQ BQ --base R0 [--chaos runs/eqipinn/chaos.json]
    python -I scripts/discovery/error_growth.py --ens runs/ens/e12/result.json --worlds ip8 eq --base ip8
"""
import argparse
import json

import numpy as np
from scipy.optimize import least_squares

ap = argparse.ArgumentParser()
ap.add_argument("--core", help="eq_core.py result (deterministic worlds; per-date squared errors)")
ap.add_argument("--ens", help="ito_exchange.py result (the ensemble's members)")
ap.add_argument("--worlds", nargs="+", required=True)
ap.add_argument("--base", default=None, help="paired differences against this world")
ap.add_argument("--var", default="z500")
ap.add_argument("--pattern", action="store_true", help="--core: the error without the map's area-mean part (the drift)")
ap.add_argument("--clim", type=float, default=790.7, help="RMSE of the climatology forecast (z500, 2018: §49)")
ap.add_argument("--chaos", default=None, help="chaos_horizon.py result: the twins' own growth rate next to α/2")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--out", default=None)
a = ap.parse_args()


def curve(t, alpha, s):
    """v(t) of dv/dt = (αv + s)(1 − v), v(0) = 0."""
    e = np.exp((alpha + s) * t)
    return s * (e - 1) / (alpha + s * e)


def fit(mse, sat2):
    """(α, s) of one mean-squared-error curve [days] (least squares on the rms error, days 1…D)."""
    t = np.arange(1, len(mse) + 1.0)
    y = np.sqrt(mse / sat2)
    r = least_squares(lambda p: np.sqrt(curve(t, np.exp(p[0]), np.exp(p[1]))) - y, [np.log(0.5), np.log(0.02)])
    return np.exp(r.x[0]), np.exp(r.x[1]), float(np.sqrt((r.fun ** 2).mean()) * np.sqrt(sat2))


if a.core:
    src = json.load(open(a.core))
    se = {w: np.array(src[w][a.var]["se_pattern" if a.pattern else "se"]) for w in a.worlds}  # [dates, days]
else:
    src = json.load(open(a.ens))
    assert a.var == "z500", "the ensemble result keeps per-date curves of z500 only"
    se = {w: np.array(src[w]["z500_mse_member_ic"]) for w in a.worlds}
sat2 = 2 * a.clim ** 2  # two independent states of the climate: the error variance of a forecast that kept its activity
rng = np.random.default_rng(0)
idx = rng.integers(0, len(next(iter(se.values()))), (a.boot, len(next(iter(se.values())))))
out, bs = {}, {}
for w in a.worlds:
    al, s, rms = fit(se[w].mean(0), sat2)
    bs[w] = np.array([fit(se[w][i].mean(0), sat2)[:2] for i in idx])
    ci = np.percentile(bs[w], [2.5, 97.5], 0)
    day1 = float(np.sqrt(se[w].mean(0)[0]))
    out[w] = {"alpha": al, "alpha_ci": ci[:, 0].tolist(), "s": s, "s_ci": ci[:, 1].tolist(), "fit_rms": rms,
              "doubling_days": float(2 * np.log(2) / al), "source_rms_per_day": float(np.sqrt(s * sat2))}
    print(f"{w:>8s}: α {al:.3f}/day [{ci[0, 0]:.3f}, {ci[1, 0]:.3f}] (error doubles in {2 * np.log(2) / al:.2f} d), "
          f"s {s:.4f}/day [{ci[0, 1]:.4f}, {ci[1, 1]:.4f}] (= {np.sqrt(s * sat2):.0f} in one day; measured day 1 "
          f"{day1:.0f}), fit rms {rms:.1f}")
if a.base:
    b = out[a.base]
    for w in a.worlds:
        if w == a.base:
            continue
        d = bs[w] - bs[a.base]
        ci = np.percentile(d, [2.5, 97.5], 0)
        # what each change alone does to day 10
        t10 = 10.0
        e_b = np.sqrt(curve(t10, b["alpha"], b["s"]) * sat2)
        e_s = np.sqrt(curve(t10, b["alpha"], out[w]["s"]) * sat2)
        e_a = np.sqrt(curve(t10, out[w]["alpha"], b["s"]) * sat2)
        out[w]["vs_" + a.base] = {"d_alpha": out[w]["alpha"] - b["alpha"], "d_alpha_ci": ci[:, 0].tolist(),
                                  "d_s": out[w]["s"] - b["s"], "d_s_ci": ci[:, 1].tolist(),
                                  "day10_from_s": float(e_s - e_b), "day10_from_alpha": float(e_a - e_b)}
        print(f"{w:>8s} − {a.base}: Δα {out[w]['alpha'] - b['alpha']:+.3f} [{ci[0, 0]:+.3f}, {ci[1, 0]:+.3f}], "
              f"Δs {out[w]['s'] - b['s']:+.4f} [{ci[0, 1]:+.4f}, {ci[1, 1]:+.4f}] "
              f"({100 * (out[w]['s'] / b['s'] - 1):+.1f} %); day 10 by the source alone {e_s - e_b:+.1f}, "
              f"by the growth rate alone {e_a - e_b:+.1f}")
if a.chaos:
    c = json.load(open(a.chaos))
    for w, r in c.items():
        if isinstance(r, dict) and a.var in r and "lam" in r[a.var]:
            print(f"twins {w}: λ {r[a.var]['lam']:.3f}/day (2λ = {2 * r[a.var]['lam']:.3f}: the α of the world's own "
                  f"chaos)")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
