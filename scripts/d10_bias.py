"""Where the mean (systematic) error of saved forecast means lives (design.md §49): the date-mean error map of z500,
t850, u250 at a lead, its zonal mean by latitude, the largest local mean errors, the share of the MSE from the polar
cap (≤ 60°S) and from below-ground points (pressure level below the surface pressure), and the mean error at one
point by lead and season.

    python scripts/d10_bias.py RESULT.json MEAN.npy [--lead 10] [--point LAT,LON]

RESULT.json: a result of scripts/ito_exchange.py (meta.dates = the initial dates of 2018); MEAN.npy: its saved
``<variant>.mean.npy`` [dates, days, channels, lat, lon]. Data directory: $NCORE_DATA or data/era5_5p625_daily."""
import datetime as dt
import json
import os
import sys

import numpy as np

D = os.environ.get("NCORE_DATA", "data/era5_5p625_daily")
VARS, L = ("u", "v", "t", "z", "q"), 13


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    lead = int(opt.get("lead", 10))
    st = np.load(f"{D}/static.npz")
    lat, lon, lev = st["lat"], st["lon"], list(st["levels"])
    dates = json.load(open(args[0]))["meta"]["dates"]
    doy = [(dt.date.fromisoformat(d) - dt.date(2018, 1, 1)).days for d in dates]
    F = np.load(args[1], mmap_mode="r")
    sp = np.load(f"{D}/2018/sp.npy", mmap_mode="r")
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    w = w / w.mean()

    def fields(v, p, ld):
        c = VARS.index(v) * L + lev.index(p)
        a = np.load(f"{D}/2018/{v}.npy", mmap_mode="r")
        T = np.stack([np.asarray(a[d + ld, lev.index(p)], np.float64) for d in doy])
        return np.asarray(F[:, ld - 1, c], np.float64), T

    out = {}
    for v, p in (("z", 500), ("t", 850), ("z", 850), ("u", 250)):
        X, T = fields(v, p, lead)
        e = X - T
        m = e.mean(0)
        S = np.stack([np.asarray(sp[d + lead], np.float64) for d in doy])
        below = (S < p * 100).astype(float)
        e2 = e**2 * w
        tot = e2.mean()
        r = {"rmse": float(np.sqrt(tot)), "mean_error_rms": float(np.sqrt((m**2 * w).mean())),
             "zonal_mean_error": {f"{la:.1f}": float(z) for la, z in zip(lat, m.mean(1))},
             "share_south_of_60S": float((e2 * (lat <= -60)[None, :, None]).mean() / tot),
             "share_below_ground": float((e2 * below).mean() / tot), "below_ground_area": float((below * w).mean())}
        idx = np.argsort(-np.abs(m).ravel())[:8]
        r["largest_mean_errors"] = [[float(lat[i // len(lon)]), float(lon[i % len(lon)]), float(m.ravel()[i])] for i in idx]
        out[f"{v}{p}_d{lead}"] = r
        fmt = (lambda z: f"{z:+.0f}") if v == "z" else (lambda z: f"{z:+.2f}")
        print(f"== {v}{p} d{lead}: rmse {r['rmse']:.4g}, mean-error rms {r['mean_error_rms']:.4g}, "
              f"share ≤60°S {r['share_south_of_60S']:.2f}, below ground {r['share_below_ground']:.2f} "
              f"(area {r['below_ground_area']:.3f})")
        print("  zonal mean:", " ".join(f"{la:+.0f}:{fmt(z)}" for la, z in zip(lat[::3], m.mean(1)[::3])))
        print("  largest:", " ".join(f"({a:+.0f},{b:.0f}):{c:+.3g}" for a, b, c in r["largest_mean_errors"]))
    if "point" in opt:
        la, lo = (float(x) for x in opt["point"].split(","))
        j, i = np.argmin(np.abs(lat - la)), np.argmin(np.abs(lon - lo))
        for v, p in (("z", 500), ("z", 1000), ("t", 850), ("u", 250)):
            row = []
            for ld in (1, 3, 5, 7, 10):
                X, T = fields(v, p, ld)
                e = X[:, j, i] - T[:, j, i]
                row.append(f"d{ld} {e.mean():+.3g}±{e.std() / np.sqrt(len(e)):.2g}")
            print(f"{v}{p} at ({lat[j]:.1f},{lon[i]:.1f}):", "  ".join(row))
        X, T = fields("z", 500, lead)
        e = X[:, j, i] - T[:, j, i]
        mon = np.array([int(d[5:7]) for d in dates])
        for nm, ms in (("DJF", (12, 1, 2)), ("MAM", (3, 4, 5)), ("JJA", (6, 7, 8)), ("SON", (9, 10, 11))):
            s = np.isin(mon, ms)
            print(f"  z500 d{lead} {nm}: {e[s].mean():+.0f} (n = {s.sum()})")
    if "out" in opt:
        json.dump(out, open(opt["out"], "w"), indent=1)


if __name__ == "__main__":
    main()
