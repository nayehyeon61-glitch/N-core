"""Where the error of saved forecast means lives at days 1–10 (design.md §34): RMSE, anomaly correlation, share of
the systematic error, zonal-mean error, by band of total wavenumber (error, amplitude ratio, correlation) and by
latitude band, for z, T, u at several levels, with paired differences against the first run.

    python scripts/longrange_diag.py RESULT.json name=MEAN.npy [name=MEAN.npy ...] [OUT.json] [--drop=DATE,DATE]

RESULT.json: a result of scripts/ito_exchange.py (its meta.dates are the initial dates, year 2018); MEAN.npy: the
``<variant>.mean.npy`` it saved [dates, days, channels, lat, lon]. The climatology is the day-of-year mean of 2014–2017
(31-day running mean; other years with $NCORE_CLIM_YEARS=2015,2016,2017). ``--drop``: initial dates left out of every run (a date on which one run blew up: its saved
forecast is the climatology from that day on). Data directory: $NCORE_DATA or /home/user/data/era5_5p625_daily."""
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy.special import lpmv, factorial
D = os.environ.get("NCORE_DATA", "/home/user/data/era5_5p625_daily")
CLIM_YEARS = tuple(int(y) for y in os.environ.get("NCORE_CLIM_YEARS", "2014,2015,2016,2017").split(","))
st = np.load(f"{D}/static.npz"); lat, lon, lev = st["lat"], st["lon"], list(st["levels"])
VARS = ("u", "v", "t", "z", "q"); L = 13
ch = lambda v, p: VARS.index(v) * L + lev.index(p)
dates = json.load(open(sys.argv[1]))["meta"]["dates"]
args = [a for a in sys.argv[2:] if not a.startswith("--drop=")]
drop = [d for a in sys.argv[2:] if a.startswith("--drop=") for d in a[7:].split(",") if d]
keep = [i for i, d in enumerate(dates) if d not in drop]
assert len(keep) == len(dates) - len(drop), f"--drop dates not among the initial dates: {drop}"
dates = [dates[i] for i in keep]
F = {a.split("=")[0]: np.load(a.split("=")[1], mmap_mode="r") for a in args if "=" in a}
outp = [a for a in args if "=" not in a]
doy = [(dt.date.fromisoformat(d) - dt.date(2018, 1, 1)).days for d in dates]
def clim(v, p):
    j = lev.index(p); m = np.mean([np.asarray(np.load(f"{D}/{y}/{v}.npy", mmap_mode="r")[:365, j], dtype=np.float64) for y in CLIM_YEARS], 0)
    pad = np.concatenate([m[-15:], m, m[:15]]); cs = np.cumsum(pad, 0)
    return ((cs[30:] - np.concatenate([np.zeros_like(cs[:1]), cs[:-31]])) / 31)[:365]
w = np.cos(np.deg2rad(lat)); w2 = (w / w.mean())[:, None]
N = 20; la, lo = np.deg2rad(lat)[:, None] * np.ones((1, 64)), np.deg2rad(lon)[None] * np.ones((32, 1))
cols, deg = [], []
for n in range(N + 1):
    for m in range(0, n + 1):
        P = lpmv(m, n, np.sin(la)) * np.sqrt((2 * n + 1) * factorial(n - m) / factorial(n + m))
        if m == 0: cols.append(P); deg.append(n)
        else: cols += [np.sqrt(2) * P * np.cos(m * lo), np.sqrt(2) * P * np.sin(m * lo)]; deg += [n, n]
Y = np.stack([c.ravel() for c in cols], 1); deg = np.array(deg); W = (w2 * np.ones((1, 64))).ravel()
G = np.linalg.solve(Y.T @ (W[:, None] * Y), Y.T * W[None])
co = lambda x: x.reshape(*x.shape[:-2], -1) @ G.T
out = {"meta": {"dates": dates, "dropped": drop}}
def truth(v, j, d):  # day index d of 2018, running into 2019
    a = np.load(f"{D}/2018/{v}.npy", mmap_mode="r")
    if d < a.shape[0]: return np.asarray(a[d, j], dtype=np.float64)
    return np.asarray(np.load(f"{D}/2019/{v}.npy", mmap_mode="r")[d - a.shape[0], j], dtype=np.float64)
for v, p in (("z", 500), ("z", 250), ("z", 850), ("z", 100), ("z", 50), ("t", 850), ("t", 500), ("t", 50), ("u", 250), ("u", 50)):  # noqa: E501
    c = ch(v, p); cl = clim(v, p); j = lev.index(p)
    for ld in (1, 3, 5, 7, 10):
        T = np.stack([truth(v, j, d + ld) for d in doy]); C = np.stack([cl[(d + ld) % 365] for d in doy]); ta = T - C; ct = co(ta)
        r = {"clim": float(np.sqrt(((ta ** 2) * w2).mean()))}
        for k, f in F.items():
            X = np.asarray(f[:, ld - 1, c], dtype=np.float64)[keep]; e = X - T; fa = X - C; cf, ce = co(fa), co(e)
            q = {"rmse": float(np.sqrt(((e ** 2) * w2).mean())), "rmse_ic": np.sqrt(((e ** 2) * w2).mean((1, 2))).tolist(),
                 "acc": float((fa * ta * w2).sum() / np.sqrt((fa ** 2 * w2).sum() * (ta ** 2 * w2).sum())),
                 "bias_share": float(((e.mean(0) ** 2) * w2).mean() / ((e ** 2) * w2).mean()),
                 "zm_err": float(np.sqrt((e.mean(-1) ** 2 * w[None]).sum() / (w.sum() * len(e))))}
            for nm, sl in (("SH", lat < -20), ("TR", np.abs(lat) <= 20), ("NH", lat > 20)):
                ww = w[sl][:, None]
                q[nm] = float(np.sqrt((e[:, sl] ** 2 * ww).sum() / (ww.sum() * 64 * len(e))))
                r["clim_" + nm] = float(np.sqrt((ta[:, sl] ** 2 * ww).sum() / (ww.sum() * 64 * len(e))))
            # zonal-wavenumber share of the error and of the mean error at 30–60° of both hemispheres (grid imprint of
            # the icosahedron: m = 5, 10)
            ml = (np.abs(lat) > 30) & (np.abs(lat) < 60)
            fe = (np.abs(np.fft.rfft(e[:, ml], axis=-1)) ** 2).mean((0, 1))[:13]
            fb = (np.abs(np.fft.rfft(e.mean(0)[ml], axis=-1)) ** 2).mean(0)[:13]
            q["zonal_m_error_share"] = (fe / fe.sum()).tolist()
            q["zonal_m_bias_share"] = (fb / fb.sum()).tolist()
            for b, (a0, a1) in {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20)}.items():
                s = (deg >= a0) & (deg <= a1)
                q[b] = {"rmse": float(np.sqrt((ce[:, s] ** 2).sum(-1).mean())), "amp": float(np.sqrt((cf[:, s] ** 2).sum() / (ct[:, s] ** 2).sum())),
                        "acc": float((cf[:, s] * ct[:, s]).sum() / np.sqrt((cf[:, s] ** 2).sum() * (ct[:, s] ** 2).sum()))}
            r[k] = q
        out[f"{v}{p}_d{ld}"] = r
names = list(F)
for key in ("z500_d1", "z500_d3", "z500_d5", "z500_d7", "z500_d10", "z250_d10", "z850_d10", "z100_d10", "z50_d5", "z50_d10", "t850_d5", "t850_d10", "t500_d10", "t50_d10", "u250_d10", "u50_d10"):
    r = out[key]; print(f"== {key} clim {r['clim']:.4g}  (SH {r['clim_SH']:.4g} TR {r['clim_TR']:.4g} NH {r['clim_NH']:.4g})")
    for k in names:
        q = r[k]
        print(f"  {k:9s} rmse {q['rmse']:8.4g} acc {q['acc']:5.2f} bias² {q['bias_share']:.2f} zm {q['zm_err']:7.4g} | " +
              " | ".join(f"{b} rmse {q[b]['rmse']:7.4g} amp {q[b]['amp']:.2f} acc {q[b]['acc']:5.2f}" for b in ("n1-5", "n6-12", "n13-20")) +
              f" | SH {q['SH']:.4g} TR {q['TR']:.4g} NH {q['NH']:.4g}")
if len(names) > 1:  # paired differences against the first run, with a bootstrap interval over the dates
    rng = np.random.default_rng(0)
    print("paired RMSE difference vs", names[0], "(mean over dates [95 % bootstrap interval], dates better)")
    out["paired_vs_" + names[0]] = {}
    for key in ("z500_d1", "z500_d3", "z500_d5", "z500_d7", "z500_d10", "z250_d10", "t850_d5", "t850_d10", "u250_d5", "u250_d10",
                "z100_d10", "z50_d5", "z50_d10", "u50_d10"):
        if key not in out:
            continue
        a = np.array(out[key][names[0]]["rmse_ic"]); row = []
        for k in names[1:]:
            d = np.array(out[key][k]["rmse_ic"]) - a
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5])
            out["paired_vs_" + names[0]].setdefault(key, {})[k] = {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
                                                                    "better": int((d < 0).sum()), "n": int(len(d))}
            row.append(f"{k}: {d.mean():+8.3g} [{lo:+.3g}, {hi:+.3g}] ({int((d < 0).sum())}/{len(d)})")
        print(f"  {key:9s} " + "  ".join(row))
if "z500_d10" in out:
    print("z500 day 10, 30–60°: share of the mean error by zonal wavenumber m = 0…12")
    for k in names:
        print(f"  {k:9s} " + " ".join(f"{x:.3f}" for x in out["z500_d10"][k]["zonal_m_bias_share"]))
if len(names) > 1:
    print("anomaly correlation by lead (z500 | z50 | t850 | u250)")
    for k in names:
        print(f"  {k:9s} " + " | ".join(" ".join(f"{out[f'{f}_d{ld}'][k]['acc']:.2f}" for ld in (1, 3, 5, 7, 10)) for f in ("z500", "z50", "t850", "u250")))
if outp:
    rnd = lambda o: ({k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else [rnd(v) for v in o] if isinstance(o, list)  # noqa: E731
                     else float(f"{o:.5g}") if isinstance(o, float) else o)
    json.dump(rnd(out), open(outp[0], "w"), indent=1)
