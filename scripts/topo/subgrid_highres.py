"""What the finer grid holds that the core's grid cannot (design.md §65.29): ERA5 at 1.5° against its own box means
on the core's 5.625° grid.

The first layer of the dual structure is the inference of the finer scales from the state the core holds. Before a
network is asked to make that inference, this script measures what there is to infer, with the data alone:

    prep     a year of 6-hourly 1.5° fields → the conservative box mean P on the 5.625° grid of every field a and
             the sub-grid moments τ_ab = P(ab) − P(a) P(b) (Germano's generalised central moments): what the fine
             grid holds of the products that the coarse state cannot give. Kept per day: the mean of the day and the
             mean over the window of a one-day forecast of daily means (the triangle of the two days)
    hours    the same moments in TIME at the core's own grid: the covariance of the 6-hourly coarse fields inside the
             day's window, what the daily mean loses (read by ``explain --moments hours``)
    check    P of the 1.5° fields against the stored 5.625° data (the map that made them)
    infer    how much of a sub-grid moment the coarse state fixes: the gradient model τ_ab ≈ (δ_λa δ_λb + δ_φa δ_φb)/12
             (the first term of the box filter's expansion), the place and season alone, and both; for the variances
             τ_aa this is the precision of the fine field given the coarse one
    explain  the one-day tendency the sub-grid transport makes, in the core's own coordinates (through its encoder),
             against the one-day residual of the law (a collection of scripts/topo/residual_memory.py)
    heating  the column's latent and sensible heating of the data against the temperature residual of the law
    amplitude  whether the fine grid's precision (sub-grid variance) tells where the law's residual is LARGE
    inject   a heating put into the core: forecasts of the law with and without it, one day or several: the data's
             own (an upper bound), what a network infers from the data's state, and what the core's module infers
             from the forecast's own state every day
    inject-score  the errors of one or more pieces of ``inject`` read together, with a paired test over the dates

    python scripts/topo/subgrid_highres.py prep --year 2017
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
FIELDS = ("u", "v", "t", "q", "w", "z")
PAIRS = ("uu", "uv", "vv", "ut", "vt", "wt", "uq", "vq", "wq", "uw", "vw", "tt", "qq", "zz", "ww")
BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
RADIUS, KAPPA = 6.371e6, 0.2857
# the window of a one-day forecast of daily means: mean(day d) − mean(day d − 1) is the integral of the tendency
# with the weight 1/4 … 4/4 … 1/4 over the seven 6-hour intervals of the two days (trapezoid weights of the snapshots)
LV = 2.5e6  # J/kg: the latent heat that turns the precipitation into a heating
WINDOW = np.array([0.125, 0.375, 0.625, 0.875, 0.875, 0.625, 0.375, 0.125]) / 4.0


def box_weights(lat_f, lon_f, lat_c, lon_c):
    """The conservative box mean from a fine equiangular grid to a coarse one as two matrices [coarse, fine]:
    overlap of the cells in sin φ (the fine cells at the poles are half cells) and in longitude (periodic)."""
    df, dc = float(lat_f[1] - lat_f[0]), float(lat_c[1] - lat_c[0])
    s = lambda x: np.sin(np.deg2rad(x))  # noqa: E731
    f_lo, f_hi = np.clip(lat_f - df / 2, -90, 90), np.clip(lat_f + df / 2, -90, 90)
    lo = np.maximum(f_lo[None], (lat_c - dc / 2)[:, None])
    hi = np.minimum(f_hi[None], (lat_c + dc / 2)[:, None])
    w_lat = np.where(hi > lo, s(hi) - s(lo), 0.0)
    dlf, dlc = float(lon_f[1] - lon_f[0]), float(lon_c[1] - lon_c[0])
    w_lon = np.zeros((len(lon_c), len(lon_f)))
    for shift in (-360.0, 0.0, 360.0):
        lo = np.maximum((lon_f - dlf / 2 + shift)[None], (lon_c - dlc / 2)[:, None])
        hi = np.minimum((lon_f + dlf / 2 + shift)[None], (lon_c + dlc / 2)[:, None])
        w_lon += np.clip(hi - lo, 0.0, None)
    return w_lat / w_lat.sum(1, keepdims=True), w_lon / w_lon.sum(1, keepdims=True)


def grids(a):
    f = np.load(os.path.join(a.fine, "static.npz"))
    c = np.load(os.path.join(a.coarse, "static.npz"))
    assert np.array_equal(f["levels"], c["levels"]), "the two stores hold other levels"
    w_lat, w_lon = box_weights(f["lat"].astype(float), f["lon"].astype(float), c["lat"].astype(float),
                               c["lon"].astype(float))
    return f, c, w_lat, w_lon


def prep(a):
    f, c, w_lat, w_lon = grids(a)
    P = lambda x: np.einsum("jf,...fg,kg->...jk", w_lat, x, w_lon, optimize=True)  # noqa: E731
    src = {v: np.load(os.path.join(a.fine, str(a.year), f"{v}.npy"), mmap_mode="r") for v in (*FIELDS, "sp")}
    n = src["u"].shape[0]
    assert n % 4 == 0 and all(x.shape[0] == n for x in src.values())
    days, L = n // 4, src["u"].shape[1]
    shape = (days, L, len(c["lat"]), len(c["lon"]))
    out = {f"mean_{v}": np.zeros(shape, np.float32) for v in FIELDS}
    out["mean_sp"] = np.zeros((days, *shape[2:]), np.float32)
    for p in PAIRS:
        out[f"day_{p}"] = np.zeros(shape, np.float32)  # the day's mean of the instantaneous moment (space alone)
        out[f"win_{p}"] = np.zeros(shape, np.float32)  # its mean over the window that ends with this day
        out[f"tot_{p}"] = np.zeros(shape, np.float32)  # the moment of the day's means: space and the hours of the day
    last = None  # the four snapshots' moments of the day before
    t0 = time.time()
    for d in range(days):
        x = {v: np.asarray(src[v][4 * d:4 * d + 4], dtype=np.float64) for v in FIELDS}
        m = {v: P(x[v]) for v in FIELDS}  # [4, L, lat, lon]
        for v in FIELDS:
            out[f"mean_{v}"][d] = m[v].mean(0)
        out["mean_sp"][d] = P(np.asarray(src["sp"][4 * d:4 * d + 4], dtype=np.float64)).mean(0)
        now = {}
        for p in PAIRS:
            pa, pb = p[0], p[1]
            full = P(x[pa] * x[pb])
            now[p] = full - m[pa] * m[pb]
            out[f"day_{p}"][d] = now[p].mean(0)
            out[f"tot_{p}"][d] = full.mean(0) - m[pa].mean(0) * m[pb].mean(0)
            if last is not None:
                out[f"win_{p}"][d] = np.tensordot(WINDOW, np.concatenate([last[p], now[p]]), 1)
            else:
                out[f"win_{p}"][d] = np.nan
        last = now
        if (d + 1) % 30 == 0 or d + 1 == days:
            print(f"{d + 1}/{days} days ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    first = dt.date(a.year, 1, 1)
    np.savez(os.path.join(a.out, f"moments_{a.year}.npz"), **out, levels=c["levels"], lat=c["lat"], lon=c["lon"],
             dates=np.array([(first + dt.timedelta(days=i)).isoformat() for i in range(days)]))
    print("saved", os.path.join(a.out, f"moments_{a.year}.npz"))


def hours(a):
    """What the DAILY MEAN loses in time, at the core's own grid: the covariance of the 6-hourly coarse fields
    inside the day's window, C_ab(t) = ⟨P a · P b⟩ − ⟨P a⟩⟨P b⟩ over the four snapshots around t. The daily-mean
    state moves by the mean of the tendency, not by the tendency of the mean; for a quadratic term the difference is
    the transport by this covariance. Stored as ``win_<pair>``: its mean over the day a forecast of daily means
    runs (five windows, the first on the day before and the last on this day, trapezoid weights), so that
    ``explain --moments hours`` reads it as it reads the moments in space."""
    f, c, w_lat, w_lon = grids(a)
    P = lambda x: np.einsum("jf,...fg,kg->...jk", w_lat, x, w_lon, optimize=True)  # noqa: E731
    src = {v: np.load(os.path.join(a.fine, str(a.year), f"{v}.npy"), mmap_mode="r") for v in (*FIELDS, "sp")}
    days, L = src["u"].shape[0] // 4, src["u"].shape[1]
    shape = (days, L, len(c["lat"]), len(c["lon"]))
    out = {f"win_{p}": np.full(shape, np.nan, np.float32) for p in PAIRS}
    out["mean_sp"] = np.zeros((days, *shape[2:]), np.float32)
    trap = np.array([1.0, 2.0, 2.0, 2.0, 1.0]) / 8.0
    last, t0 = None, time.time()
    for d in range(days):
        now = {v: P(np.asarray(src[v][4 * d:4 * d + 4], dtype=np.float64)) for v in FIELDS}
        out["mean_sp"][d] = P(np.asarray(src["sp"][4 * d:4 * d + 4], dtype=np.float64)).mean(0)
        if last is not None:
            x = {v: np.concatenate([last[v], now[v]]) for v in FIELDS}  # the eight snapshots of the two days
            for p in PAIRS:
                xa, xb = x[p[0]], x[p[1]]
                out[f"win_{p}"][d] = sum(w * ((xa[k:k + 4] * xb[k:k + 4]).mean(0) - xa[k:k + 4].mean(0) * xb[k:k + 4].mean(0))
                                         for k, w in enumerate(trap))
        last = now
        if (d + 1) % 60 == 0 or d + 1 == days:
            print(f"{d + 1}/{days} days ({time.time() - t0:.0f} s)", flush=True)
    first = dt.date(a.year, 1, 1)
    np.savez(os.path.join(a.out, f"hours_{a.year}.npz"), **out, levels=c["levels"], lat=c["lat"], lon=c["lon"],
             dates=np.array([(first + dt.timedelta(days=i)).isoformat() for i in range(days)]))
    print("saved", os.path.join(a.out, f"hours_{a.year}.npz"))


def check(a):
    """P of the fine fields against the stored coarse data, 6-hourly: the relative rms difference and correlation
    of the anomaly from the zonal mean, per field at three levels."""
    f, c, w_lat, w_lon = grids(a)
    P = lambda x: np.einsum("jf,...fg,kg->...jk", w_lat, x, w_lon, optimize=True)  # noqa: E731
    lev = list(c["levels"])
    steps = np.arange(0, 1460, 73)
    rows = {}
    for v in ("t", "u", "z", "q", "sp"):
        fine = np.load(os.path.join(a.fine, str(a.year), f"{v}.npy"), mmap_mode="r")
        coarse = np.load(os.path.join(a.coarse6h, str(a.year), f"{v}.npy"), mmap_mode="r")
        for k in ([None] if v == "sp" else [lev.index(250), lev.index(500), lev.index(850)]):
            x = P(np.stack([np.asarray(fine[s] if k is None else fine[s, k], dtype=np.float64) for s in steps]))
            y = np.stack([np.asarray(coarse[s] if k is None else coarse[s, k], dtype=np.float64) for s in steps])
            xa, ya = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
            name = v if k is None else f"{v}{lev[k]}"
            rows[name] = {"rel_rms": float(np.sqrt(((x - y) ** 2).mean() / (ya ** 2).mean())),
                          "corr": float((xa * ya).sum() / np.sqrt((xa ** 2).sum() * (ya ** 2).sum()))}
            print(f"{name:6s} rms(P fine − coarse) / rms(coarse anomaly) = {rows[name]['rel_rms']:.4f}   "
                  f"corr = {rows[name]['corr']:.5f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, f"check_{a.year}.json"), "w"), indent=1)


def ddx(x):
    """Centred differences per cell of the coarse grid: along the longitude (periodic) and the latitude (one-sided
    in the two rows at the poles)."""
    dl = 0.5 * (np.roll(x, -1, -1) - np.roll(x, 1, -1))
    dp = np.empty_like(x)
    dp[..., 1:-1, :] = 0.5 * (x[..., 2:, :] - x[..., :-2, :])
    dp[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    dp[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return dl, dp


def gradient_model(x, y):
    """The sub-grid moment of two fields that their coarse values alone give: the first term of the box filter's
    expansion, (δ_λx δ_λy + δ_φx δ_φy)/12 with the differences per cell."""
    xl, xp = ddx(x)
    yl, yp = ddx(y)
    return (xl * yl + xp * yp) / 12.0


TARGETS = (("tt", 850), ("tt", 500), ("ke", 250), ("ke", 500), ("ke", 850), ("qq", 700), ("zz", 500), ("ww", 500),
           ("vt", 850), ("ut", 850), ("wt", 500), ("wt", 700), ("vq", 700), ("wq", 700), ("uv", 250), ("uw", 500))


def infer(a):
    """What the coarse state fixes of the sub-grid moments of the day (space alone). Three inferences, fitted on
    the odd months and scored on the even ones: the place alone (the mean of the training days per cell), the
    gradient model from the daily-mean state the core holds, the gradient model from the four coarse states of the
    day; for the variances in the logarithm (the precision of the fine field given the coarse one), with a linear
    fit of ln τ on ln(place) and ln(gradient model)."""
    z = np.load(os.path.join(a.out, f"moments_{a.year}.npz"))
    lev, lat = list(z["levels"]), np.deg2rad(z["lat"].astype(float))
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    train = np.array([d.month % 2 == 1 for d in dates])
    w = np.broadcast_to(np.cos(lat)[:, None], z["mean_sp"].shape[1:])
    six = {v: np.load(os.path.join(a.coarse6h, str(a.year), f"{v}.npy"), mmap_mode="r") for v in "uvtqz"}
    sp = z["mean_sp"].astype(float)
    rows = {}

    def r2(y, yhat, ww):
        ybar = (ww * y).sum() / ww.sum()
        return float(1 - (ww * (y - yhat) ** 2).sum() / (ww * (y - ybar) ** 2).sum())

    def corr(x, y, ww):
        xm, ym = (ww * x).sum() / ww.sum(), (ww * y).sum() / ww.sum()
        return float((ww * (x - xm) * (y - ym)).sum() / np.sqrt((ww * (x - xm) ** 2).sum() * (ww * (y - ym) ** 2).sum()))

    for name, p in TARGETS:
        k = lev.index(p)
        pairs = (("uu", 0.5), ("vv", 0.5)) if name == "ke" else ((name, 1.0),)
        tau = sum(c * z[f"day_{q}"][:, k].astype(float) for q, c in pairs)  # [days, lat, lon]
        g_day = sum(c * gradient_model(z[f"mean_{q[0]}"][:, k].astype(float), z[f"mean_{q[1]}"][:, k].astype(float))
                    for q, c in pairs)
        if all(q[0] in six and q[1] in six for q, _ in pairs):  # the four coarse states of the day
            g_six = sum(c * gradient_model(np.asarray(six[q[0]][:, k], float), np.asarray(six[q[1]][:, k], float))
                        for q, c in pairs).reshape(len(dates), 4, *tau.shape[1:]).mean(1)
        else:
            g_six = None
        ok = np.broadcast_to(sp.mean(0) > 100.0 * p + 2000.0, tau.shape)  # cells whose ground is below the level
        ww = np.where(ok, w[None], 0.0)
        tr, te = train[:, None, None] & ok, ~train[:, None, None] & ok
        row = {"mean": float((ww * tau).sum() / ww.sum()), "grad_day/true": float((ww * g_day).sum() / (ww * tau).sum()),
               "corr_day": corr(tau, g_day, ww)}
        anom = lambda x: x - (x * train[:, None, None]).sum(0) / train.sum()  # noqa: E731
        row["corr_day_anom"] = corr(anom(tau), anom(g_day), ww)
        if g_six is not None:
            row["grad_six/true"] = float((ww * g_six).sum() / (ww * tau).sum())
            row["corr_six"] = corr(tau, g_six, ww)
            row["corr_six_anom"] = corr(anom(tau), anom(g_six), ww)
        if name in ("tt", "ke", "qq", "zz", "ww"):  # a variance: its logarithm, out of sample
            y = np.log(np.maximum(tau, 1e-300))
            place = np.log(np.maximum((tau * train[:, None, None]).sum(0) / train.sum(), 1e-300))[None] + 0 * y
            feats = {"place": [place], "grad_day": [np.log(np.maximum(g_day, 1e-300))],
                     "place+grad_day": [place, np.log(np.maximum(g_day, 1e-300))]}
            if g_six is not None:
                feats["grad_six"] = [np.log(np.maximum(g_six, 1e-300))]
                feats["place+grad_six"] = [place, np.log(np.maximum(g_six, 1e-300))]
            for fn, fs in feats.items():
                X = np.stack([np.ones_like(y), *fs], -1)
                sw = np.sqrt(w[None] + 0 * y)[tr]
                coef = np.linalg.lstsq(X[tr] * sw[:, None], y[tr] * sw, rcond=None)[0]
                row[f"r2log_{fn}"] = r2(y[te], X[te] @ coef, (w[None] + 0 * y)[te])
            row["sd_log"] = float(np.sqrt((ww * (y - (ww * y).sum() / ww.sum()) ** 2).sum() / ww.sum()))
        rows[f"{name}{p}"] = row
        print(f"{name}{p}: " + "  ".join(f"{kk}={vv:.3g}" for kk, vv in row.items()), flush=True)
    json.dump(rows, open(os.path.join(a.out, f"infer_{a.year}.json"), "w"), indent=1)


def tendencies(z, key: str = "win", part: str = "all"):
    """The one-day change the sub-grid transport makes on the coarse grid and the 13 levels, from the moments
    ``key`` (win | day): temperature (K), the two wind components (m/s), moisture (kg/kg). In flux form, with
    ∇·u + ∂_p ω = 0 on the fine grid:  R_T = −∇·(τ_uT, τ_vT) − ∂_p τ_ωT + (κ/p) τ_ωT, R_q alike without the last
    term, R_u = −∇·(τ_uu, τ_uv) − ∂_p τ_uω + (tan φ/a) τ_uv, R_v = −∇·(τ_uv, τ_vv) − ∂_p τ_vω − (tan φ/a) τ_uu.
    ``part``: all | horizontal | vertical. Zero where the level or the one below it is under the ground."""
    lat, lon = np.deg2rad(z["lat"].astype(float)), np.deg2rad(z["lon"].astype(float))
    p = 100.0 * z["levels"].astype(float)
    cos, tan = np.cos(lat)[:, None], np.tan(lat)[:, None]
    dlam, dphi = float(lon[1] - lon[0]), float(lat[1] - lat[0])
    tau = lambda q: np.nan_to_num(z[f"{key}_{q}"].astype(float))  # noqa: E731
    hor, ver = part in ("all", "horizontal"), part in ("all", "vertical")

    def div(fl, fp):
        dl = (np.roll(fl, -1, -1) - np.roll(fl, 1, -1)) / (2 * dlam)
        fc = fp * cos
        dp = np.empty_like(fc)
        dp[..., 1:-1, :] = (fc[..., 2:, :] - fc[..., :-2, :]) / (2 * dphi)
        dp[..., 0, :] = (fc[..., 1, :] - fc[..., 0, :]) / dphi
        dp[..., -1, :] = (fc[..., -1, :] - fc[..., -2, :]) / dphi
        return (dl + dp) / (RADIUS * cos)

    ddp = lambda f: np.gradient(f, p, axis=1)  # noqa: E731
    pl = p[None, :, None, None]
    out = {}
    for name, (fl, fp, fw) in {"t": ("ut", "vt", "wt"), "q": ("uq", "vq", "wq"), "u": ("uu", "uv", "uw"),
                               "v": ("uv", "vv", "vw")}.items():
        r = 0.0
        if hor:
            r = r - div(tau(fl), tau(fp))
            if name == "u":
                r = r + tan / RADIUS * tau("uv")
            if name == "v":
                r = r - tan / RADIUS * tau("uu")
        if ver:
            r = r - ddp(tau(fw))
            if name == "t":
                r = r + KAPPA * tau("wt") / pl
        out[name] = 86400.0 * r
    sp = z["mean_sp"].astype(float)[:, None]
    below = np.concatenate([pl[:, 1:], pl[:, -1:] + 2500.0], 1) + 0 * sp > sp - 1000.0  # the level below is under ground
    for name in out:
        out[name] = np.where(below, 0.0, out[name])
    return out


def explain(a):
    """The sub-grid transport's one-day change, through the core's own encoder into the rows and modes of the Π
    field, against the law's one-day residual of the same day (``--collection``). Per field, third of the layers
    and band of degrees, over the days and modes with each mode's mean of the year removed: the correlation, the
    share of the residual's variance a factor of one explains (1 − |y − r|²/|y|²), the best factor, |r|²/|y|²."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import residual_memory as rm

    z = np.load(os.path.join(a.out, f"{a.moments}_{a.year}.npz"))
    tag = a.key if a.moments == "moments" else f"{a.moments}_{a.key}"
    col = np.load(os.path.join(ROOT, a.collection, "residual.npz"), allow_pickle=True)
    day_index = {str(d): i for i, d in enumerate(z["dates"])}
    keep = [i for i, d in enumerate(col["dates"]) if str(d) in day_index and day_index[str(d)] >= 1][::a.every]
    dates = [str(col["dates"][i]) for i in keep]
    parts = ("all", "horizontal", "vertical")
    R = {pt: tendencies(z, a.key, pt) for pt in parts}
    fc, pi, _ = rm.world(argparse.Namespace(world=os.path.join(ROOT, a.world), data=a.coarse))
    m = fc.models["w"]
    fwd = pi.fwd.double()
    y = torch.as_tensor(col["y"][keep]).double() @ torch.as_tensor(col["inv"]).double() @ fwd  # into this basis
    r = {pt: [] for pt in parts}
    t0 = time.time()
    for i0 in range(0, len(dates), a.batch):
        ds = dates[i0:i0 + a.batch]
        start = [(dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat() for d in ds]  # the forecast's start
        x0, _ = fc.initial_state(start)
        idx = [day_index[d] for d in ds]
        for pt in parts:
            enc = []
            for sign in (1.0, -1.0):
                x = dict(x0)
                for v in ("t", "u", "v"):
                    x[v] = x0[v] + sign * torch.as_tensor(R[pt][v][idx]).to(x0[v])
                enc.append(pi.pack_state(m.encode(x)).double())
            r[pt].append(0.5 * (enc[0] - enc[1]) @ fwd)
        print(f"{min(i0 + a.batch, len(dates))}/{len(dates)} days ({time.time() - t0:.0f} s)", flush=True)
    r = {pt: torch.cat(v) for pt, v in r.items()}
    deg = pi.deg.cpu()
    rows = {}
    ya = y - y.mean(0, keepdim=True)
    for pt in parts:
        ra = r[pt] - r[pt].mean(0, keepdim=True)
        for f, rr in pi.rows.items():
            idx = torch.arange(pi.P)[rr]
            groups = [("all", idx)] if len(idx) == 1 else list(zip(("top", "mid", "low"), torch.tensor_split(idx, 3)))
            for g, gi in groups:
                for b, (lo, hi) in BANDS.items():
                    on = (deg >= lo) & (deg <= hi)
                    yy, rv = ya[:, gi][..., on], ra[:, gi][..., on]
                    syy, srr, syr = float((yy * yy).sum()), float((rv * rv).sum()), float((yy * rv).sum())
                    rows[f"{pt} {f} {g} {b}"] = {
                        "corr": syr / max(math.sqrt(syy * srr), 1e-300), "explained_at_1": 1 - float(((yy - rv) ** 2).sum()) / syy,
                        "factor": syr / max(srr, 1e-300), "size": srr / syy,
                        "standing_corr": float(torch.nn.functional.cosine_similarity(
                            y.mean(0)[gi][..., on].flatten(), r[pt].mean(0)[gi][..., on].flatten(), dim=0))}
    for k, v in rows.items():
        print(f"{k:34s} " + "  ".join(f"{kk}={vv:+.3f}" for kk, vv in v.items()), flush=True)
    json.dump({"dates": [dates[0], dates[-1], len(dates)], "key": a.key, "collection": a.collection, "rows": rows},
              open(os.path.join(a.out, f"explain_{a.year}_{tag}.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, f"explain_{a.year}_{tag}.npz"), y=y.float().numpy(), deg=deg.numpy(),
             dates=np.array(dates), fwd=fwd.float().numpy(), **{f"r_{pt}": v.float().numpy() for pt, v in r.items()})


def to_cells(field, lat_c, lon_c, lat_v, lon_v):
    """A field on the coarse grid [..., lat, lon] at the mesh's cells [..., V]: bilinear in latitude (held beyond
    the first and last row) and longitude (periodic). Angles in degrees."""
    fi = np.clip((lat_v - lat_c[0]) / (lat_c[1] - lat_c[0]), 0, len(lat_c) - 1)
    i0 = np.minimum(fi.astype(int), len(lat_c) - 2)
    wi = fi - i0
    fj = ((lon_v - lon_c[0]) % 360.0) / (lon_c[1] - lon_c[0])
    j0 = fj.astype(int) % len(lon_c)
    j1, wj = (j0 + 1) % len(lon_c), fj - np.floor(fj)
    return ((1 - wi) * (1 - wj) * field[..., i0, j0] + (1 - wi) * wj * field[..., i0, j1]
            + wi * (1 - wj) * field[..., i0 + 1, j0] + wi * wj * field[..., i0 + 1, j1])


def window_heating(a, year):
    """The heating the fine data give for the window of every one-day forecast of a year, box means on the coarse
    grid in W/m² [days, lat, lon] (day 0 has no day before it in the file: NaN): the latent heat of the precipitation
    (the seven 6-hour sums that end at 06 of the day before … 18 of the day, weighted by how many of the four pairs
    of snapshots of the two daily means span them) and the sensible heat from the ground (upward)."""
    f, c, w_lat, w_lon = grids(a)
    P = lambda x: np.einsum("jf,...fg,kg->...jk", w_lat, x, w_lon, optimize=True)  # noqa: E731
    src = {v: np.load(os.path.join(a.fine, str(year), f"{v}.npy"), mmap_mode="r") for v in ("tp6", "sshf")}
    tp, sh = P(np.asarray(src["tp6"], np.float64)), P(np.asarray(src["sshf"], np.float64))  # [steps, lat, lon]
    days = tp.shape[0] // 4
    ramp = np.array([1, 2, 3, 4, 3, 2, 1]) / 16.0
    lat_heat = np.full((days, *tp.shape[1:]), np.nan)
    sen_heat = np.full_like(lat_heat, np.nan)
    for i in range(1, days):
        lat_heat[i] = LV * 1000.0 / 21600.0 * np.tensordot(ramp, tp[4 * i - 3:4 * i + 4], 1)  # W/m²
        sen_heat[i] = -np.tensordot(WINDOW, sh[4 * i - 4:4 * i + 4], 1)  # upward: the store counts downward
    return lat_heat, sen_heat, c


def heatfields(a):
    """``window_heating`` of a year kept as a file (what the heating network learns and what ``inject`` reads)."""
    lat_heat, sen_heat, c = window_heating(a, a.year)
    area = np.cos(np.deg2rad(c["lat"].astype(float)))[:, None] + 0 * lat_heat[1]
    n = lat_heat.shape[0] - 1
    print(f"{a.year}: {n + 1} days, mean heating (W/m²): latent {np.nansum(lat_heat[1:] * area) / (area.sum() * n):.1f}, "
          f"sensible {np.nansum(sen_heat[1:] * area) / (area.sum() * n):.1f}")
    np.savez(os.path.join(a.out, f"heating_{a.year}.npz"), latent=lat_heat.astype(np.float32),
             sensible=sen_heat.astype(np.float32), lat=c["lat"].astype(float), lon=c["lon"].astype(float))
    # that year's own climate (mean and first annual harmonic): the reference of a core whose standing source was
    # fitted on that year's residuals (``InferredHeating(reference=…)``)
    doy = np.arange(n + 1)
    np.savez(os.path.join(a.out, f"heating_ref_{a.year}.npz"), latent=seasonal_fit(lat_heat.astype(float), doy),
             sensible=seasonal_fit(sen_heat.astype(float), doy), years=np.array([a.year]))


def heating(a):
    """The column's diabatic heating that the data give (the latent heat of the precipitation and the sensible heat
    from the ground, over the window of the one-day forecast; the store's radiation fluxes are empty), box means on
    the coarse grid, against the temperature residual of the law in the same units: (c_p p_s/g) Σ_k Δσ_k δT_k per
    day, in W/m². Per band of degrees over the days and modes, each mode's mean of the year removed: correlation,
    the best factor (1 if the residual were this heating), |heating|²/|residual|²; and per third of the layers the
    correlation of that part of the temperature residual with the column's heating."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import residual_memory as rm

    lat_heat, sen_heat, c = window_heating(a, a.year)
    days = lat_heat.shape[0]
    first = dt.date(a.year, 1, 1)
    day_index = {(first + dt.timedelta(days=i)).isoformat(): i for i in range(days)}
    col = np.load(os.path.join(ROOT, a.collection, "residual.npz"), allow_pickle=True)
    keep = [i for i, d in enumerate(col["dates"]) if str(d) in day_index and day_index[str(d)] >= 1]
    idx = [day_index[str(col["dates"][i])] for i in keep]
    fc, pi, _ = rm.world(argparse.Namespace(world=os.path.join(ROOT, a.world), data=a.coarse))
    core = fc.models["w"].core
    mesh = core.ops.mesh
    lat_v, lon_v = np.rad2deg(np.asarray(mesh.lat, float)), np.rad2deg(np.asarray(mesh.lon, float)) % 360.0
    fwd, deg = pi.fwd.double(), pi.deg.cpu()
    assert fwd.shape[0] == len(lat_v), "the Π field's cells are not the mesh's vertices"
    lat_c, lon_c = c["lat"].astype(float), c["lon"].astype(float)
    cells = lambda x: torch.as_tensor(to_cells(x, lat_c, lon_c, lat_v, lon_v))  # noqa: E731
    z = np.load(os.path.join(a.out, f"moments_{a.year}.npz"))
    ps = cells(z["mean_sp"].astype(float)[[i - 1 for i in idx]])  # the forecast's start [days, V]
    y = torch.as_tensor(col["y"][keep]).double() @ torch.as_tensor(col["inv"]).double()  # [days, P, V]
    rows_t = torch.arange(pi.P)[pi.rows["temp"]]
    ds = core.dsigma.double().cpu()
    to_wm2 = 1004.0 / 9.81 / 86400.0 * ps  # K per day of a layer → W/m² per unit of Δσ
    resid = {"column": (y[:, rows_t] * ds[:, None]).sum(1) * to_wm2}
    for g, gi in zip(("top", "mid", "low"), torch.tensor_split(torch.arange(len(rows_t)), 3)):
        resid[g] = (y[:, rows_t[gi]] * ds[gi, None]).sum(1) * to_wm2
    heat = {"latent": cells(lat_heat[idx]), "sensible": cells(sen_heat[idx])}
    heat["both"] = heat["latent"] + heat["sensible"]
    # the vorticity's side of the same heating: the ascent it holds up stretches the planetary vorticity, f D, with
    # outflow above the heating and inflow below it. The heating times sin(latitude) is that pattern, to a factor
    rows_z = torch.arange(pi.P)[pi.rows["zeta"]]
    spin = torch.as_tensor(np.sin(np.deg2rad(lat_v))) * heat["latent"]
    for g, gi in zip(("top", "mid", "low"), torch.tensor_split(torch.arange(len(rows_z)), 3)):
        resid[f"zeta {g}"] = (y[:, rows_z[gi]] * ds[gi, None]).sum(1) / ds[gi].sum()
    heat["latent × sin(lat)"] = spin
    modes = lambda x: (x - x.mean(0, keepdim=True)) @ fwd  # noqa: E731
    rows = {}
    for rn, rv in resid.items():
        ym = modes(rv)
        for hn, hv in heat.items():
            if rn.startswith("zeta") != hn.endswith("sin(lat)"):
                continue
            hm = modes(hv)
            for b, (lo, hi) in {**BANDS, "n1-30": (1, 30)}.items():
                on = (deg >= lo) & (deg <= hi)
                yy, hh = ym[:, on], hm[:, on]
                syy, shh, syh = float((yy * yy).sum()), float((hh * hh).sum()), float((yy * hh).sum())
                rows[f"{rn} | {hn} | {b}"] = {"corr": syh / math.sqrt(syy * shh), "factor": syh / shh, "size": shh / syy,
                                               "rms_resid": math.sqrt(syy / yy.shape[0]), "rms_heat": math.sqrt(shh / hh.shape[0])}
    for k, v in rows.items():
        print(f"{k:32s} " + "  ".join(f"{kk}={vv:+.3f}" for kk, vv in v.items()), flush=True)
    area = np.cos(np.deg2rad(lat_c))[:, None] + 0 * lat_heat[1]
    print(f"mean heating of the year (W/m²): latent {np.nansum(lat_heat[1:] * area) / (area.sum() * (days - 1)):.1f}, "
          f"sensible {np.nansum(sen_heat[1:] * area) / (area.sum() * (days - 1)):.1f}")
    json.dump({"days": len(keep), "collection": a.collection, "rows": rows},
              open(os.path.join(a.out, f"heating_{a.year}.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, f"heating_{a.year}.npz"), latent=lat_heat.astype(np.float32),
             sensible=sen_heat.astype(np.float32), lat=lat_c, lon=lon_c)


def amplitude(a):
    """Does the PRECISION of the fine grid tell where the law's residual is large? The residual's local energy (a band
    of degrees, the rows of a field's third of the layers, each row in units of its own rms, smoothed to degrees
    ≤ ``--smooth``) against the sub-grid variances of the same forecast's window at the same place, in the logarithm:
    the correlation over days and places, the same with each place's mean of the year removed (what depends on the
    day's state), and the share of the logarithm's variance that a linear fit explains on the even months after a
    fit on the odd ones, for (o) the cover of the creation map (latitude hats × season), (i) the place alone, (ii) the place and what the coarse state at the forecast's start
    gives (the gradient model), (iii) the place and the true sub-grid variances of the start day (a perfect
    inference from the present state), (iv) the place and the true sub-grid variances and heating of the window."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import residual_memory as rm

    z = np.load(os.path.join(a.out, f"moments_{a.year}.npz"))
    h = np.load(os.path.join(a.out, f"heating_{a.year}.npz"))
    col = np.load(os.path.join(ROOT, a.collection, "residual.npz"), allow_pickle=True)
    day_index = {str(d): i for i, d in enumerate(z["dates"])}
    keep = [i for i, d in enumerate(col["dates"]) if str(d) in day_index and day_index[str(d)] >= 1]
    idx = np.array([day_index[str(col["dates"][i])] for i in keep])
    months = np.array([int(str(col["dates"][i])[5:7]) for i in keep])
    fc, pi, _ = rm.world(argparse.Namespace(world=os.path.join(ROOT, a.world), data=a.coarse))
    mesh = fc.models["w"].core.ops.mesh
    lat_v, lon_v = np.rad2deg(np.asarray(mesh.lat, float)), np.rad2deg(np.asarray(mesh.lon, float)) % 360.0
    lat_c, lon_c = z["lat"].astype(float), z["lon"].astype(float)
    inv = torch.as_tensor(col["inv"]).double()  # [M, V]: the modes of the collection → the cells
    fwd = torch.linalg.pinv(inv)  # [V, M]
    deg = torch.as_tensor(col["deg"])
    low = (deg <= a.smooth).double()
    smooth = lambda x: ((x @ fwd) * low) @ inv  # noqa: E731

    def log_field(x):  # [D, V] positive → the logarithm of its smoothed field
        x = smooth(torch.as_tensor(x).double())
        return torch.log(x.clamp_min(0.05 * float(x.mean())))

    cells = lambda x: to_cells(np.asarray(x, float), lat_c, lon_c, lat_v, lon_v)  # noqa: E731
    lev = list(z["levels"])
    k = {p: lev.index(p) for p in (250, 500, 700, 850)}
    true = {"T 850": z["win_tt"][idx, k[850]], "T 500": z["win_tt"][idx, k[500]],
            "wind 250": z["win_uu"][idx, k[250]].astype(float) + z["win_vv"][idx, k[250]],
            "wind 500": z["win_uu"][idx, k[500]].astype(float) + z["win_vv"][idx, k[500]],
            "wind 850": z["win_uu"][idx, k[850]].astype(float) + z["win_vv"][idx, k[850]],
            "omega 500": z["win_ww"][idx, k[500]], "q 700": z["win_qq"][idx, k[700]],
            "latent heating": np.abs(h["latent"][idx])}
    start = idx - 1  # the daily-mean state the forecast starts from
    gm = lambda v, p: gradient_model(z[f"mean_{v}"][start, k[p]].astype(float), z[f"mean_{v}"][start, k[p]].astype(float))  # noqa: E731
    given = {"T 850": gm("t", 850), "T 500": gm("t", 500), "wind 250": gm("u", 250) + gm("v", 250),
             "wind 500": gm("u", 500) + gm("v", 500), "wind 850": gm("u", 850) + gm("v", 850), "q 700": gm("q", 700)}
    # the true sub-grid variances of the start day alone: what a perfect inference from the present state would give
    now = {"T 850": z["day_tt"][start, k[850]], "T 500": z["day_tt"][start, k[500]],
           "wind 250": z["day_uu"][start, k[250]].astype(float) + z["day_vv"][start, k[250]],
           "wind 500": z["day_uu"][start, k[500]].astype(float) + z["day_vv"][start, k[500]],
           "wind 850": z["day_uu"][start, k[850]].astype(float) + z["day_vv"][start, k[850]],
           "omega 500": z["day_ww"][start, k[500]], "q 700": z["day_qq"][start, k[700]]}
    true = {n: log_field(cells(x)) for n, x in true.items()}
    given = {n: log_field(cells(x)) for n, x in given.items()}
    now = {n: log_field(cells(x)) for n, x in now.items()}
    y = torch.as_tensor(col["y"][keep]).double()  # [D, P, M]
    train = torch.as_tensor(months % 2 == 1)
    out = {}
    # what the creation map's cover can hold (§65.12): hats of |latitude| at 0, 30, 60, 90° × summer / winter
    doy = np.array([dt.date.fromisoformat(str(col["dates"][i])).timetuple().tm_yday - 1 for i in keep])
    winter = torch.as_tensor(np.cos(2 * np.pi * (doy - 14) / 365.25))[:, None] * torch.as_tensor(np.sign(lat_v))[None]
    hats = [torch.as_tensor(np.clip(1 - np.abs(np.abs(lat_v) - n) / 30.0, 0, None)) for n in (0.0, 30.0, 60.0, 90.0)]
    cover = [hh[None] * ss for hh in hats for ss in (0.5 * (1 - winter), 0.5 * (1 + winter))]  # 8 × [D, V]

    def corr(x, yy):
        x, yy = x - x.mean(), yy - yy.mean()
        return float((x * yy).sum() / torch.sqrt((x * x).sum() * (yy * yy).sum()))

    def share(X, t):  # fit on the odd months, the explained share of the variance on the even ones
        Xt, Xe = torch.stack([torch.ones_like(t[train]), *[c[train] for c in X]], -1).flatten(0, 1), \
            torch.stack([torch.ones_like(t[~train]), *[c[~train] for c in X]], -1).flatten(0, 1)
        c = torch.linalg.lstsq(Xt, t[train].flatten()[:, None]).solution[:, 0]
        te = t[~train].flatten()
        return float(1 - ((te - Xe @ c) ** 2).sum() / ((te - te.mean()) ** 2).sum())

    for bname, (lo, hi) in {"n6-12": (6, 12), "n13-30": (13, 30)}.items():
        yb = (y * ((deg >= lo) & (deg <= hi)).double()) @ inv  # [D, P, V]
        yb = yb / yb.pow(2).mean((0, 2), keepdim=True).sqrt()
        for f, rr in pi.rows.items():
            ix = torch.arange(pi.P)[rr]
            if len(ix) == 1:
                continue
            for g, gi in zip(("top", "mid", "low"), torch.tensor_split(ix, 3)):
                e = log_field(yb[:, gi].pow(2).mean(1))
                place = e[train].mean(0, keepdim=True).expand_as(e)
                an = lambda x: x - x.mean(0, keepdim=True)  # noqa: E731
                row = {"corr true": {n: corr(e, x) for n, x in true.items()},
                       "corr true, the place's mean removed": {n: corr(an(e), an(x)) for n, x in true.items()},
                       "corr given, the place's mean removed": {n: corr(an(e), an(x)) for n, x in given.items()},
                       "corr start day's true, the place's mean removed": {n: corr(an(e), an(x)) for n, x in now.items()},
                       "share: cover": share(cover[1:], e), "share: place + cover": share([place, *cover[1:]], e),
                       "share: place": share([place], e), "share: place + given": share([place, *given.values()], e),
                       "share: place + start day's true": share([place, *now.values()], e),
                       "share: place + true": share([place, *true.values()], e)}
                out[f"{f} {g} {bname}"] = row
                best = max(row["corr true, the place's mean removed"].items(), key=lambda kv: abs(kv[1]))
                bg = max(row["corr given, the place's mean removed"].items(), key=lambda kv: abs(kv[1]))
                bn = max(row["corr start day's true, the place's mean removed"].items(), key=lambda kv: abs(kv[1]))
                print(f"{f} {g} {bname}: share cover {row['share: cover']:.3f}  place + cover {row['share: place + cover']:.3f}  "
                      f"place {row['share: place']:.3f}  + given {row['share: place + given']:.3f}  "
                      f"+ start day's true {row['share: place + start day' + chr(39) + 's true']:.3f}  + true {row['share: place + true']:.3f}   "
                      f"strongest (place's mean removed): true {best[0]} {best[1]:+.2f}, start day's true {bn[0]} {bn[1]:+.2f}, "
                      f"given {bg[0]} {bg[1]:+.2f}", flush=True)
    json.dump(out, open(os.path.join(a.out, f"amplitude_{a.year}.json"), "w"), indent=1)


def seasonal_fit(x, doy):
    """The mean and first annual harmonic of x [days, ...] by least squares over the days that are finite:
    coefficients [3, ...] of 1, cos, sin of 2π doy / 365.25."""
    ang = 2 * np.pi * np.asarray(doy, float) / 365.25
    S = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)
    ok = np.isfinite(x.reshape(len(x), -1)).all(1)
    coef = np.linalg.lstsq(S[ok], x[ok].reshape(int(ok.sum()), -1), rcond=None)[0]
    return coef.reshape(3, *x.shape[1:])


def seasonal_eval(coef, doy):
    ang = 2 * np.pi * np.asarray(doy, float) / 365.25
    S = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)
    return np.tensordot(S, coef, 1)


def seasonal_anomaly(x, doy):
    """x [days, ...] less its own mean and first annual harmonic."""
    return x - seasonal_eval(seasonal_fit(x, doy), doy)


def _HEAT(heat, latent=1.0, sensible=1.0, sink=None):
    return {"heat": heat, "latent": latent, "sensible": sensible, "sink": sink}


VARIANTS = {"none": None,
            "latent": _HEAT("own", sensible=0.0), "latent x 0.5": _HEAT("own", 0.5, 0.0), "latent + sensible": _HEAT("own"),
            "true + sink q": _HEAT("own", sink="q"), "true + sink q deep": _HEAT("own", sink="q deep"),
            "true (clim)": _HEAT("clim"), "true (clim) + sink q": _HEAT("clim", sink="q"),
            "true (clim) + sink q deep": _HEAT("clim", sink="q deep"),
            "net": _HEAT("net"), "net + sink q": _HEAT("net", sink="q"), "net + sink q deep": _HEAT("net", sink="q deep"),
            "net (ref) + sink q": _HEAT("netref", sink="q"),
            "module": _HEAT("module"), "module + sink q": _HEAT("module", sink="q"),
            "module + sink q deep": _HEAT("module", sink="q deep"),
            "module + sink q, n >= 6": {**_HEAT("module", sink="q"), "min_degree": 6},
            "module (ref) + sink q": {**_HEAT("module", sink="q"), "ref": True}}


def inject(a):
    """A heating put INTO the core: one-day forecasts of the law without the random force, started from the day
    before every ``--every``-th day of the year, with the heating anomaly of the forecast's window held as a
    temperature rate, against the same forecasts without it. Latent heat goes into a deep profile (a half sine
    between σ = 0.15 and the ground), the ground's sensible heat into the lowest tenth of the mass. The core's
    relaxation to the climate and the law's standing source stand for the mean heating, so only an anomaly goes in.

    ``--variants`` picks from VARIANTS; a variant names where the heating comes from and what goes with it:
      heat "own"   the data's heating less its mean and annual cycle of this very year (the upper bound of what an
                   inferred heating can give; ``heatfields`` must have run)
           "clim"  the data's heating less the mean and annual cycle of other years (``--clim``, as a network
                   that never saw this year must count it)
           "net"   the anomaly a network infers from the start state (``--net-pred``, ``precision_net.py heat``)
           "netref" the same counted from the climate of ``--ref`` (the year the core's standing source was fitted
                   on) and not from the network's training years: the network's anomaly + the two climates'
                   difference. For this year's own ``heating_ref_<year>.npz`` that is net + own − clim
           "module" the core's own module (``ncore.physics.inferred_heating``, the network of ``--net``) reading
                   the state every forecast day starts from: on the first day the analysis, afterwards the
                   forecast's own state. This is what a world with ``inferred_heating`` runs
      sink         the vapour the rain takes: −Q′/L_v out of the column, shared over the layers in proportion to
                   their vapour ("q") or to vapour × the heating's profile ("q deep"); a layer gives at most nine
                   tenths of its vapour in the day
    ``--days`` > 1 carries every forecast on from its own state (the data's heating and the network's file then give
    the window of every day; only "module" is a forecast). Printed per variant: the residual's energy of the first
    day in the Π field's rows and bands and the grid's errors of every day, as ratios to the run without heating."""
    import torch
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import residual_memory as rm
    from ncore.dynamics.sigma_dual import SigmaDualState

    h = np.load(os.path.join(a.out, f"heating_{a.year}.npz"))
    days = h["latent"].shape[0]
    first = dt.date(a.year, 1, 1)
    doy = np.arange(days)
    variants = {v.strip(): VARIANTS[v.strip()] for v in a.variants.split(",")}
    assert "none" in variants, "the run without heating is what every ratio is taken to"
    need = {spec["heat"] for spec in variants.values() if spec}
    if "module" in need:  # the data's heating beside what the module infers
        need = (need - {"module"}) | {"own"}
    if "netref" in need:
        need |= {"net", "clim"}
    heat = {}
    if "own" in need:
        heat["own"] = {k: seasonal_anomaly(h[k].astype(float), doy) for k in ("latent", "sensible")}
    if "clim" in need:
        cl = np.load(a.clim)
        heat["clim"] = {k: h[k].astype(float) - seasonal_eval(cl[k].astype(float), doy) for k in ("latent", "sensible")}
    if "net" in need:
        nt = np.load(a.net_pred)
        assert nt["latent"].shape == h["latent"].shape, "the network's file is of another year or grid"
        heat["net"] = {k: nt[k].astype(float) for k in ("latent", "sensible")}
    if "netref" in need:
        rf = np.load(a.ref)
        cl = np.load(a.clim)
        heat["netref"] = {k: heat["net"][k] + seasonal_eval(cl[k].astype(float), doy) - seasonal_eval(rf[k].astype(float), doy)
                          for k in ("latent", "sensible")}
    fc, pi, _ = rm.world(argparse.Namespace(world=os.path.join(ROOT, a.world), data=a.coarse))
    m = fc.models["w"]
    core = m.core
    assert m.physics is None and getattr(m, "noise", None) is None, "the world has learned physics of its own"
    mesh = core.ops.mesh
    lat_v, lon_v = np.rad2deg(np.asarray(mesh.lat, float)), np.rad2deg(np.asarray(mesh.lon, float)) % 360.0
    lat_c, lon_c = h["lat"].astype(float), h["lon"].astype(float)
    sig, ds = core.sigma.double().cpu(), core.dsigma.double().cpu()
    deep = torch.where(sig > 0.15, torch.sin(math.pi * (sig - 0.15) / 0.85), torch.zeros_like(sig)).clamp_min(0)
    deep = deep / (deep * ds).sum()
    shallow = torch.exp(-(1 - sig) / 0.1)
    shallow = shallow / (shallow * ds).sum()
    valid = [(first + dt.timedelta(days=i)).isoformat() for i in range(2 + a.offset, days - a.days + 1, a.every)]
    modules = {}
    for v, spec in variants.items():
        if spec and spec["heat"] == "module":
            from ncore.physics.inferred_heating import InferredHeating
            modules[v] = InferredHeating(core, mesh.lat, mesh.lon, fc.levels, fc.lat, fc.lon, a.net, latent=spec["latent"],
                                         sensible=spec["sensible"], sink=spec["sink"], min_degree=spec.get("min_degree", 0),
                                         reference=a.ref if spec.get("ref") else None)
            modules[v].set_modes(pi.fwd, pi.inv, pi.deg)
    fwd, deg = pi.fwd.double(), pi.deg.cpu()
    lev = [int(x) for x in fc.levels]
    grid = {"z500": ("z", lev.index(500)), "t850": ("t", lev.index(850)), "t500": ("t", lev.index(500)),
            "u250": ("u", lev.index(250)), "u850": ("u", lev.index(850)), "q700": ("q", lev.index(700)), "sp": ("sp", None)}
    wlat = torch.cos(torch.deg2rad(torch.as_tensor(np.asarray(fc.lat, float))))
    belt = {"globe": torch.ones_like(wlat), "tropics": (torch.as_tensor(np.abs(np.asarray(fc.lat, float))) < 20).double(),
            "extratropics": (torch.as_tensor(np.abs(np.asarray(fc.lat, float))) >= 20).double()}
    R = {v: [] for v in variants}
    E = {v: {g: {b: np.zeros((len(valid), a.days)) for b in belt} for g in grid} for v in variants}  # squared errors
    # what the module infers on the forecast's own state, per date and day: mean and square of the latent anomaly,
    # its product with the data's of the same window and the data's square (W/m², mesh cells)
    seen = {v: {k: np.zeros((len(valid), a.days)) for k in ("mean", "square", "cross", "true_square")} for v in modules}
    keep = (pi.noise, pi.ledger_every, m.exchange)
    t0 = time.time()
    try:
        pi.noise, pi.ledger_every, m.exchange = 0.0, 0, None  # the law alone, as the warm start runs it
        for i0 in range(0, len(valid), a.batch):
            ds_valid = valid[i0:i0 + a.batch]
            start = [(dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat() for d in ds_valid]
            later = lambda k: [(dt.date.fromisoformat(d) + dt.timedelta(days=k)).isoformat() for d in ds_valid]  # noqa: E731
            truth = [fc.initial_state(later(k))[0] for k in range(a.days)]
            xp, tp = fc.initial_state(start)
            now = pi.pack_state(m.encode(truth[0])).double()
            idx = np.array([(dt.date.fromisoformat(d) - first).days for d in ds_valid])
            on_mesh = [{s: {k: torch.as_tensor(to_cells(x[idx + lead], lat_c, lon_c, lat_v, lon_v)) for k, x in d.items()}
                        for s, d in heat.items()} for lead in range(a.days)]  # W/m² [B, V] of every day's window
            for v, spec in variants.items():
                def physics(s0, model, forcings, spec=spec):
                    z = s0.map(torch.zeros_like)
                    ps = torch.exp(s0.lnps.double())
                    rate = 9.81 / (1004.0 * ps)  # K/s per W/m² of a layer of unit Δσ weight
                    q_lat = spec["latent"] * today[spec["heat"]]["latent"].to(rate)
                    q_sen = spec["sensible"] * today[spec["heat"]]["sensible"].to(rate)
                    col = q_lat[:, None] * deep[None, :, None] + q_sen[:, None] * shallow[None, :, None]
                    dq = z.q
                    if spec.get("sink"):
                        vap = s0.q.double().clamp_min(0)
                        share = vap * deep[None, :, None] if spec["sink"] == "q deep" else vap
                        column = (share * ds[None, :, None]).sum(1).clamp_min(1e-12)
                        dq = -(q_lat / LV * 9.81 / (ps * column))[:, None] * share  # kg/kg per second
                        dq = torch.maximum(dq, -0.9 * vap / 86400.0).to(s0.q)
                    return SigmaDualState(z.u, (rate[:, None] * col).to(s0.temp), dq, z.lnps)

                m.physics = None if spec is None or spec["heat"] == "module" else physics
                m.inferred = modules.get(v)
                pi.reset()
                state = xp
                for lead in range(a.days):
                    today = on_mesh[lead]
                    yp = m(state, {"time": tp + 86400.0 * lead, "cosz_offsets_h": fc.cosz})
                    if v in modules and "own" in on_mesh[lead]:
                        got, true = modules[v].last["applied"][:, 0].double().cpu(), on_mesh[lead]["own"]["latent"].double()
                        for k, x in (("mean", got), ("square", got * got), ("cross", got * true), ("true_square", true * true)):
                            seen[v][k][i0:i0 + len(ds_valid), lead] = x.mean(1).numpy()
                    if lead == 0:
                        fy = m._last[1] if getattr(m, "continuous_mesh", False) and m._last is not None else m.encode(yp)
                        R[v].append(((now - pi.pack_state(fy).double()) @ fwd).float())
                    for g, (f, k) in grid.items():
                        e = (yp[f] - truth[lead][f].to(yp[f])).double().cpu()
                        e = (e if k is None else e[:, k]) ** 2  # [B, lat, lon]
                        for b, on in belt.items():
                            E[v][g][b][i0:i0 + len(ds_valid), lead] = ((e.mean(-1) * (wlat * on)).sum(-1) / (wlat * on).sum()).numpy()
                    state = yp
            print(f"{min(i0 + a.batch, len(valid))}/{len(valid)} days ({time.time() - t0:.0f} s)", flush=True)
    finally:
        pi.noise, pi.ledger_every, m.exchange = keep
        m.physics, m.inferred = None, None
    tag = f"_{a.tag}" if a.tag else ""
    # the squared errors of every date [variant, field, belt, date, day] (and what the module inferred), for a
    # paired test over the dates and for runs made in pieces (``--offset``): mode inject-score
    np.savez(os.path.join(a.out, f"inject_{a.year}{tag}_errors.npz"), dates=np.array(valid), variants=np.array(list(variants)),
             fields=np.array(list(grid)), belts=np.array(list(belt)),
             err=np.array([[[E[v][g][b] for b in belt] for g in grid] for v in variants]),
             **{f"seen {v}": np.array([seen[v][k] for k in ("mean", "square", "cross", "true_square")]) for v in seen})
    G = {v: {g: {b: E[v][g][b].sum(0) for b in belt} for g in grid} for v in variants}
    seen = {v: {k: x.sum(0) for k, x in d.items()} for v, d in seen.items()}
    R = {v: torch.cat(x).double() for v, x in R.items()}
    out = {"days": len(valid), "variants": {}}
    base = R["none"] - R["none"].mean(0, keepdim=True)
    for v in variants:
        if v == "none":
            continue
        rows = {}
        ra = R[v] - R[v].mean(0, keepdim=True)
        for f, rr in pi.rows.items():
            ix = torch.arange(pi.P)[rr]
            groups = [("all", ix)] if len(ix) == 1 else list(zip(("top", "mid", "low"), torch.tensor_split(ix, 3)))
            for g, gi in groups:
                for b, (lo, hi) in BANDS.items():
                    on = (deg >= lo) & (deg <= hi)
                    rows[f"{f} {g} {b}"] = {"total": float((R[v][:, gi][..., on] ** 2).sum() / (R["none"][:, gi][..., on] ** 2).sum()),
                                            "anomaly": float((ra[:, gi][..., on] ** 2).sum() / (base[:, gi][..., on] ** 2).sum())}
        byday = {g: {b: np.sqrt(G[v][g][b] / G["none"][g][b]).tolist() for b in belt} for g in grid}
        gridr = {g: {b: byday[g][b][0] for b in belt} for g in grid}
        out["variants"][v] = {"rows": rows, "grid_rmse_ratio": gridr, "grid_rmse_ratio_by_day": byday}
        print(f"== {v}: residual energy of day 1 / the run without heating (anomaly from the sample's mean)")
        for k, r in rows.items():
            if k.endswith("n1-5"):
                name = k[:-5]
                print(f"   {name:10s} " + "  ".join(f"{b} {rows[f'{name} {b}']['anomaly']:.3f}" for b in BANDS))
        print("   grid rmse ratio, day 1 (globe / tropics / extratropics): " + "  ".join(
            f"{g} {gridr[g]['globe']:.3f}/{gridr[g]['tropics']:.3f}/{gridr[g]['extratropics']:.3f}" for g in grid))
        if v in seen and seen[v]["true_square"].any():
            n = len(valid)
            mod = {"mean": (seen[v]["mean"] / n).tolist(), "rms": np.sqrt(seen[v]["square"] / n).tolist(),
                   "true rms": np.sqrt(seen[v]["true_square"] / n).tolist(),
                   "corr": (seen[v]["cross"] / np.sqrt(seen[v]["square"] * seen[v]["true_square"])).tolist()}
            out["variants"][v]["inferred latent anomaly by day (W/m²)"] = mod
            print("   the module's latent anomaly by day: mean " + " ".join(f"{x:+.1f}" for x in mod["mean"]) + "   rms "
                  + " ".join(f"{x:.0f}" for x in mod["rms"]) + f"   (the data's {mod['true rms'][0]:.0f})   pattern corr "
                  + " ".join(f"{x:.2f}" for x in mod["corr"]))
        if a.days > 1:
            for g in grid:
                print(f"   {g:5s} by day, globe: " + " ".join(f"{x:.3f}" for x in byday[g]["globe"])
                      + "   tropics: " + " ".join(f"{x:.3f}" for x in byday[g]["tropics"]))
    out["grid_rmse_none"] = {g: {b: float(np.sqrt(G["none"][g][b][0] / len(valid))) for b in belt} for g in grid}
    out["grid_rmse_none_by_day"] = {g: {b: np.sqrt(G["none"][g][b] / len(valid)).tolist() for b in belt} for g in grid}
    json.dump(out, open(os.path.join(a.out, f"inject_{a.year}{tag}.json"), "w"), indent=1)


def inject_score(a):
    """The runs of ``inject`` named by ``--tag T1,T2,…`` (pieces of one experiment, or one run) read together: rmse
    ratios to the run without heating per day with a paired bootstrap over the dates (* = the 95 % interval of the
    ratio leaves 1), and what the core's module inferred by day."""
    runs = [np.load(os.path.join(a.out, f"inject_{a.year}_{t}_errors.npz")) for t in a.tag.split(",")]
    names = [v for v in runs[0]["variants"] if all(v in r["variants"] for r in runs)]
    fields, belts = list(runs[0]["fields"]), list(runs[0]["belts"])
    pick = lambda r: r["err"][[list(r["variants"]).index(v) for v in names]]  # noqa: E731
    err, dates = np.concatenate([pick(r) for r in runs], 3), np.concatenate([r["dates"] for r in runs])
    assert len(set(dates)) == len(dates), "a date is in two of the runs"
    n, base = len(dates), names.index("none")
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    print(f"{n} dates; rmse without heating (globe, by day): " + "  ".join(
        f"{g} " + " ".join(f"{x:.4g}" for x in np.sqrt(err[base, i, 0].mean(0))) for i, g in enumerate(fields)))
    out = {"dates": dates.tolist(), "variants": {}}
    for j, v in enumerate(names):
        if j == base:
            continue
        print(f"== {v}: rmse / without heating, by day (* significant)")
        out["variants"][v] = {}
        for i, g in enumerate(fields):
            line = []
            for k, b in enumerate(belts):
                x, y = err[j, i, k], err[base, i, k]
                ratio = np.sqrt(x.mean(0) / y.mean(0))
                bs = np.sqrt(x[idx].mean(1) / y[idx].mean(1))
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                star = (lo > 1) | (hi < 1)
                out["variants"][v][f"{g} {b}"] = {"ratio": ratio.tolist(), "low": lo.tolist(), "high": hi.tolist()}
                line.append(f"{b} " + " ".join(f"{q:.3f}{'*' if t else ' '}" for q, t in zip(ratio, star)))
            print(f"   {g:5s} " + "  ".join(line))
        if all(f"seen {v}" in r for r in runs):
            m, sq, cr, tr = np.concatenate([r[f"seen {v}"] for r in runs], 1).mean(1)
            print("   latent anomaly the module infers: mean " + " ".join(f"{x:+.1f}" for x in m) + "  rms " + " ".join(
                f"{x:.0f}" for x in np.sqrt(sq)) + "  (the data's " + " ".join(f"{x:.0f}" for x in np.sqrt(tr)) + ")  pattern corr "
                + " ".join(f"{x:.2f}" for x in cr / np.sqrt(sq * tr)))
            out["variants"][v]["module"] = {"mean": m.tolist(), "rms": np.sqrt(sq).tolist(), "true rms": np.sqrt(tr).tolist(),
                                            "corr": (cr / np.sqrt(sq * tr)).tolist()}
    json.dump(out, open(os.path.join(a.out, f"inject_{a.year}_{a.tag.replace(',', '+')}_score.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["prep", "hours", "check", "infer", "explain", "heatfields", "heating", "inject",
                                     "inject-score",
                                     "amplitude"])
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--fine", default=os.path.join(ROOT, "data/era5_1p5_6h"))
    ap.add_argument("--coarse", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--coarse6h", default=os.path.join(ROOT, "data/era5_5p625_6h"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/subgrid"))
    ap.add_argument("--key", default="win", choices=["win", "day"], help="explain: the moments of the forecast's "
                    "window (win) or of the valid day (day)")
    ap.add_argument("--moments", default="moments", choices=["moments", "hours"], help="explain: the moments in "
                    "space inside a coarse cell (moments) or in time inside the day, at the coarse grid (hours)")
    ap.add_argument("--collection", default="runs/topo/memory_all", help="explain: the law's one-day residuals")
    ap.add_argument("--world", default="runs/topo/subgrid/world.arg", help="explain: the world whose encoder and "
                    "modes are used")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--smooth", type=int, default=10, help="amplitude: the degrees the local energy is smoothed to")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--variants", default="none,latent,latent x 0.5,latent + sensible", help="inject: names of VARIANTS")
    ap.add_argument("--clim", default=os.path.join(ROOT, "runs/topo/subgrid/heating_clim.npz"), help="inject: the "
                    "heating's mean and annual cycle of other years (precision_net.py heat writes it)")
    ap.add_argument("--net-pred", default=None, help="inject: the heating a network infers for the year")
    ap.add_argument("--ref", default=os.path.join(ROOT, "runs/topo/subgrid/heating_ref_2017.npz"), help="inject: the "
                    "heating climate the core already holds (the year its standing source was fitted on; heatfields "
                    "writes heating_ref_<year>.npz), for the variants \"… (ref) …\"")
    ap.add_argument("--net", default=os.path.join(ROOT, "runs/topo/subgrid/heating_net.pt"), help="inject: the network "
                    "of the core's module (variants \"module …\")")
    ap.add_argument("--days", type=int, default=1, help="inject: the days every forecast is carried on")
    ap.add_argument("--offset", type=int, default=0, help="inject: days added to the first date (an experiment run in "
                    "pieces side by side; inject-score reads their tags together)")
    ap.add_argument("--tag", default="", help="inject: a name for the result file")
    a = ap.parse_args()
    {"prep": prep, "hours": hours, "check": check, "infer": infer, "explain": explain, "heatfields": heatfields, "heating": heating,
     "inject": inject, "inject-score": inject_score, "amplitude": amplitude}[a.mode](a)


if __name__ == "__main__":
    main()
