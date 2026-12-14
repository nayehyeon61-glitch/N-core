"""Export of saved ensemble-mean forecasts (design.md §42): the fields as NetCDF next to the ERA5 truth, a score table
(RMSE and anomaly correlation by lead day) as CSV, and z500 maps of one initial date (ERA5, forecast, error).

    python scripts/export_forecast.py RESULT.json NAME=MEAN.npy OUTDIR [--ref LABEL=EVAL.json:KEY ...]
                                      [--clim-ref CLIM.json] [--date 2018-01-16,2018-06-23] [--label core6dx4]
                                      [--paired PAIRED.json]
                                  ($NCORE_FONT: a font file with Hangul for the map labels)

RESULT.json is a result of scripts/ito_exchange.py (its meta.dates are the initial dates of 2018), MEAN.npy the
``<variant>.mean.npy`` it saved [dates, days, channels, lat, lon] (channels u, v, t, z, q × 13 levels, then sp).
``--ref`` adds the ensemble-mean RMSE of other runs from their evaluation JSON (``rmse_mean`` of KEY) to the table;
``--clim-ref`` the climatology and persistence RMSE of ``docs/results/pifield/clim_ref_2018.json``; ``--paired`` the paired
differences against the first ``--ref`` run (scripts/compare_v6d.py) for a score chart. The anomaly
correlation uses the day-of-year climatology of 2015–2017 (31-day running mean; $NCORE_CLIM_YEARS). Without
``--date`` (comma-separated) the maps show the initial date whose day-5 z500 error is the median one. Lead day k is the daily mean
(00/06/12/18 UTC) k days after the initial day. Data directory: $NCORE_DATA or data/era5_5p625_daily."""
import csv
import datetime as dt
import json
import os
import sys

import numpy as np
from scipy.io import netcdf_file

D = os.environ.get("NCORE_DATA", "data/era5_5p625_daily")
CLIM_YEARS = tuple(int(y) for y in os.environ.get("NCORE_CLIM_YEARS", "2015,2016,2017").split(","))
VARS = ("u", "v", "t", "z", "q")
L = 13
G0 = 9.80665
EXPORT = (("z", 500), ("z", 250), ("z", 850), ("t", 850), ("t", 500), ("u", 250), ("v", 250), ("q", 700), ("sp", None))
SCORED = (("z", 500), ("t", 850), ("u", 250), ("q", 700))
UNITS = {"z": "m2 s-2", "t": "K", "u": "m s-1", "v": "m s-1", "q": "kg kg-1", "sp": "Pa"}
LONG = {"z": "geopotential", "t": "temperature", "u": "eastward wind", "v": "northward wind",
        "q": "specific humidity", "sp": "surface pressure"}


def parse(argv):
    pos, opt = [], {"ref": []}
    it = iter(argv)
    for a in it:
        if a.startswith("--"):
            k = a[2:].replace("-", "_")
            v = next(it)
            opt.setdefault(k, [])
            opt[k] = opt[k] + [v] if k == "ref" else v
        else:
            pos.append(a)
    return pos, opt


def main(argv):
    pos, opt = parse(argv)
    result, run, outdir = pos
    name, mean_path = run.split("=")
    label = opt.get("label", name)
    os.makedirs(outdir, exist_ok=True)
    st = np.load(f"{D}/static.npz")
    lat, lon, lev = st["lat"], st["lon"], [int(p) for p in st["levels"]]
    dates = json.load(open(result))["meta"]["dates"]
    doy = np.array([(dt.date.fromisoformat(d) - dt.date(2018, 1, 1)).days for d in dates])
    F = np.load(mean_path, mmap_mode="r")
    N, ND = F.shape[:2]
    assert N == len(dates), (F.shape, len(dates))
    w = np.cos(np.deg2rad(lat))
    w2 = (w / w.mean())[:, None]
    cache = {}

    def era5(v):
        if v not in cache:
            cache[v] = {y: np.load(f"{D}/{y}/{v}.npy", mmap_mode="r") for y in (2018, 2019) if os.path.exists(f"{D}/{y}/{v}.npy")}
        return cache[v]

    def chan(v, p):
        return 5 * L if v == "sp" else VARS.index(v) * L + lev.index(p)

    def truth(v, p):  # [N, D, H, W] valid at initial day + lead
        a = era5(v)
        out = np.empty((N, ND, len(lat), len(lon)), np.float32)
        for i, d in enumerate(doy):
            for k in range(ND):
                day = d + k + 1
                y, j = (2018, day) if day < a[2018].shape[0] else (2019, day - a[2018].shape[0])
                out[i, k] = a[y][j] if v == "sp" else a[y][j, lev.index(p)]
        return out

    def clim(v, p):  # day-of-year mean, 31-day running mean [365, H, W]
        m = np.mean([np.asarray(np.load(f"{D}/{y}/{v}.npy", mmap_mode="r")[:365] if v == "sp" else
                                np.load(f"{D}/{y}/{v}.npy", mmap_mode="r")[:365, lev.index(p)], dtype=np.float64)
                     for y in CLIM_YEARS], 0)
        pad = np.concatenate([m[-15:], m, m[:15]])
        cs = np.cumsum(pad, 0)
        return ((cs[30:] - np.concatenate([np.zeros_like(cs[:1]), cs[:-31]])) / 31)[:365]

    # 1. fields: forecast and ERA5, packed to int16 (CF scale_factor / add_offset)
    nc_path = os.path.join(outdir, f"{label}_ensmean_2018.nc")
    nc = netcdf_file(nc_path, "w", version=2)
    nc.title = f"{label}: 4-member ensemble-mean forecasts from 48 initial dates of 2018, and the ERA5 truth"
    nc.source = "N-core (NN-free Riemannian dynamic core on two staggered icosahedral manifolds), 5.625 deg grid"
    nc.lead_definition = "lead_day k = daily mean (00/06/12/18 UTC) k days after the initial day"
    nc.createDimension("init", N)
    nc.createDimension("lead_day", ND)
    nc.createDimension("lat", len(lat))
    nc.createDimension("lon", len(lon))
    vi = nc.createVariable("init", "i4", ("init",))
    vi[:] = doy
    vi.units = "days since 2018-01-01 00:00:00"
    vi.long_name = "initial day (daily mean of 00/06/12/18 UTC)"
    vl = nc.createVariable("lead_day", "i4", ("lead_day",))
    vl[:] = np.arange(1, ND + 1)
    vl.units = "days"
    for nm, vals, u in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
        x = nc.createVariable(nm, "f4", (nm,))
        x[:] = vals
        x.units = u
    truths = {}
    for v, p in EXPORT:
        key = v if p is None else f"{v}{p}"
        f = np.asarray(F[:, :, chan(v, p)], dtype=np.float32)
        t = truth(v, p)
        truths[key] = t
        lo, hi = float(min(f.min(), t.min())), float(max(f.max(), t.max()))
        scale = (hi - lo) / 65000.0 or 1.0
        off = (hi + lo) / 2
        for suffix, arr, who in (("", f, f"{label} ensemble mean"), ("_era5", t, "ERA5")):
            x = nc.createVariable(key + suffix, "i2", ("init", "lead_day", "lat", "lon"))
            x.scale_factor, x.add_offset = np.float32(scale), np.float32(off)
            x[:] = np.round((arr - off) / scale).astype(np.int16)
            x.units = UNITS[v]
            x.long_name = f"{LONG[v]}{'' if p is None else f' at {p} hPa'}, {who}"
    nc.close()

    # 2. scores by lead day
    rows = []
    refs = {}
    for r in opt["ref"]:
        lab, rest = r.split("=")
        path, key = rest.rsplit(":", 1)
        refs[lab] = json.load(open(path))[key]["rmse_mean"]
    cref = json.load(open(opt["clim_ref"]))["6"] if "clim_ref" in opt else None
    per_ic = {}
    for v, p in SCORED:
        key = f"{v}{p}"
        f = np.asarray(F[:, :, chan(v, p)], dtype=np.float64)
        t = truths.get(key)
        t = truth(v, p).astype(np.float64) if t is None else t.astype(np.float64)
        cl = clim(v, p)
        for k in range(ND):
            c = np.stack([cl[(d + k + 1) % 365] for d in doy])
            e = f[:, k] - t[:, k]
            fa, ta = f[:, k] - c, t[:, k] - c
            rm = float(np.sqrt((e ** 2 * w2).mean()))
            acc = float((fa * ta * w2).sum() / np.sqrt((fa ** 2 * w2).sum() * (ta ** 2 * w2).sum()))
            rows.append({"variable": key, "lead_day": k + 1, "run": label, "rmse": float(f"{rm:.6g}"), "acc": round(acc, 4)})
            if key == "z500":
                per_ic.setdefault(k, np.sqrt((e ** 2 * w2).mean((1, 2))))
            for lab, rr in refs.items():
                if key in rr:
                    rows.append({"variable": key, "lead_day": k + 1, "run": lab, "rmse": rr[key][k], "acc": ""})
            if cref is not None and key in cref:
                rows.append({"variable": key, "lead_day": k + 1, "run": "climatology",
                             "rmse": cref[key]["clim_rmse"][k], "acc": ""})
                rows.append({"variable": key, "lead_day": k + 1, "run": "persistence",
                             "rmse": cref[key]["persistence_rmse"][k], "acc": ""})
    with open(os.path.join(outdir, f"{label}_scores_2018.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["variable", "lead_day", "run", "rmse", "acc"])
        wr.writeheader()
        wr.writerows(rows)

    # 3. maps of one date
    if "date" in opt:
        shown = [dates.index(d) for d in opt["date"].split(",")]
    else:
        e5 = per_ic[min(4, ND - 1)]
        shown = [int(np.argsort(e5)[len(e5) // 2])]
    for i in shown:
        maps(F[i, :, chan("z", 500)] / G0, truths["z500"][i] / G0, st, dates[i], label,
             os.path.join(outdir, f"{label}_z500_{dates[i]}.png"), [k for k in (1, 3, 5, 10) if k <= ND])
    json.dump({"dates_shown": [dates[i] for i in shown], "z500_rmse_ic": {k + 1: per_ic[k].round(2).tolist() for k in per_ic},
               "rows": rows}, open(os.path.join(outdir, f"{label}_scores_2018.json"), "w"))
    print("map dates", [dates[i] for i in shown])
    if "paired" in opt:
        score_chart(rows, json.load(open(opt["paired"])), label, list(refs)[0] if refs else None,
                    os.path.join(outdir, f"{label}_z500_scores.png"))
    for r in rows:
        if r["variable"] == "z500":
            print(r)


def maps(f, t, st, date, label, path, leads):
    """z500 (m) north of 20°N in a polar azimuthal-equidistant view: ERA5, forecast, forecast − ERA5."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm

    font = os.environ.get("NCORE_FONT", "/tmp/v6doc/NanumGothic.ttf")  # a Korean font for the labels
    if os.path.exists(font):
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    lat, lon, lsm = st["lat"], st["lon"], st["land_sea_mask"]
    sel = lat >= 17
    la = lat[sel]
    lo = np.concatenate([lon, lon[:1] + 360])
    cyc = lambda a: np.concatenate([a[..., sel, :], a[..., sel, :1]], -1)
    r = 90 - la[:, None]
    th = np.deg2rad(lo)[None]
    X, Y = r * np.sin(th), -r * np.cos(th)
    ink, ink2, grid = "#191919", "#666666", "#c2c2c2"
    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    div = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd", "#efefef",
                                                    "#fbd0cf", "#f59293", "#ec4647", "#a52a2b"])
    lo_, hi_ = np.percentile(t[[k - 1 for k in leads]][:, lat >= 17], [1, 99])
    zl = np.arange(np.floor(lo_ / 60) * 60, np.ceil(hi_ / 60) * 60 + 1, 60)
    el = np.arange(-300, 301, 50)
    nz, ne = BoundaryNorm(zl, seq.N, extend="both"), BoundaryNorm(el, div.N, extend="both")
    fig = plt.figure(figsize=(10.2, 3.2 * len(leads) + 0.9), facecolor="white")
    gs = fig.add_gridspec(len(leads) + 1, 3, height_ratios=[1] * len(leads) + [0.06], hspace=0.12, wspace=0.04)
    for row, k in enumerate(leads):
        T, Fk = cyc(t[k - 1]), cyc(f[k - 1])
        E = Fk - T
        cw = np.cos(np.deg2rad(lat))[:, None]
        rm = float(np.sqrt(((f[k - 1] - t[k - 1]) ** 2 * cw).sum() / (cw.sum() * len(lon))))
        for col, (A, cm, nm, lev) in enumerate(((T, seq, nz, zl), (Fk, seq, nz, zl), (E, div, ne, el))):
            a = fig.add_subplot(gs[row, col])
            m = a.contourf(X, Y, A, levels=lev, cmap=cm, norm=nm, extend="both")
            if col < 2:
                a.contour(X, Y, A, levels=zl[::2], colors="#ffffff", linewidths=0.6, alpha=0.8)
            a.contour(X, Y, cyc(lsm.astype(float)), levels=[0.5], colors=ink, linewidths=0.7)
            for rr in (20, 40, 60):
                a.add_patch(plt.Circle((0, 0), rr, fill=False, color=grid, lw=0.5, ls=(0, (2, 2))))
            if row == 0 and col == 0:
                for txt, (x, y, ha, va) in {"0°": (0, -73, "center", "top"), "90°E": (73, 0, "left", "center"),
                                            "180°": (0, 73, "center", "bottom"), "90°W": (-73, 0, "right", "center")}.items():
                    a.text(x, y, txt, ha=ha, va=va, color=ink2, fontsize=7.5)
            a.set_xlim(-74, 74)
            a.set_ylim(-74, 74)
            a.set_aspect("equal")
            a.axis("off")
            if row == 0:
                a.set_title(("ERA5", f"{label} 앙상블 평균", f"오차 ({label} − ERA5)")[col], color=ink, fontsize=11)
            if col == 0:
                a.text(-80, 0, f"{k}일", rotation=90, va="center", ha="center", color=ink, fontsize=11)
            if col == 2:
                a.text(74, -74, f"전구 RMSE\n{rm:.0f} m", ha="right", va="bottom", color=ink2, fontsize=8.5)
            if row == len(leads) - 1:
                cax = fig.add_subplot(gs[-1, col])
                pos = cax.get_position()
                cax.set_position([pos.x0 + pos.width * 0.1, pos.y0, pos.width * 0.8, pos.height])
                cb = fig.colorbar(m, cax=cax, orientation="horizontal", ticks=(zl[::4] if col < 2 else el[::2]))
                cb.set_label("z500 (m)" if col < 2 else "오차 (m)", color=ink2, fontsize=9)
                cb.ax.tick_params(labelsize=8, colors=ink2)
                cb.outline.set_visible(False)
    fig.suptitle(f"500 hPa 지위고도, 초기일 {date} (일평균), 북위 20° 이북, 흰 선 120 m 간격", color=ink, fontsize=12)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.94, bottom=0.05)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def score_chart(rows, paired, label, ref, path):
    """z500 ensemble-mean RMSE by lead day (runs and baselines), and the paired difference of the run against REF
    (ensemble-mean RMSE and centred CRPS, mean with the 95 % bootstrap interval, from scripts/compare_v6d.py)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = os.environ.get("NCORE_FONT", "/tmp/v6doc/NanumGothic.ttf")
    if os.path.exists(font):
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=font).get_name(), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, ink2, gridc, base = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    z = [r for r in rows if r["variable"] == "z500"]
    lead = sorted({r["lead_day"] for r in z})
    get = lambda run: [next(r["rmse"] for r in z if r["run"] == run and r["lead_day"] == k) for k in lead]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="white", gridspec_kw={"wspace": 0.42})
    series = [(label, "#257de0", "-", "o"), (ref, "#f47230", "-", "o"),
              ("climatology", ink2, (0, (4, 3)), None), ("persistence", ink2, (0, (1, 2)), None)]
    names = {"climatology": "기후값", "persistence": "지속 예보"}
    ends = []
    for run, c, ls, mk in series:
        if run is None or not any(r["run"] == run for r in z):
            continue
        y = get(run)
        a.plot(lead, y, color=c, lw=2, ls=ls, marker=mk, ms=5, mec="white", mew=1.2, label=names.get(run, run))
        ends.append([y[-1], names.get(run, run), c if mk else ink2])
    ends.sort()
    for j in range(1, len(ends)):  # keep the end labels apart
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 55)
    for y, t, c in ends:
        a.text(lead[-1] + 0.25, y, t, color=ink, fontsize=9, va="center")
    a.set_xlim(0.6, lead[-1] + 2.6)
    a.set_ylim(0, 1150)
    a.set_xticks(lead)
    a.set_xlabel("예보일", color=ink2)
    a.set_ylabel("z500 앙상블 평균 RMSE (m²/s²)", color=ink2)
    a.set_title("z500 오차, 2018년 48개 날짜", color=ink, fontsize=11, loc="left")
    a.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=ink2)
    dx = [(paired["mse_mean"], "앙상블 평균 RMSE", "#00b894", -0.15), (paired["crps_centred"], "CRPS (중심 보정)", "#6a4ce2", 0.15)]
    for vals, t, c, off in dx:
        m = [v[0] for v in vals]
        lo = [v[0] - v[1] for v in vals]
        hi = [v[2] - v[0] for v in vals]
        x = [k + off for k in lead]
        b.errorbar(x, m, yerr=[lo, hi], fmt="o", color=c, ms=5, mec="white", mew=1.2, elinewidth=2, capsize=0, label=t)
    b.axhline(0, color=base, lw=1)
    b.set_xticks(lead)
    b.set_xlim(0.4, lead[-1] + 0.6)
    b.set_xlabel("예보일", color=ink2)
    b.set_ylabel(f"{label} − {ref} (m²/s²)", color=ink2)
    b.set_title(f"짝지은 차이와 95 % 구간 (음수 = {label}가 나음)", color=ink, fontsize=11, loc="left")
    b.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=ink2)
    for ax in (a, b):
        ax.grid(axis="y", color=gridc, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(base)
        ax.tick_params(colors=ink2, labelsize=8.5)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.13)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
