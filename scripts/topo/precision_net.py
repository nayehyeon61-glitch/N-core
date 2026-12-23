"""A first network of the first panel (design.md §65.29): the PRECISION of the fine grid inferred from the coarse state.

    fit        a small convolutional network (three 3×3 layers, periodic in longitude) reads the daily-mean state on
               the 5.625° grid (u, v, T, q, z at 250, 500, 700, 850 hPa, the surface pressure, the latitude and the
               place's own mean) and gives the logarithm of the sub-grid variance of the 1.5° fields in every coarse
               cell (T 850, T 500, wind 250/500/850, q 700, ω 500). Fitted on the odd months of the year (November
               held out to stop), scored on the even ones against the place alone and the place + gradient model of
               ``subgrid_highres.py infer``. Keeps its predictions of the even months
    amplitude  the local energy of the law's one-day residual against the precision the network infers for the day
               the forecast starts from, the gradient model's and the true one, inside the even months alone (the
               network never saw them): fit on months 2, 6, 10, score on 4, 8, 12

    heat       the HEATING of the fine grid inferred from the coarse state: the same kind of network reads the daily
               mean the one-day forecast starts from (u, v, T, q, z and the relative humidity at 250 … 925 hPa, the
               surface pressure, the 2 m temperature, land, height, latitude, season and the place's own climate of
               the heating) and gives the anomaly of the window's latent and sensible heating (box means of the
               1.5° data, W/m²) with a spread of its own for each. Fitted on ``--train`` years (one 10-day block in
               six held out to stop), scored on ``--year`` against the climate alone and against yesterday's
               anomaly kept. Keeps the climate of the training years, the network and its heating of ``--predict``

Needs ``subgrid_highres.py prep`` (the moments of the year) and, for ``amplitude``, a residual collection; ``heat``
needs ``subgrid_highres.py heatfields`` of every year it reads.

    python scripts/topo/precision_net.py fit --year 2017
    python scripts/topo/precision_net.py heat --train 2015 2016 --year 2017 --predict 2017 2018 2019
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NAMES = ("T 850", "T 500", "wind 250", "wind 500", "wind 850", "q 700", "omega 500")
INFER_KEY = {"T 850": "tt850", "T 500": "tt500", "wind 250": "ke250", "wind 500": "ke500", "wind 850": "ke850",
             "q 700": "qq700", "omega 500": "ww500"}


class Net(torch.nn.Module):
    def __init__(self, cin: int, cout: int, width: int = 48):
        super().__init__()
        self.c = torch.nn.ModuleList([torch.nn.Conv2d(cin, width, 3), torch.nn.Conv2d(width, width, 3),
                                      torch.nn.Conv2d(width, width, 3)])
        self.o = torch.nn.Conv2d(width, cout, 1)

    @staticmethod
    def pad(x):  # periodic in longitude, the edge rows repeated in latitude
        x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
        return torch.cat([x[..., :1, :], x, x[..., -1:, :]], -2)

    def forward(self, x):
        for c in self.c:
            x = torch.nn.functional.gelu(c(self.pad(x)))
        return self.o(x)


def true_variances(z, days, key="day"):
    lev = list(z["levels"])
    k = {p: lev.index(p) for p in (250, 500, 700, 850)}
    ke = lambda p: 0.5 * (z[f"{key}_uu"][days, k[p]].astype(np.float64) + z[f"{key}_vv"][days, k[p]])  # noqa: E731
    return {"T 850": z[f"{key}_tt"][days, k[850]], "T 500": z[f"{key}_tt"][days, k[500]], "wind 250": ke(250),
            "wind 500": ke(500), "wind 850": ke(850), "q 700": z[f"{key}_qq"][days, k[700]],
            "omega 500": z[f"{key}_ww"][days, k[500]]}


def fit(a):
    torch.manual_seed(a.seed)
    z = np.load(os.path.join(a.out, f"moments_{a.year}.npz"))
    lev, lat = list(z["levels"]), np.deg2rad(z["lat"].astype(float))
    months = np.array([int(str(d)[5:7]) for d in z["dates"]])
    k = {p: lev.index(p) for p in (250, 500, 700, 850)}
    every = np.arange(len(months))
    Y = np.stack([np.log(np.maximum(np.asarray(v, np.float64), 1e-30)) for v in true_variances(z, every).values()], 1)
    sp = z["mean_sp"].astype(float)
    ok = np.stack([sp.mean(0) > 100.0 * p + 2000.0 for p in (850, 500, 250, 500, 850, 700, 500)], 0)  # above ground
    X = np.stack([z[f"mean_{v}"][:, k[p]].astype(np.float64) for v in "uvtqz" for p in (250, 500, 700, 850)], 1)
    shape = (len(sp), 1, len(lat), sp.shape[-1])
    X = np.concatenate([X, (sp / 1e5)[:, None], np.broadcast_to(np.sin(lat)[None, None, :, None], shape),
                        np.broadcast_to(np.cos(lat)[None, None, :, None], shape)], 1)
    train = months % 2 == 1
    val = months == 11
    fit_days, test = train & ~val, ~train
    place = Y[train].mean(0, keepdims=True)  # the place's mean of ln variance over the training days
    X = np.concatenate([X, np.broadcast_to(place, Y.shape)], 1)
    mu, sd = X[fit_days].mean((0, 2, 3), keepdims=True), X[fit_days].std((0, 2, 3), keepdims=True) + 1e-12
    Xn = torch.as_tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.as_tensor(Y - place, dtype=torch.float32)  # the network gives the departure from the place
    w = torch.as_tensor(np.cos(lat)[None, None, :, None] * ok[None], dtype=torch.float32)
    net = Net(Xn.shape[1], Yt.shape[1], a.width)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
    fi, vi, ti = (torch.as_tensor(np.where(m)[0]) for m in (fit_days, val, test))
    loss_of = lambda i: ((net(Xn[i]) - Yt[i]) ** 2 * w).sum() / (w.sum() * len(i))  # noqa: E731
    best, state, t0 = 1e9, None, time.time()
    for ep in range(a.epochs):
        net.train()
        perm = fi[torch.randperm(len(fi))]
        for j in range(0, len(perm), 16):
            opt.zero_grad()
            loss_of(perm[j:j + 16]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lv = float(loss_of(vi))
        if lv < best:
            best, state = lv, {n: v.clone() for n, v in net.state_dict().items()}
        if ep % 10 == 9:
            print(f"epoch {ep + 1}: held-out {lv:.4f}, best {best:.4f} ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        P = net(Xn[ti]).numpy() + place
    inf = json.load(open(os.path.join(a.out, f"infer_{a.year}.json")))
    out = {}
    for j, n in enumerate(NAMES):
        ww = np.cos(lat)[None, :, None] * ok[j][None] + 0 * Y[test][:, j]
        yt = Y[test][:, j]
        m = (ww * yt).sum() / ww.sum()
        r2 = lambda p: float(1 - (ww * (yt - p) ** 2).sum() / (ww * (yt - m) ** 2).sum())  # noqa: E731
        out[n] = {"network": r2(P[:, j]), "place": r2(place[0, j]), "place + gradient (infer)": inf[INFER_KEY[n]]["r2log_place+grad_day"]}
        print(f"{n:10s} place {out[n]['place']:.3f}  place + gradient model {out[n]['place + gradient (infer)']:.3f}  "
              f"network {out[n]['network']:.3f}")
    json.dump(out, open(os.path.join(a.out, "precision_net_try.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, f"precision_net_pred_{a.year}.npz"), ln_variance=P.astype(np.float32),
             days=np.where(test)[0], names=np.array(NAMES))
    torch.save({"state": state, "mu": mu, "sd": sd, "place": place, "names": NAMES}, os.path.join(a.out, "precision_net.pt"))


def amplitude(a):
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import residual_memory as rm
    import subgrid_highres as sh

    z = np.load(os.path.join(a.out, f"moments_{a.year}.npz"))
    col = np.load(os.path.join(ROOT, a.collection, "residual.npz"), allow_pickle=True)
    pr = np.load(os.path.join(a.out, f"precision_net_pred_{a.year}.npz"))
    pred = pr["ln_variance"].astype(float)  # [the even months' days, 7, lat, lon]: ln variance of that day
    row_of = {int(d): i for i, d in enumerate(pr["days"])}
    months_all = np.array([int(str(d)[5:7]) for d in z["dates"]])
    day_index = {str(d): i for i, d in enumerate(z["dates"])}
    keep = [i for i, d in enumerate(col["dates"]) if str(d) in day_index and (day_index[str(d)] - 1) in row_of]
    start = np.array([day_index[str(col["dates"][i])] for i in keep]) - 1  # the day the forecast starts from
    fit_days = torch.as_tensor(np.isin(months_all[start], (2, 6, 10)))
    tst = ~fit_days
    fc, pi, _ = rm.world(argparse.Namespace(world=os.path.join(ROOT, a.world), data=a.coarse))
    mesh = fc.models["w"].core.ops.mesh
    lat_v, lon_v = np.rad2deg(np.asarray(mesh.lat, float)), np.rad2deg(np.asarray(mesh.lon, float)) % 360.0
    lat_c, lon_c = z["lat"].astype(float), z["lon"].astype(float)
    inv = torch.as_tensor(col["inv"]).double()
    fwd, deg = torch.linalg.pinv(inv), torch.as_tensor(col["deg"])
    low = (deg <= a.smooth).double()

    def log_field(x):
        x = ((torch.as_tensor(x).double() @ fwd) * low) @ inv
        return torch.log(x.clamp_min(0.05 * float(x.mean())))

    cells = lambda x: sh.to_cells(np.asarray(x, float), lat_c, lon_c, lat_v, lon_v)  # noqa: E731
    lev = list(z["levels"])
    k = {p: lev.index(p) for p in (250, 500, 700, 850)}
    gm = lambda v, p: sh.gradient_model(z[f"mean_{v}"][start, k[p]].astype(float), z[f"mean_{v}"][start, k[p]].astype(float))  # noqa: E731
    sets = {"given (gradient model)": {"T 850": gm("t", 850), "T 500": gm("t", 500), "wind 250": gm("u", 250) + gm("v", 250),
                                       "wind 500": gm("u", 500) + gm("v", 500), "wind 850": gm("u", 850) + gm("v", 850),
                                       "q 700": gm("q", 700)},
            "network": {n: np.exp(pred[[row_of[int(s)] for s in start], j]) for j, n in enumerate(NAMES)},
            "start day's true": true_variances(z, start)}
    sets = {s: {n: log_field(cells(x)) for n, x in d.items()} for s, d in sets.items()}
    y = torch.as_tensor(col["y"][keep]).double()

    def share(X, t):
        Xt = torch.stack([torch.ones_like(t[fit_days]), *[c[fit_days] for c in X]], -1).flatten(0, 1)
        Xe = torch.stack([torch.ones_like(t[tst]), *[c[tst] for c in X]], -1).flatten(0, 1)
        c = torch.linalg.lstsq(Xt, t[fit_days].flatten()[:, None]).solution[:, 0]
        te = t[tst].flatten()
        return float(1 - ((te - Xe @ c) ** 2).sum() / ((te - te.mean()) ** 2).sum())

    def corr(x, yy):
        x, yy = x - x.mean(), yy - yy.mean()
        return float((x * yy).sum() / torch.sqrt((x * x).sum() * (yy * yy).sum()))

    out = {}
    print(f"days {len(keep)} (fit {int(fit_days.sum())}, score {int(tst.sum())})")
    for bname, (lo, hi) in {"n6-12": (6, 12), "n13-30": (13, 30)}.items():
        yb = (y * ((deg >= lo) & (deg <= hi)).double()) @ inv
        yb = yb / yb.pow(2).mean((0, 2), keepdim=True).sqrt()
        for f, rr in pi.rows.items():
            ix = torch.arange(pi.P)[rr]
            if len(ix) == 1:
                continue
            for g, gi in zip(("top", "mid", "low"), torch.tensor_split(ix, 3)):
                e = log_field(yb[:, gi].pow(2).mean(1))
                place = e[fit_days].mean(0, keepdim=True).expand_as(e)
                an = lambda x: x - x.mean(0, keepdim=True)  # noqa: E731
                row = {"place": share([place], e)}
                for s, d in sets.items():
                    row[s] = share([place, *d.values()], e)
                    row[s + " corr"] = max((corr(an(e), an(x)) for x in d.values()), key=abs)
                out[f"{f} {g} {bname}"] = row
                print(f"{f} {g} {bname}: place {row['place']:.3f} | "
                      + " | ".join(f"{s} {row[s]:.3f} (r {row[s + ' corr']:+.2f})" for s in sets), flush=True)
    json.dump(out, open(os.path.join(a.out, f"amplitude_net_{a.year}.json"), "w"), indent=1)


HEAT_LEVELS = (250, 500, 700, 850, 925)
HEAT = ("latent", "sensible")


def heat_channels(state, static, doy, clim):
    """The network's channels [days, C, lat, lon] of a coarse daily state: ``state`` {u, v, t, q, z [days, levels,
    lat, lon], sp, t2m [days, lat, lon]} on the store's levels, ``doy`` the day of the year of every row (0 = 1
    January), ``clim`` the climate of the two heatings on those days [days, 2, lat, lon] (W/m²)."""
    lev = [int(x) for x in static["levels"]]
    k = [lev.index(p) for p in HEAT_LEVELS]
    f = {v: np.asarray(state[v][:, k], np.float32) for v in ("u", "v", "t", "q", "z")}
    p = 100.0 * np.asarray(HEAT_LEVELS, np.float32)[None, :, None, None]
    es = 611.2 * np.exp(17.67 * (f["t"] - 273.15) / (f["t"] - 29.65))
    rh = f["q"] / (0.622 * es / np.maximum(p - 0.378 * es, 1.0))
    n, lat = len(doy), np.deg2rad(np.asarray(static["lat"], np.float32))
    shape = (n, 1, len(lat), f["u"].shape[-1])
    ang = 2 * np.pi * np.asarray(doy, np.float32) / 365.25
    flat = [np.asarray(state["sp"], np.float32)[:, None] / 1e5, np.asarray(state["t2m"], np.float32)[:, None],
            np.broadcast_to(np.asarray(static["land_sea_mask"], np.float32)[None, None], shape),
            np.broadcast_to(np.asarray(static["geopotential_at_surface"], np.float32)[None, None] / 9.81e3, shape),
            np.broadcast_to(np.sin(lat)[None, None, :, None], shape), np.broadcast_to(np.cos(lat)[None, None, :, None], shape),
            np.broadcast_to(np.cos(ang)[:, None, None, None], shape), np.broadcast_to(np.sin(ang)[:, None, None, None], shape)]
    return np.concatenate([*f.values(), rh, *flat, np.asarray(clim, np.float32)], 1)


def heat(a):
    sys.path.insert(0, os.path.join(ROOT, "scripts", "topo"))
    import subgrid_highres as sh

    torch.manual_seed(a.seed)
    static = np.load(os.path.join(a.coarse, "static.npz"))
    lat = np.deg2rad(static["lat"].astype(float))
    years = sorted({*a.train, a.year, *a.predict})
    H = {y: np.load(os.path.join(a.out, f"heating_{y}.npz")) for y in years}
    target = {y: np.stack([H[y][k].astype(np.float64) for k in HEAT], 1) for y in years}  # [days, 2, lat, lon], day 0 NaN
    doys = np.concatenate([np.arange(len(target[y])) for y in a.train])
    coef = sh.seasonal_fit(np.concatenate([target[y] for y in a.train]), doys)  # [3, 2, lat, lon]: the training years
    np.savez(os.path.join(a.out, "heating_clim.npz"), latent=coef[:, 0], sensible=coef[:, 1], years=np.array(a.train))

    def samples(y):
        """Start state of day i − 1 → the anomaly of the window that ends in day i, i = 1 … days − 1."""
        days = len(target[y])
        clim = sh.seasonal_eval(coef, np.arange(days))
        state = {v: np.load(os.path.join(a.coarse, str(y), f"{v}.npy"), mmap_mode="r") for v in ("u", "v", "t", "q", "z", "sp", "t2m")}
        assert len(state["sp"]) == days, f"{y}: the coarse store and the heating differ in length"
        X = heat_channels({v: x[:days - 1] for v, x in state.items()}, static, np.arange(days - 1), clim[1:])
        return X, (target[y] - clim)[1:]

    XY = {y: samples(y) for y in years}
    X = np.concatenate([XY[y][0] for y in a.train])
    Y = np.concatenate([XY[y][1] for y in a.train])
    block = np.concatenate([(np.arange(len(XY[y][0])) // 10) % 6 == 5 for y in a.train])  # held out to stop
    mu, sd = X[~block].mean((0, 2, 3), keepdims=True), X[~block].std((0, 2, 3), keepdims=True) + 1e-12
    w_np = np.cos(lat)[None, None, :, None] + 0 * Y[:1]
    scale = np.sqrt((w_np * Y[~block] ** 2).sum((0, 2, 3), keepdims=True) / (w_np.sum((0, 2, 3), keepdims=True) * (~block).sum()))
    norm = lambda x: torch.as_tensor((x - mu) / sd, dtype=torch.float32)  # noqa: E731
    Xn, Yn = norm(X), torch.as_tensor(Y / scale, dtype=torch.float32)
    w = torch.as_tensor(w_np / w_np.sum(), dtype=torch.float32)
    net = Net(Xn.shape[1], 4, a.width)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    fi, vi = torch.as_tensor(np.where(~block)[0]), torch.as_tensor(np.where(block)[0])

    def losses(i):
        o = net(Xn[i])
        m, lv = o[:, :2], o[:, 2:].clamp(-8, 8)
        err2 = (m - Yn[i]) ** 2
        nll = 0.5 * (lv + err2.detach() / torch.exp(lv))  # the spread is fitted around the mean, not the mean by it
        return (err2 * w).sum() / len(i), (nll * w).sum() / len(i)

    best, state, t0 = 1e9, None, time.time()
    for ep in range(a.epochs):
        net.train()
        perm = fi[torch.randperm(len(fi))]
        for j in range(0, len(perm), 16):
            opt.zero_grad()
            mse, nll = losses(perm[j:j + 16])
            (mse + 0.5 * nll).backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            mv, nv = (float(x) for x in losses(vi))
        if mv + 0.5 * nv < best:
            best, state = mv + 0.5 * nv, {n: v.clone() for n, v in net.state_dict().items()}
        if ep % 5 == 4:
            print(f"epoch {ep + 1}: held-out error² {mv:.4f} (1 = the climate alone), nll {nv:.4f} ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict(state)
    net.eval()
    torch.save({"state": state, "mu": mu, "sd": sd, "scale": scale, "clim": coef, "levels": HEAT_LEVELS, "width": a.width,
                "train": a.train}, os.path.join(a.out, "heating_net.pt"))

    def predict(y):
        with torch.no_grad():
            o = torch.cat([net(norm(XY[y][0][j:j + 64])) for j in range(0, len(XY[y][0]), 64)]).double().numpy()
        return o[:, :2] * scale, np.exp(0.5 * np.clip(o[:, 2:], -8, 8)) * scale  # mean and spread, W/m²

    belts = {"globe": np.ones_like(lat), "tropics": (np.abs(np.rad2deg(lat)) < 20).astype(float),
             "extratropics": (np.abs(np.rad2deg(lat)) >= 20).astype(float)}
    m, s = predict(a.year)
    yt = XY[a.year][1]
    out = {"train": a.train, "year": a.year, "days": len(yt), "channels": int(Xn.shape[1]), "scale_wm2": scale.ravel().tolist()}
    kept = "yesterday's anomaly kept"
    for j, n in enumerate(HEAT):
        for b, on in belts.items():
            ww = (np.cos(lat) * on)[None, :, None] + 0 * yt[:, j]
            ss = lambda e: float((ww[:len(e)] * e ** 2).sum())  # noqa: E731
            row = {"network": 1 - ss(yt[:, j] - m[:, j]) / ss(yt[:, j]),
                   kept: 1 - ss(yt[1:, j] - yt[:-1, j]) / ss(yt[1:, j]),
                   "rms anomaly (W/m²)": float(np.sqrt(ss(yt[:, j]) / ww.sum())),
                   "rms error (W/m²)": float(np.sqrt(ss(yt[:, j] - m[:, j]) / ww.sum())),
                   "corr": float((ww * yt[:, j] * m[:, j]).sum() / np.sqrt(ss(yt[:, j]) * ss(m[:, j]))),
                   "size (network / true)": float(np.sqrt(ss(m[:, j]) / ss(yt[:, j])))}
            out[f"{n} {b}"] = row
            print(f"{n:9s} {b:13s} explained {row['network']:.3f} (yesterday's kept {row[kept]:+.3f})  "
                  f"corr {row['corr']:.3f}  size {row['size (network / true)']:.2f}  rms {row['rms anomaly (W/m²)']:.1f} → error {row['rms error (W/m²)']:.1f} W/m²")
        # does the spread the network gives tell the size of its own error? five bins of equal count
        e, sg = np.abs(yt[:, j] - m[:, j]).ravel(), s[:, j].ravel()
        edges = np.quantile(sg, np.linspace(0, 1, 6))
        rel = [(float(sg[(sg >= lo) & (sg <= hi)].mean()), float(np.sqrt((e[(sg >= lo) & (sg <= hi)] ** 2).mean())))
               for lo, hi in zip(edges[:-1], edges[1:])]
        out[f"{n} spread given → rms error"] = rel
        print(f"{n:9s} spread given → rms error (W/m²): " + "  ".join(f"{x:.0f} → {y:.0f}" for x, y in rel))
    json.dump(out, open(os.path.join(a.out, f"heating_net_{a.year}.json"), "w"), indent=1)
    for y in a.predict:
        m, s = predict(y)
        full = lambda x: np.concatenate([np.full((1, *x.shape[1:]), np.nan), x]).astype(np.float32)  # noqa: E731
        np.savez(os.path.join(a.out, f"heating_net_pred_{y}.npz"), latent=full(m[:, 0]), sensible=full(m[:, 1]),
                 sd_latent=full(s[:, 0]), sd_sensible=full(s[:, 1]), lat=static["lat"].astype(float), lon=static["lon"].astype(float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fit", "amplitude", "heat"])
    ap.add_argument("--train", type=int, nargs="+", default=[2015, 2016], help="heat: the years the network is fitted on")
    ap.add_argument("--predict", type=int, nargs="+", default=[2017], help="heat: the years whose heating is kept")
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "topo", "subgrid"))
    ap.add_argument("--coarse", default=os.path.join(ROOT, "data", "era5_5p625_daily"))
    ap.add_argument("--collection", default="runs/topo/memory_all")
    ap.add_argument("--world", default="runs/topo/subgrid/world.arg")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smooth", type=int, default=10)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", "1")))
    {"fit": fit, "amplitude": amplitude, "heat": heat}[a.mode](a)


if __name__ == "__main__":
    main()
