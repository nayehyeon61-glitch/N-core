"""Per-layer feed, kick and wind of the dual Itô exchange (core6dx4) on a few dates (design.md §42).

    DAYS=3 EXKW='{"stability": "local", "release_profile": "mass"}' OUT=diag.json \
        python scripts/kick_diag.py 2018-01-08,2018-04-16

EXKW overrides keys of the world's ``energy_exchange``. Per layer: the ε_K and ε_A booked to the reservoir (W/m²,
members and days averaged), the mass-weighted rms of the kick per step, the kinetic energy it adds (W/m²); per day
the largest kick and wind of each layer; where the lowest layer's ε_A comes from (latitude bands, the cells that
make half of it)."""
import json, os, sys, time, torch, numpy as np
from ncore.forecast import Forecaster, core_v6d
torch.set_num_threads(4)
dates = sys.argv[1].split(",")
days = int(os.environ.get("DAYS", "3"))
kw = core_v6d(4)
ovr = json.loads(os.environ.get("EXKW", "{}"))
kw["energy_exchange"].update(ovr)
fc = Forecaster("data/era5_5p625_daily", {"w": "core:" + json.dumps(kw)})
m = fc.models["w"]; core = m.core; ex = m.exchange; d = core.dual
xv = np.asarray(d.x); latv = np.degrees(np.arcsin(xv[:, 2] / np.linalg.norm(xv, axis=1)))
lsm_v = None
zs = (core.orography / 9.81).numpy()
L = core.sigma.numel(); M = 4
res = {}
for date in dates:
    x0, t0 = fc.initial_state([date])
    fc.pi_warm_start(x0, t0, members=M, random_force=True)
    xm = {k: v.repeat_interleave(M, 0) for k, v in x0.items()}; tm = t0.repeat_interleave(M, 0)
    ex.reset(); ex.generator = torch.Generator().manual_seed(1); m.pi.generator = torch.Generator().manual_seed(8)
    acc = {"fk": torch.zeros(L, dtype=torch.float64), "fa": torch.zeros(L, dtype=torch.float64),
           "fa_map": torch.zeros(core.area_cell.numel(), dtype=torch.float64),
           "kmax": torch.zeros(L), "krms2": torch.zeros(L, dtype=torch.float64), "nrel": 0,
           "dK": torch.zeros(L, dtype=torch.float64), "umax": torch.zeros(L)}
    of, orl = ex.feed.__func__, ex.release.__func__
    def feed(c, s, dt, _of=of):
        if c.nu > 0:
            ek, ea = ex.dissipation(c, s)
            dm = ex._dm(c, s)
            acc["fk"] += (dm * (ex.c_visc * ek * dt).double()).sum(-1).sum(0)
            fa = dm * (ex.c_ape * ea * ex.terrain * dt).double()
            acc["fa"] += fa.sum(-1).sum(0)
            acc["fa_map"] += fa[:, -1].sum(0)
        return _of(ex, c, s, dt)
    def release(c, s, dt, _or=orl):
        out = _or(ex, c, s, dt)
        du = (out.u - s.u)
        me = (ex._mpa_edge(c, s) * c.area_edge).double()
        acc["kmax"] = torch.maximum(acc["kmax"], torch.nan_to_num(du).abs().amax((0, 2)))
        acc["krms2"] += ((me * du.double() ** 2).sum(-1) / me.sum(-1)).mean(0)
        acc["dK"] += (me * (2 * s.u.double() * du.double() + du.double() ** 2)).sum(-1).sum(0)
        acc["umax"] = torch.maximum(acc["umax"], torch.nan_to_num(out.u).abs().amax((0, 2)))
        acc["nrel"] += 1
        return out
    ex.feed = feed; ex.release = release
    x = xm; t_b = time.time(); daily = []
    for day in range(1, days + 1):
        y = m(x, {"time": tm + (day - 1) * 86400, "cosz_offsets_h": fc.cosz}); x = y
        s = m._last[1]
        daily.append({"day": day, "finite": [bool(torch.isfinite(s.u[b]).all()) for b in range(M)],
                      "umax": np.round(acc["umax"].numpy(), 1).tolist(), "kmax": np.round(acc["kmax"].numpy(), 1).tolist()})
        acc["umax"].zero_(); acc["kmax"].zero_()
    del ex.feed, ex.release
    area = 5.10064e14; secs = days * 86400 * M
    r = {"fed_visc_wm2": (acc["fk"] / area / secs).numpy().round(4).tolist(),
         "fed_ape_wm2": (acc["fa"] / area / secs).numpy().round(4).tolist(),
         "kick_rms_ms": np.sqrt(acc["krms2"].numpy() / acc["nrel"]).round(2).tolist(),
         "realised_wm2": (acc["dK"] / area / secs).numpy().round(4).tolist(),
         "daily": daily, "seconds": round(time.time() - t_b)}
    fm = acc["fa_map"].numpy(); tot = fm.sum()
    band = {f"{a}-{b}": float(fm[(latv >= a) & (latv < b)].sum() / tot) for a, b in ((-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90))}
    hi = np.argsort(fm)[::-1]; cum = np.cumsum(fm[hi]) / tot
    r["lowest_ape_by_lat"] = {k: round(v, 3) for k, v in band.items()}
    r["lowest_ape_top_cells_for_half"] = int(np.searchsorted(cum, 0.5) + 1)
    r["lowest_ape_top10"] = [(round(float(latv[i]), 1), round(float(np.degrees(np.arctan2(xv[i, 1], xv[i, 0]))), 1), round(float(zs[i])), round(float(fm[i] / tot), 3)) for i in hi[:10]]
    res[date] = r
    print(date, json.dumps({k: v for k, v in r.items() if k != "daily"}))
    for dd in daily: print("  ", dd)
json.dump(res, open(os.environ.get("OUT", "/tmp/kick/diag.json"), "w"), indent=1)
