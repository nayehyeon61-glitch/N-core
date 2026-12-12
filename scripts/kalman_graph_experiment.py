"""Kalman graph over possible worlds of the Riemannian core, with the manifold dW spreading them (design.md §12).

    python -I scripts/kalman_graph_experiment.py --data data/era5_5p625_daily \
        --checkpoint runs/daily_v3b/checkpoint.pt --fit-year 2014 --test-year 2018 --out runs/kalman_graph

Worlds (all one-day steps from daily-mean states, as in KAI):
    hybrid    the deterministic hybrid (core + learned physics; saturation adjustment, input clip)
    core      the pure Riemannian σ core with slow-manifold initialisation
    dw        the mean of M members of the stochastic hybrid dS = [Dyn + Phys] dt + Σ dW: Q-Wiener on the mesh,
              Euler–Maruyama after every sub-step (ncore.stochastic); every member has its own noise
    clim      day-of-year climatology of the training years

Stages, each cached in --out:
    calibrate  Σ = a · tscale: a from a grid, by the Gaussian likelihood of the fit-year truth under the members at
               days 1-3 (``member_nll``): the truth should look like one more member
    worlds     free runs of every world on the fit- and test-year ICs (same ICs as scripts/evaluate.py)
    blend      error covariance of the worlds on the fit year per lead × V level × channel → BLUE weights → test
    cover      the worlds exchange messages every day (the Kalman graph's analysis):
                   y = BLUE of the worlds,  x^k ← w^k + g (y − w^k)  for hybrid, core and every dW member
               then go on; the dW members are spread again by their noise the next day. g is chosen on the fit
               year, and the weights are refitted on the fit year's cover run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.assimilation import WorldLevels, blend, blue_weights, error_covariance, member_nll  # noqa: E402
from ncore.assimilation.world_manifold import (energy_metric, expand_group_weights, group_covariance,  # noqa: E402
                                               spd_smooth_leads)
from ncore.data.era5 import ERA5Pairs  # noqa: E402
from ncore.hybrid import ManifoldPhysics  # noqa: E402
from ncore.model.riemann_gcm import RiemannianGCM  # noqa: E402

VARS = ("u", "v", "t", "z", "q")
HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("t", 500), ("z", 850)]


def to_arr(x: dict) -> torch.Tensor:
    """dict of [B, L, H, W] (+ sp [B, H, W]) → [B, C, H, W], C = 5 L + 1."""
    return torch.cat([x[v] for v in VARS] + [x["sp"][:, None]], 1)


def from_arr(a: torch.Tensor, L: int) -> dict:
    out = {v: a[:, i * L:(i + 1) * L] for i, v in enumerate(VARS)}
    out["sp"] = a[:, 5 * L]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--fit-year", type=int, default=2014)
    ap.add_argument("--test-year", type=int, default=2018)
    ap.add_argument("--clim-years", type=int, nargs="+", default=[2015, 2016, 2017])
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--amp", type=float, default=None, help="dW amplitude a (skip the calibration)")
    ap.add_argument("--amp-grid", type=float, nargs="+", default=[0.02, 0.06, 0.18])
    ap.add_argument("--calib-ics", type=int, default=16)
    ap.add_argument("--noise-sets", nargs="+", default=["zeta", "zeta,div,temp,q,surface"],
                    help="noise sub-bundles to calibrate (comma separated fields); 'zeta' = hypoelliptic noise")
    ap.add_argument("--input-clip", type=float, default=0.0, help="clamp of the physics inputs (0: none)")
    ap.add_argument("--vnet", type=int, default=3, help="spherical-harmonic levels of the V (T10, T5, T2)")
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--metric", choices=["flat", "energy-level", "energy-column"], default="flat",
                    help="how the worlds are averaged: per channel, or the Fréchet mean in the energy metric "
                         "(ncore.assimilation.world_manifold)")
    ap.add_argument("--spd-smooth", action="store_true", help="smooth P along the leads on SPD(K)")
    ap.add_argument("--gains", type=float, nargs="*", default=[0.3, 0.7], help="cover gains g to try (empty: none)")
    ap.add_argument("--gain-ics", type=int, default=16, help="fit-year ICs for choosing g")
    ap.add_argument("--gain-days", type=int, default=5)
    ap.add_argument("--cover-fit-ics", type=int, default=24, help="fit-year ICs for refitting the cover's weights")
    ap.add_argument("--force-cover", action="store_true",
                    help="run the cover with the best non-zero gain even when the fit year prefers the blend")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="runs/kalman_graph")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    assert meta.get("step_hours") == 24.0, "the Kalman graph experiment runs on daily steps"
    fit = ERA5Pairs(a.data, [a.fit_year], horizon=a.days, extra=("sp",))
    test = ERA5Pairs(a.data, [a.test_year], horizon=a.days, extra=("sp",))
    lev = list(test.levels)
    L = len(lev)
    lat, lon, orog = test.lat, test.lon, test.orog
    w = torch.tensor(np.cos(np.deg2rad(lat)), dtype=torch.float32)[:, None]
    w = w / w.mean()
    levels = WorldLevels(torch.tensor(np.sin(np.deg2rad(lat))), torch.tensor(np.cos(np.deg2rad(lat))), a.vnet)
    cosz = tuple(float(h) for h in range(0, 24, 6))
    q_max = np.max([np.load(os.path.join(a.data, str(y), "q.npy"), mmap_mode="r").max(axis=(0, 2, 3))
                    for y in a.clim_years], axis=0)
    statics = np.stack([(orog - orog.mean()) / orog.std(), test.lsm])

    def hybrid(noise_fields=None):
        phys = ManifoldPhysics(L, hidden=meta["hidden"], input_clip=meta.get("input_clip") or a.input_clip or None)
        m = RiemannianGCM(lev, lat, lon, step_hours=24.0, n_substeps=meta["substeps"], t_ref=np.array(meta["t_ref"]),
                          physics=phys, vertical="sigma", orography=orog, initialization=meta["initialization"],
                          vertical_scheme=meta["vertical_scheme"], saturation_adjustment=True, q_max=q_max,
                          stochastic=noise_fields is not None, noise_fields=noise_fields)
        phys.set_statics(m.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        return m.eval()

    core = RiemannianGCM(lev, lat, lon, step_hours=24.0, n_substeps=meta["substeps"], vertical="sigma", orography=orog,
                         initialization="nnmi", vertical_scheme="sb81",
                         t_ref=np.load(os.path.join(a.data, str(a.clim_years[0]), "t.npy"),
                                       mmap_mode="r")[::40].mean(axis=(0, 2, 3))).eval()
    det = hybrid()
    stos = {}

    def stochastic(fields: str):
        if fields not in stos:
            stos[fields] = hybrid(tuple(fields.split(",")))
        return stos[fields]

    sto = stochastic(a.noise_sets[0])

    # day-of-year climatology of the training years, ±15-day running mean (as scripts/evaluate.py)
    cds = ERA5Pairs(a.data, a.clim_years, horizon=0, extra=("sp",))
    clim = []
    for v in (*VARS, "sp"):
        m = np.mean([np.asarray(cds.arrays[y][v][:365], dtype=np.float64) for y in a.clim_years], 0)
        pad = np.concatenate([m[-15:], m, m[:15]])
        cs = np.cumsum(pad, 0)
        sm = (cs[30:] - np.concatenate([np.zeros_like(cs[:1]), cs[:-31]])) / 31
        clim.append(torch.tensor(sm[:365], dtype=torch.float32).reshape(365, -1, *sm.shape[-2:]))
    clim = torch.cat(clim, 1)  # [365, C, H, W]

    def clim_at(ds, times):
        t0 = ds.time_of(0)
        return clim[[min(int((float(t) - t0) // 86400) % 365, 364) for t in times]]

    def set_amp(amp):
        for p in sto.noise.log_amp.values():  # noqa: F821 (the stochastic world in use)
            p.data.fill_(math.log(amp))

    def run(ds, ics, days, n_members, amp, gain=None, S=None, seed=0, tag="", models=True, keep_members=False):
        """Free (gain None) or covered runs. Returns {world: [N, D, C, H, W]}, truth, members [M, N, D, C, H, W]
        (only with ``keep_members``), failures. ``models=False`` runs the dW members only (calibration)."""
        if amp is not None:
            set_amp(amp)
        N = len(ics)
        C = 5 * L + 1
        H, W = len(lat), len(lon)
        names = ["hybrid", "core", "dw", "clim"]
        out = {n: np.zeros((N, days, C, H, W), np.float32) for n in names}
        mem = np.zeros((n_members if keep_members else 0, N, days, C, H, W), np.float32)
        truth = np.zeros((N, days, C, H, W), np.float32)
        failed = {"hybrid": 0, "core": 0, "dw": 0}
        t0 = time.time()
        n0 = 0
        with torch.no_grad():
            for ci, chunk in enumerate(np.array_split(ics, max(1, len(ics) // a.batch))):
                b = [ds[int(i)] for i in chunk]
                seq = {v: torch.stack([s[v] for s in b]) for v in (*VARS, "sp")}
                times = torch.stack([s["time"] for s in b])
                x0 = {v: seq[v][:, 0] for v in seq}
                st = {"hybrid": x0, "core": x0, **{f"m{j}": x0 for j in range(n_members)}}
                gens = [torch.Generator().manual_seed(seed * 100003 + ci * 1009 + j) for j in range(n_members)]
                sl = slice(n0, n0 + len(chunk))
                for k in range(1, days + 1):
                    f = {"time": times[:, k - 1], "cosz_offsets_h": cosz}
                    cl = clim_at(ds, times[:, k])
                    arr = {}
                    for n, m in (("hybrid", det), ("core", core)):
                        if not models:
                            arr[n] = cl.clone()
                            continue
                        y = m(st[n], f)
                        y.setdefault("sp", x0["sp"])
                        arr[n] = to_arr(y)
                    ms = []
                    for j in range(n_members):
                        sto.noise.generator = gens[j]
                        ms.append(to_arr(sto(st[f"m{j}"], f)))
                    ms = torch.stack(ms) if n_members else torch.zeros(0, *arr["hybrid"].shape)
                    # a world that blew up for a sample goes on as climatology (counted, reported)
                    for n in ("hybrid", "core"):
                        bad = ~torch.isfinite(arr[n]).flatten(1).all(1)
                        failed[n] += int(bad.sum())
                        arr[n][bad] = cl[bad]
                    if n_members:
                        badm = ~torch.isfinite(ms).flatten(2).all(2)  # [M, B]
                        failed["dw"] += int(badm.sum())
                        ms = torch.where(badm[..., None, None, None], cl[None].expand_as(ms), ms)
                        arr["dw"] = ms.mean(0)
                    else:
                        arr["dw"] = arr["hybrid"]
                    arr["clim"] = cl
                    if gain is not None:  # analysis: every model world goes on from w + g (y − w)
                        yk = blend([arr[n][:, None] for n in names], S[k - 1:k], levels)[:, 0]
                        arr["hybrid"] = arr["hybrid"] + gain * (yk - arr["hybrid"])
                        arr["core"] = arr["core"] + gain * (yk - arr["core"])
                        ms = ms + gain * (yk[None] - ms)
                        arr["dw"] = ms.mean(0) if n_members else arr["hybrid"]
                    for n in names:
                        out[n][sl, k - 1] = arr[n].numpy()
                    if keep_members:
                        mem[:, sl, k - 1] = ms.numpy()
                    truth[sl, k - 1] = to_arr({v: seq[v][:, k] for v in seq}).numpy()
                    st["hybrid"], st["core"] = from_arr(arr["hybrid"], L), from_arr(arr["core"], L)
                    for j in range(n_members):
                        st[f"m{j}"] = from_arr(ms[j], L)
                n0 += len(chunk)
                print(f"{tag} {n0}/{N} ICs {time.time() - t0:.0f}s failed={failed}", flush=True)
        return out, truth, mem, failed

    def cached(tag, *args, **kw):
        """run() with its result kept in --out, so a restarted experiment picks up where it stopped."""
        path = os.path.join(a.out, f"run_{tag.replace(' ', '_').replace('=', '')}")
        if os.path.exists(path + ".done"):
            out = {n: np.load(f"{path}_{n}.npy", mmap_mode="r") for n in names}
            mem = np.load(f"{path}_members.npy", mmap_mode="r")
            print("cached", tag, flush=True)
            return out, np.load(f"{path}_truth.npy", mmap_mode="r"), mem, json.load(open(path + ".done"))
        out, truth, mem, failed = run(*args, tag=tag, **kw)
        for n in names:
            np.save(f"{path}_{n}.npy", out[n])
        np.save(f"{path}_truth.npy", truth)
        np.save(f"{path}_members.npy", mem)
        json.dump(failed, open(path + ".done", "w"))
        return out, truth, mem, failed

    def rmse(pred, truth):  # [N, D, C, H, W] → [D, C]
        return np.sqrt(((pred - truth) ** 2 * w.numpy()).mean(axis=(0, -2, -1)))

    def chan(v, p):
        return VARS.index(v) * L + lev.index(p)

    def headline(r):
        d = {f"{v}{p}": r[:, chan(v, p)].round(5).tolist() for v, p in HEADLINE}
        d["sp"] = r[:, 5 * L].round(3).tolist()
        return d

    def blend_all(worlds, S):  # the BLUE over all ICs, two at a time (the levels are 4 x the worlds in memory)
        return np.concatenate([blend([torch.tensor(worlds[n][i:i + 2]) for n in names], S, levels).numpy()
                               for i in range(0, len(next(iter(worlds.values()))), 2)])

    names = ["hybrid", "core", "dw", "clim"]
    log = {"args": vars(a)}
    ics_fit = np.linspace(0, len(fit) - 1, a.n_ics).astype(int)
    ics_test = np.linspace(0, len(test) - 1, a.n_ics).astype(int)

    # ------------------------------------------------------------------ calibrate Σ (dW amplitude)
    amp = a.amp
    if amp is None and a.members:
        cal = {}
        sub = ics_fit[:: max(1, len(ics_fit) // a.calib_ics)][: a.calib_ics]
        for fs in a.noise_sets:
            sto = stochastic(fs)
            for g in a.amp_grid:
                _, tr, mem, fl = cached(f"calib {fs} a={g}", fit, sub, min(3, a.days), a.members, g, models=False,
                                        keep_members=True)
                nll, err2, spread2 = member_nll(torch.tensor(mem), torch.tensor(tr), w)
                z = chan("z", 500)
                cal[(fs, g)] = {"nll": float(nll.mean()), "z500_rmse_mean": np.sqrt(err2[:, z].numpy()).round(1).tolist(),
                                "z500_spread": np.sqrt(spread2[:, z].numpy()).round(1).tolist(), "failed": fl}
                print("calib", fs, g, cal[(fs, g)], flush=True)
        fs, amp = min(cal, key=lambda k: cal[k]["nll"])
        sto = stochastic(fs)
        log["calibration"] = {f"{k[0]} a={k[1]}": v for k, v in cal.items()}
        log["noise_fields"] = fs
    log["amp"] = amp
    print("dW fields", log.get("noise_fields", a.noise_sets[0]), "amplitude a =", amp, flush=True)

    # ------------------------------------------------------------------ free worlds, blend
    wf, tf, _, ff = cached("fit", fit, ics_fit, a.days, a.members, amp, seed=1)
    wt, tt, mt, ft = cached("test", test, ics_test, a.days, a.members, amp, seed=2, keep_members=True)
    log["failed"] = {"fit": ff, "test": ft}
    def weights_of(P):  # BLUE weights [D, J, C, K] in the chosen metric of the worlds
        if a.metric == "flat":
            return blue_weights(spd_smooth_leads(P) if a.spd_smooth else P, a.ridge).float()
        col = a.metric == "energy-column"
        Pg = group_covariance(P, ew, grp, column=col)
        Pg = spd_smooth_leads(Pg) if a.spd_smooth else Pg
        return expand_group_weights(blue_weights(Pg, a.ridge), grp, column=col).float()

    ew, grp = energy_metric(lev)
    sfx = "" if a.metric == "flat" and not a.spd_smooth else f" {a.metric}{'+spd' if a.spd_smooth else ''}"
    P = error_covariance([wf[n] for n in names], tf, levels, w, chunk=1)  # [D, J, C, K, K]
    S = weights_of(P)  # [D, J, C, K]
    np.save(os.path.join(a.out, f"blend_weights{sfx.replace(' ', '_')}.npy"), S.numpy())
    y = blend_all(wt, S)
    res = {n: headline(rmse(wt[n], tt)) for n in names}
    for j in range(a.members):
        res[f"dw_member{j}"] = headline(rmse(mt[j], tt))
    res["blend"] = headline(rmse(y, tt))
    J = S.shape[1]
    log["mean_weights_z500"] = {f"level{j}": dict(zip(names, S[:, j, chan("z", 500)].mean(0).numpy().round(3).tolist()))
                                for j in range(J)}
    print(json.dumps(log["mean_weights_z500"]), flush=True)

    # ------------------------------------------------------------------ cover: daily analysis with gain g
    best = None
    if a.gains:
        idx = np.linspace(0, len(ics_fit) - 1, min(a.gain_ics, len(ics_fit))).astype(int)
        D = a.gain_days
        tf_sub = tf[idx, :D]
        clim_sub = rmse(wf["clim"][idx, :D], tf_sub)

        def nscore(pred):  # RMSE relative to climatology, averaged over leads and channels
            return float(np.mean(rmse(pred, tf_sub) / clim_sub))

        scores = {0.0: nscore(blend_all({n: wf[n][idx, :D] for n in names}, S[:D]))}
        for g in a.gains:
            cw, ctr, _, _ = cached(f"gain g={g}{sfx}", fit, ics_fit[idx], D, a.members, amp, gain=g, S=S, seed=3)
            scores[g] = nscore(blend_all(cw, S[:D]))
            print("gain", g, "score", scores[g], "free", scores[0.0], flush=True)
        log["gain_scores"] = {str(k): v for k, v in scores.items()}
        best = min(scores, key=scores.get)
        print("gain scores", scores, "best", best, flush=True)
        if not best and a.force_cover:
            best = min((g for g in scores if g), key=scores.get)
            log["cover_forced"] = True
    if best:
        # refit the weights on the fit year's cover run, then the test-year cover
        sub = ics_fit[np.linspace(0, len(ics_fit) - 1, min(a.cover_fit_ics, len(ics_fit))).astype(int)]
        cw, ctr, _, _ = cached(f"cover fit g={best}{sfx}", fit, sub, a.days, a.members, amp, gain=best, S=S, seed=4)
        S2 = weights_of(error_covariance([cw[n] for n in names], ctr, levels, w, chunk=1))
        np.save(os.path.join(a.out, f"cover_weights{sfx.replace(' ', '_')}.npy"), S2.numpy())
        ct, ctt, cmt, fc = cached(f"cover test g={best}{sfx}", test, ics_test, a.days, a.members, amp, gain=best, S=S2,
                                  seed=5)
        yc = blend_all(ct, S2)
        arm = f"cover_g{best:g}{sfx.replace(' ', '_')}"
        res[arm] = headline(rmse(yc, ctt))
        res[arm + "/hybrid"] = headline(rmse(ct["hybrid"], ctt))
        res[arm + "/core"] = headline(rmse(ct["core"], ctt))
        res[arm + "/dw"] = headline(rmse(ct["dw"], ctt))
        log["failed"]["cover_test"] = fc
    out = {"year": a.test_year, "n_ics": len(ics_test), "lead_hours": [24.0 * (k + 1) for k in range(a.days)],
           "rmse": res, "log": log}
    json.dump(out, open(os.path.join(a.out, f"kalman_graph_2018{sfx.replace(' ', '_')}.json"), "w"), indent=1,
              default=float)
    for v in ("z500", "t850", "u850"):
        print(v, {n: [round(x, 2) for x in r[v][:5]] for n, r in res.items() if not n.startswith("dw_member")})


if __name__ == "__main__":
    main()
