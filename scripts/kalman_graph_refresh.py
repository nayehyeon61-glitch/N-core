"""Kalman graph with refreshed worlds (design.md §19): reuse the cached free worlds of
``scripts/kalman_graph_experiment.py`` (hybrid v3, the dW mean, climatology, truth) and add new ones:

    core2   the pure σ core with the physics of §14–18 (drag, Casimir, Noether mass fixer, climatology port)
    v4      hybrid v4 (§17.4), built from its checkpoint's own model_kw (column physics, dry-mass fixer)

    python -I scripts/kalman_graph_refresh.py --reuse runs/kalman_graph --out runs/kalman_graph_v2 \
        --hybrid v4=runs/daily_v4/checkpoint.pt \
        --core-kw '{"casimir_tau_s":3600,"zeta_hyper_scale":0.5,"conservation":["mass"],"column_physics":{...}}'

Every new world runs free from the same ICs (fit year and test year, ``np.linspace`` over the year as before), is
cached in --out, and then the per-lead, per-scale, per-channel BLUE weights are fitted on the fit year for several
world sets (the old one, to reproduce its score, and the new ones) and scored on the test year.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ncore.assimilation import WorldLevels, blend, blue_weights, error_covariance  # noqa: E402
from ncore.data.era5 import ERA5Pairs  # noqa: E402
from ncore.hybrid import ManifoldPhysics  # noqa: E402
from ncore.model.riemann_gcm import RiemannianGCM  # noqa: E402

VARS = ("u", "v", "t", "z", "q")
HEADLINE = [("z", 500), ("t", 850), ("u", 850), ("v", 500), ("q", 700), ("t", 500), ("z", 850)]


def to_arr(x: dict) -> torch.Tensor:
    return torch.cat([x[v] for v in VARS] + [x["sp"][:, None]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--reuse", required=True, help="--out of kalman_graph_experiment.py (cached free worlds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hybrid", nargs="*", default=[], metavar="NAME=CKPT", help="extra deterministic hybrid worlds")
    ap.add_argument("--core-kw", default=None, help="JSON model kwargs of the new pure-core world 'core2'")
    ap.add_argument("--fit-year", type=int, default=2014)
    ap.add_argument("--test-year", type=int, default=2018)
    ap.add_argument("--clim-years", type=int, nargs="+", default=[2015, 2016, 2017])
    ap.add_argument("--n-ics", type=int, default=48)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--vnet", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=0.05)
    ap.add_argument("--sets", nargs="*", default=None, metavar="NAME=w1,w2,...",
                    help="world sets to blend (default: old, new and leave-one-out sets)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))

    fit = ERA5Pairs(a.data, [a.fit_year], horizon=a.days, extra=("sp", "t2m"))
    test = ERA5Pairs(a.data, [a.test_year], horizon=a.days, extra=("sp", "t2m"))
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
    t_ref_default = np.load(os.path.join(a.data, str(a.clim_years[0]), "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))

    def t_clim():  # day-of-year mean T of the climatology years, ±15-day running mean (as scripts/evaluate.py)
        m = np.mean([np.asarray(np.load(os.path.join(a.data, str(y), "t.npy"), mmap_mode="r")[:365], dtype=np.float32)
                     for y in a.clim_years], 0)
        pad = np.concatenate([m[-15:], m, m[:15]])
        cs = np.cumsum(pad, 0, dtype=np.float64)
        return ((cs[30:] - np.concatenate([np.zeros_like(cs[:1]), cs[:-31]])) / 31)[:365].astype(np.float32)

    def build(physics=None, meta=None, **kw):
        meta = meta or {}
        col = kw.pop("column_physics", None)
        if "conservation" in kw:
            kw["conservation"] = tuple(kw["conservation"])
        if col and col.get("newtonian") and col.get("newtonian_ref") == "climatology":
            kw["t_clim"] = t_clim()
        return RiemannianGCM(
            lev, lat, lon, step_hours=24.0, n_substeps=meta.get("substeps", 16),
            t_ref=np.array(meta["t_ref"]) if "t_ref" in meta else t_ref_default, physics=physics,
            vertical="sigma", orography=orog, initialization=meta.get("initialization", "nnmi"),
            vertical_scheme=meta.get("vertical_scheme", "sb81"), saturation_adjustment=physics is not None,
            q_max=q_max if physics is not None else None, column_physics=col,
            lsm=test.lsm if col is not None else None, **kw).eval()

    models = {}
    if a.core_kw:
        models["core2"] = build(**json.loads(a.core_kw))
    for spec in a.hybrid:
        name, _, path = spec.partition("=")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        assert meta.get("step_hours") == 24.0
        phys = ManifoldPhysics(L, hidden=meta["hidden"], input_clip=meta.get("input_clip") or None)
        m = build(phys, meta, **dict(meta.get("model_kw") or {}))
        phys.set_statics(m.remap.scalar_to_mesh(torch.tensor(statics, dtype=torch.float32)))
        missing, unexpected = phys.load_state_dict(ck["physics"], strict=False)
        assert not unexpected and set(missing) <= {"initialized"}, (missing, unexpected)
        models[name] = m

    def run(ds, ics, tag):
        """Free runs of the new worlds; a sample that blows up goes on as the old cache's climatology."""
        clim = np.load(os.path.join(a.reuse, f"run_{tag}_clim.npy"), mmap_mode="r")
        todo = [n for n in models if not os.path.exists(os.path.join(a.out, f"run_{tag}_{n}.npy"))]
        if not todo:
            return
        N, C, H, W = len(ics), 5 * L + 1, len(lat), len(lon)
        out = {n: np.zeros((N, a.days, C, H, W), np.float32) for n in todo}
        failed = {n: 0 for n in todo}
        t0, n0 = time.time(), 0
        with torch.no_grad():
            for chunk in np.array_split(ics, max(1, len(ics) // a.batch)):
                b = [ds[int(i)] for i in chunk]
                seq = {v: torch.stack([s[v] for s in b]) for v in (*VARS, "sp")}
                times = torch.stack([s["time"] for s in b])
                x0 = {v: seq[v][:, 0] for v in seq}
                x0["t2m"] = torch.stack([s["t2m"][0] for s in b])
                st = {n: x0 for n in todo}
                sl = slice(n0, n0 + len(chunk))
                for k in range(1, a.days + 1):
                    f = {"time": times[:, k - 1], "cosz_offsets_h": cosz}
                    for n in todo:
                        y = models[n](st[n], f)
                        y.setdefault("sp", x0["sp"])
                        arr = to_arr(y)
                        bad = ~torch.isfinite(arr).flatten(1).all(1)
                        failed[n] += int(bad.sum())
                        if bad.any():
                            cl = torch.tensor(np.asarray(clim[sl, k - 1]))
                            arr[bad] = cl[bad]
                            y = {**{v: arr[:, i * L:(i + 1) * L] for i, v in enumerate(VARS)}, "sp": arr[:, 5 * L],
                                 "t2m": x0["t2m"]}
                        out[n][sl, k - 1] = arr.numpy()
                        st[n] = y
                n0 += len(chunk)
                print(f"{tag} {n0}/{N} ICs {time.time() - t0:.0f}s failed={failed}", flush=True)
        for n in todo:
            np.save(os.path.join(a.out, f"run_{tag}_{n}.npy"), out[n])
        json.dump(failed, open(os.path.join(a.out, f"run_{tag}_failed.json"), "w"))

    ics_fit = np.linspace(0, len(fit) - 1, a.n_ics).astype(int)
    ics_test = np.linspace(0, len(test) - 1, a.n_ics).astype(int)
    # the cached truth must be the same samples as the new runs (same ICs)
    chk = to_arr({**{v: torch.stack([test[int(i)][v][1] for i in ics_test[:2]]) for v in VARS},
                  "sp": torch.stack([test[int(i)]["sp"][1] for i in ics_test[:2]])}).numpy()
    assert np.allclose(chk, np.load(os.path.join(a.reuse, "run_test_truth.npy"), mmap_mode="r")[:2, 0], rtol=1e-5, atol=1e-3), "cached truth does not match the ICs"

    run(fit, ics_fit, "fit")
    run(test, ics_test, "test")

    def load(tag, n):
        d = a.out if os.path.exists(os.path.join(a.out, f"run_{tag}_{n}.npy")) else a.reuse
        return np.load(os.path.join(d, f"run_{tag}_{n}.npy"), mmap_mode="r")

    tf, tt = load("fit", "truth"), load("test", "truth")
    def rmse(pred, truth):  # [N, D, C, H, W] → [D, C]
        return np.sqrt(((np.asarray(pred) - truth) ** 2 * w.numpy()).mean(axis=(0, -2, -1)))

    def chan(v, p):
        return VARS.index(v) * L + lev.index(p)

    def headline(r):
        d = {f"{v}{p}": r[:, chan(v, p)].round(5).tolist() for v, p in HEADLINE}
        d["sp"] = r[:, 5 * L].round(3).tolist()
        return d

    new = list(models)
    old = ["hybrid", "core", "dw", "clim"]
    if a.sets:
        sets = {n: s.split(",") for n, _, s in (x.partition("=") for x in a.sets)}
    else:
        allw = ["hybrid", *[n for n in new if n != "core2"], "core2" if "core2" in new else "core", "dw", "clim"]
        sets = {"old": old, "new_core": ["hybrid", "core2", "dw", "clim"] if "core2" in new else old, "all": allw}
        for n in allw:
            if n != "clim":
                sets[f"all-{n}"] = [x for x in allw if x != n]
    res, weights = {}, {}
    worlds_all = sorted({n for s in sets.values() for n in s})
    for n in worlds_all:
        res[n] = headline(rmse(load("test", n), tt))
    for sname, names in sets.items():
        t0 = time.time()
        P = error_covariance([torch.tensor(np.asarray(load("fit", n))) for n in names], torch.tensor(np.asarray(tf)),
                             levels, w, chunk=1)
        S = blue_weights(P, a.ridge).float()
        wt = {n: load("test", n) for n in names}
        y = np.concatenate([blend([torch.tensor(np.asarray(wt[n][i:i + 2])) for n in names], S, levels).numpy()
                            for i in range(0, len(ics_test), 2)])
        res[f"blend:{sname}"] = headline(rmse(y, tt))
        weights[sname] = {f"level{j}": dict(zip(names, S[:, j, chan("z", 500)].mean(0).numpy().round(3).tolist()))
                          for j in range(S.shape[1])}
        print(sname, names, "z500", [round(x) for x in res[f"blend:{sname}"]["z500"]], f"{time.time() - t0:.0f}s",
              flush=True)
    failed = {t: json.load(open(p)) for t in ("fit", "test")
              if os.path.exists(p := os.path.join(a.out, f"run_{t}_failed.json"))}
    out = {"year": a.test_year, "n_ics": len(ics_test), "lead_hours": [24.0 * (k + 1) for k in range(a.days)],
           "sets": sets, "rmse": res, "mean_weights_z500": weights, "failed": failed, "args": vars(a)}
    json.dump(out, open(os.path.join(a.out, f"kalman_graph_{a.test_year}.json"), "w"), indent=1, default=float)
    for v in ("z500", "t850", "u850", "q700"):
        print(v, {n: [round(x, 4 if v == "q700" else 1) for x in r[v][::3]] for n, r in res.items()})


if __name__ == "__main__":
    main()
