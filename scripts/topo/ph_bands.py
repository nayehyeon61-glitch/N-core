"""Topological events per frequency band and per parameter of the Π field (design.md §65.11).

감자 (12-21 18:48 KST): connect to Π's creation/annihilation field, recall how it was found and do it per parameter;
refine the topological distance and the conditions through the frequencies split by FFT.

Π was fitted per total wavenumber n (design.md §22): d = J(season) + B_n[x′, ∂_λx′] + y, y ~ N(0, Q_n), with B_n split
into Kähler parts (§28: conversion, annihilation, stimulated creation, odd, …) and refined by the integral PINN
(§59: h_nm, ΔB_n). So the field is already split by frequency; here the topology is split the same way:

1. ``collect``: one-day forecasts of the core with ONE part of the Π law switched on (the others off; noise 0 unless
   the part is the noise), on the days of ``ph_cover.py`` (their core-alone, full-law and ERA5 fields are reused).
2. ``analyse``: every field (grid) is put on the mesh and split into the spherical-harmonic bands of the law
   (the law's own modes: x ↦ Σ_{n in band} ⟨x, Y⟩ Y, ``pi.fwd`` / ``pi.inv`` / ``pi.deg``). Per band the persistence
   diagrams (lows and highs of the band field, lower-star on the mesh, threshold = ``--c`` × the band's spatial
   standard deviation in ERA5) are matched with the diagonal (``diagram_matching``): needed = core alone → ERA5,
   done(part) = core alone → core + that part. Events carry the conditions of the analysis at their centre vertex.
   Output: per band × part × field the done/needed ratio of creation and annihilation (persistence-weighted), by
   latitude band, Eady tercile and season, and the cover mismatch (Mapper, as ``ph_cover.py``).

    python -I scripts/topo/ph_bands.py collect --out runs/topo/bands
    python -I scripts/topo/ph_bands.py analyse --out runs/topo/bands --cover runs/topo/cover
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncore.manifold.persistence import diagram, diagram_matching  # noqa: E402
from ph_cover import COND, mapper  # noqa: E402

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}
PARTS = {  # name: changes of the law world's pi_field
    "ann": {"law_parts": ["annihilation"], "source": 0.0},
    "stim": {"law_parts": ["stimulated"], "source": 0.0},
    "conv": {"law_parts": ["conversion"], "source": 0.0},
    "odd": {"law_parts": ["odd"], "source": 0.0},
    "src": {"gain": 0.0},
    "noise": {"gain": 0.0, "source": 0.0, "noise": 0.8601, "members": 1},
}


def law_kw(path):
    from ncore.forecast import CORE_E2
    js = json.loads(open(path).read().partition("=")[2])
    kw = json.loads(json.dumps(CORE_E2))
    kw.update(structure_preserving=True, conservation=[])
    kw.update({k: v for k, v in js.items() if k not in ("warm_start", "equation")})
    return kw


def collect(a):
    from ncore.forecast import VARS, Forecaster
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    base = law_kw(a.law)
    specs = {}
    for name in a.parts:
        kw = json.loads(json.dumps(base))
        kw["pi_field"].update(PARTS[name])
        specs[name] = "core:" + json.dumps(kw)
    fc = Forecaster(a.data, specs)
    for name in a.parts:  # the size of each part, so an empty one is seen
        pi = fc.models[name].core.pi
        print(f"{name}: |Bm| {float(pi.Bm.abs().sum()):.3e} gain {pi.gain} source {pi.source} noise {pi.noise}", flush=True)
    L, lev = fc.L, list(fc.levels)
    ch = [VARS.index("z") * L + lev.index(500), VARS.index("t") * L + lev.index(850)]
    days = [dt.date(a.year, 1, 1) + dt.timedelta(days=i) for i in range(0, 363, a.stride)]
    out = {n: [] for n in a.parts}
    os.makedirs(a.out, exist_ok=True)
    for i0 in range(0, len(days), 12):
        dd = [d.isoformat() for d in days[i0:i0 + 12]]
        x0, t0 = fc.initial_state(dd)
        for n in a.parts:
            m = fc.models[n]
            if m.pi is not None and m.pi.noise > 0:
                m.pi.generator = torch.Generator().manual_seed(1000 + i0)
        y = fc.run(x0, t0, days=1)
        for n in a.parts:
            out[n].append(y[n][:, 0][:, ch])
        print(f"{i0 + len(dd)}/{len(days)} days", flush=True)
    for n in a.parts:
        np.save(os.path.join(a.out, f"fields_{n}.npy"), np.concatenate(out[n]).astype(np.float32))


def analyse(a):
    from ncore.forecast import Forecaster
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    kw = law_kw(a.law)
    fc = Forecaster(a.data, {"law": "core:" + json.dumps(kw)})
    model = fc.models["law"]
    pi, remap, mesh = model.core.pi, model.remap, model.mesh
    E = np.asarray(mesh.edges)
    fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg
    filt = {b: (fwd * ((deg >= lo) & (deg <= hi)).double()[None]) @ inv for b, (lo, hi) in BANDS.items()}  # [V, V]

    cov = np.load(os.path.join(a.cover, "fields.npz"))
    worlds = {"pure": cov["pure"], "law": cov["law"], "truth": cov["truth"]}
    for n in a.parts:
        p = os.path.join(a.out, f"fields_{n}.npy")
        if os.path.exists(p):
            worlds[n] = np.load(p)
    if a.max_days:
        worlds = {w: v[:a.max_days] for w, v in worlds.items()}
    done_names = [w for w in worlds if w not in ("pure", "truth")]
    N = worlds["pure"].shape[0]

    rdt = (remap.to_mesh_S if remap.sparse else remap.to_mesh_T).dtype

    def to_mesh(x):  # [N, H, W] grid → [N, V]
        return remap.scalar_to_mesh(torch.as_tensor(np.asarray(x), dtype=rdt)).double()

    cond = np.stack([to_mesh(cov["cond"][:, k]).numpy() for k in range(len(COND))], 1)  # [N, 7, V]
    rows, thr = [], {}
    for fi, fname in enumerate(("z500", "t850")):
        mesh_f = {w: to_mesh(v[:, fi]) for w, v in worlds.items()}
        for b, Fm in filt.items():
            bf = {w: (x @ Fm).numpy() for w, x in mesh_f.items()}
            thr[(fname, b)] = a.c * float(np.median(bf["truth"].std(-1)))
            for i in range(N):
                dg = {}
                for w in bf:
                    for sign in (1.0, -1.0):
                        D, pr = diagram(torch.as_tensor(bf[w][i]), E, sign)
                        dg[w, sign] = (D.numpy(), pr)
                for sign, sname in ((1.0, "low"), (-1.0, "high")):
                    for src, other in [("needed", "truth")] + [(f"done:{w}", w) for w in done_names]:
                        (DA, pa), (DB, pb) = dg["pure", sign], dg[other, sign]
                        _, died, born, _ = diagram_matching(DA, DB)
                        for kind, D, pr, idx in (("death", DA, pa, died), ("birth", DB, pb, born)):
                            for j in idx:
                                p = float(D[j, 1] - D[j, 0])
                                if p > thr[(fname, b)]:
                                    rows.append({"field": fname, "band": b, "struct": sname, "src": src, "kind": kind,
                                                 "pers": p / thr[(fname, b)], "day": i,
                                                 "cond": cond[i, :, int(pr[j, 0])].tolist()})
            print(f"{fname} {b}: threshold {thr[(fname, b)]:.3g}, events so far {len(rows)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "events.json"), "w"))
    summarise(a, rows, N, done_names)


def summarise(a, rows, N, done_names):
    res = {}
    lat_bins = ((0, 30), (30, 60), (60, 90.1))
    sea_bins = (("summer", -1.1, -0.3), ("trans", -0.3, 0.3), ("winter", 0.3, 1.1))
    for f in ("z500", "t850"):
        print(f"\n===== {f}: done/needed (persistence-weighted); needed per day in brackets")
        for b in BANDS:
            sub = [r for r in rows if r["field"] == f and r["band"] == b]
            if not sub:
                continue
            ead = np.array([r["cond"][1] for r in sub])
            q = np.quantile(ead, [1 / 3, 2 / 3])
            for k in ("birth", "death"):
                need = [r for r in sub if r["src"] == "needed" and r["kind"] == k]
                nt = sum(r["pers"] for r in need)
                line = f"{b:7s} {k:5s} needed {len(need) / N:5.2f}/day:"
                for w in done_names:
                    dn = sum(r["pers"] for r in sub if r["src"] == f"done:{w}" and r["kind"] == k)
                    line += f" {w} {dn / max(nt, 1e-9):.2f}"
                    res.setdefault(f, {}).setdefault(b, {}).setdefault(k, {})[w] = {"ratio": dn / max(nt, 1e-9)}
                print(line)
                # where: latitude × season, for the full law and every part
                for w in done_names:
                    cells = {}
                    for lo, hi in lat_bins:
                        for sname, s0, s1 in sea_bins:
                            sel = [r for r in sub if r["kind"] == k and lo <= r["cond"][0] < hi and s0 <= r["cond"][6] < s1]
                            nn = sum(r["pers"] for r in sel if r["src"] == "needed")
                            dd = sum(r["pers"] for r in sel if r["src"] == f"done:{w}")
                            cells[f"{lo}-{int(hi)} {sname}"] = (round(dd / max(nn, 1e-9), 3), round(nn / N, 3))
                    res[f][b][k][w]["lat_season"] = cells
                    terc = []
                    for e0, e1 in ((-1, q[0]), (q[0], q[1]), (q[1], 99)):
                        sel = [r for r in sub if r["kind"] == k and e0 <= r["cond"][1] < e1]
                        nn = sum(r["pers"] for r in sel if r["src"] == "needed")
                        dd = sum(r["pers"] for r in sel if r["src"] == f"done:{w}")
                        terc.append(round(dd / max(nn, 1e-9), 3))
                    res[f][b][k][w]["eady_terciles"] = terc
            # cover mismatch for every done source, on the cover of needed + that source
            for w in done_names:
                ss = [r for r in sub if r["src"] in ("needed", f"done:{w}")]
                if len(ss) < 10:
                    continue
                X = np.array([r["cond"] for r in ss])
                Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
                nodes, _, _ = mapper(Z, Z[:, [0, 1]], a.n_int, 0.3, a.eps, 3)
                src = np.array([r["src"] for r in ss])
                kind = np.array([r["kind"] for r in ss])
                pers = np.array([r["pers"] for r in ss])
                cnt = np.zeros(len(ss))
                for m in nodes:
                    cnt[m] += 1
                for k in ("birth", "death"):
                    tot = pers[(src == "needed") & (kind == k)].sum()
                    dis = sum(abs(((pers[m] / np.maximum(cnt[m], 1))[(src[m] == f"done:{w}") & (kind[m] == k)]).sum()
                                  - ((pers[m] / np.maximum(cnt[m], 1))[(src[m] == "needed") & (kind[m] == k)]).sum())
                              for m in nodes)
                    res[f][b][k][w]["cover_mismatch"] = round(float(dis / max(tot, 1e-12)), 3)
    json.dump(res, open(os.path.join(a.out, "bands.json"), "w"), indent=1)
    # the low-latitude summer cell, the direction 감자 pointed at
    print("\n===== 0-30° summer, creation: done/needed per band and source")
    for f in ("z500", "t850"):
        for b in BANDS:
            if b not in res.get(f, {}):
                continue
            cells = {w: res[f][b]["birth"][w]["lat_season"]["0-30 summer"] for w in done_names}
            print(f"{f} {b:7s} needed {cells[done_names[0]][1]:.2f}/day: "
                  + " ".join(f"{w} {v[0]:.2f}" for w, v in cells.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "analyse", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cover", default="runs/topo/cover")
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--parts", nargs="+", default=list(PARTS))
    ap.add_argument("--year", type=int, default=2017)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--c", type=float, default=0.5, help="threshold = c × the band's spatial std in ERA5")
    ap.add_argument("--max-days", type=int, default=0, help="a smoke test on the first days")
    ap.add_argument("--n-int", type=int, default=5)
    ap.add_argument("--eps", type=float, default=1.2)
    a = ap.parse_args()
    if a.mode == "collect":
        collect(a)
    elif a.mode == "analyse":
        analyse(a)
    else:
        rows = json.load(open(os.path.join(a.out, "events.json")))
        N = 1 + max(r["day"] for r in rows)
        names = sorted({r["src"][5:] for r in rows if r["src"].startswith("done:")},
                       key=lambda w: (w != "law", w))
        summarise(a, rows, N, names)


if __name__ == "__main__":
    main()
