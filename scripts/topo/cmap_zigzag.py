"""Calibrate the state-cover creation map on the zigzag birth rate (design.md §65.13).

감자 (12-21 22:40, 22:47 KST): the PH structure should change in time with the Earth's rotation and convection, and the
topology in time with its inclusion relations should be applied. So:

* the cover of the creation map is the state cover (``CreationMap(cover="state")``: |lat| × Ro₅₀₀ × θe₅₀₀ − θe₈₅₀,
  recomputed from the forecast state, nodes move with the weather);
* the target is the rate of births of the H0 zigzag of the band sublevel sets X_t ⊂ X_t ∪ X_{t+1} ⊃ X_{t+1}
  (``zigzag_h0``: a structure is born when its region is not included in a union component that holds a region of
  the day before), per node and per unit of the node's occupancy (area × days: how much of the world was in that
  condition), so that a forecast with fewer cyclonic areas is not asked for the births of the cyclonic areas it lacks.

``measure``: from ``ito_exchange.py --save-fields z500 t850 u500 v500 t500 q500 q850`` runs, per world (ERA5 = truth)
the birth weights and the occupancy per band × field × node (lows and highs; births from the third day on, after the
adjustment from the analysis). ``solve``: base (g = 1) and probe (g = g₀) give the elasticity k = ∂ log rate / ∂ log g
per node; g = (rate_ERA5 / rate_base)^(1/k), shrunk towards the latitude-only solution where ERA5 has few births.

    python -I scripts/topo/cmap_zigzag.py measure --run runs/topo/cal17c --variants truth ip8 cm3
    python -I scripts/topo/cmap_zigzag.py solve --run runs/topo/cal17c --base ip8 --probe cm3 --g0 3 --out runs/topo/cmap3.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncore.manifold.persistence import diagram, zigzag_h0  # noqa: E402
from ncore.stochastic.creation_map import hat_weights  # noqa: E402
from cmap_calib import BANDS, grid_conditions  # noqa: E402

CH = ("z500", "t850", "u500", "v500", "t500", "q500", "q850")
LAT_NODES, RO_NODES, ST_NODES = [0, 30, 60, 90], [-0.2, 0.0, 0.2], [-3.0, 8.0, 18.0]
FIELDS = (("z500", "zeta"), ("t850", "temp"))


def measure(a):
    from ncore.forecast import Forecaster
    from ph_bands import law_kw
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    fc = Forecaster(a.data, {"law": "core:" + json.dumps(law_kw(a.law))})
    model = fc.models["law"]
    pi, remap, mesh = model.core.pi, model.remap, model.mesh
    E = np.asarray(mesh.edges)
    xyz = np.asarray(mesh.xyz, dtype=float)
    lat = np.rad2deg(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    area = model.core.ops.mass.double().numpy()
    area = area / area.sum()
    w_lat = hat_weights(torch.as_tensor(np.abs(lat)), LAT_NODES).numpy()  # [nl, V]
    fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg
    masks = [((deg >= lo) & (deg <= hi)).double() for lo, hi in BANDS]
    env = (deg <= 12).double()
    rdt = (remap.to_mesh_S if remap.sparse else remap.to_mesh_T).dtype
    to_c = lambda x: remap.scalar_to_mesh(torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=rdt)).double() @ fwd  # noqa: E731
    T = np.load(os.path.join(a.run, "truth.fields.npy"), mmap_mode="r")
    sig = {}
    for fi, (fname, _) in enumerate(FIELDS):
        c = to_c(np.asarray(T[:, :, fi]).reshape(-1, *T.shape[-2:]))
        sig[fname] = [float(np.median(((c * mk) @ inv).numpy().std(-1))) for mk in masks]
    res = {}
    for v in a.variants:
        X = np.asarray(T)[:, None] if v == "truth" else np.load(os.path.join(a.run, f"{v}.fields.npy"), mmap_mode="r")
        N, M, D = X.shape[:3]
        nb, nf = len(BANDS), len(FIELDS)
        births = np.zeros((nb, nf, len(LAT_NODES), len(RO_NODES), len(ST_NODES)))
        occ = np.zeros((len(LAT_NODES), len(RO_NODES), len(ST_NODES)))
        nbirth = np.zeros_like(births)
        splits = np.zeros_like(births)
        nsplit = np.zeros_like(births)
        mass = np.zeros_like(births)  # topological mass: persistence of the band structures above c·σ (§65.12)
        for i in range(N):
            for m in range(M):
                F = np.asarray(X[i, m], dtype=np.float64)  # [D, K, H, W]
                ro, S = grid_conditions(F[:, 2], F[:, 3], F[:, 4], F[:, 1], fc.lat, F[:, 5], F[:, 6])
                ro = ((to_c(ro) * env) @ inv).numpy()
                S = ((to_c(S) * env) @ inv).numpy()
                w_r = hat_weights(torch.as_tensor(ro), RO_NODES).numpy()  # [nr, D, V]
                w_s = hat_weights(torch.as_tensor(S), ST_NODES).numpy()
                W = np.einsum("lv,rdv,sdv->dlrsv", w_lat, w_r, w_s)  # [D, nl, nr, ns, V]
                occ += np.einsum("dlrsv,v->lrs", W[a.t0:], area)
                for fi in range(nf):
                    c = to_c(F[:, fi])
                    for bi, mk in enumerate(masks):
                        xb = ((c * mk) @ inv).numpy()
                        for sgn in (1.0, -1.0):
                            for d in range(a.t0, D):
                                Dg, pr = diagram(torch.as_tensor(xb[d]), E, sgn)
                                pp = (Dg[:, 1] - Dg[:, 0]).numpy()
                                keep = pp > a.c * sig[FIELDS[fi][0]][bi]
                                if keep.any():
                                    mass[bi, fi] += np.einsum("lrsk,k->lrs", W[d][..., pr[keep, 0]], pp[keep])
                            for bar in zigzag_h0(sgn * xb, E, -a.level * sig[FIELDS[fi][0]][bi]):
                                if bar["how"] in ("birth", "split") and bar["birth"] >= a.t0:
                                    w = W[bar["birth"], :, :, :, bar["vertex"]]
                                    if bar["how"] == "birth":
                                        births[bi, fi] += w
                                        nbirth[bi, fi] += w > 0.25
                                    else:
                                        splits[bi, fi] += w
                                        nsplit[bi, fi] += w > 0.25
        res[v] = {"births": (births / (N * M)).tolist(), "occ": (occ / (N * M)).tolist(),
                  "n": (nbirth / (N * M) * N).tolist(), "members": M,
                  "splits": (splits / (N * M)).tolist(), "n_split": (nsplit / (N * M) * N).tolist(),
                  "mass": (mass / (N * M)).tolist()}
        rate = births / (N * M) / np.maximum(occ / (N * M), 1e-9)
        print(v, "births/day per unit occupancy, lat-node means:",
              {f"{FIELDS[f][0]} n{BANDS[b][0]}-{BANDS[b][1]}": np.round(rate[b, f].mean((1, 2)), 1).tolist()
               for b in range(nb) for f in range(nf)}, flush=True)
    out = os.path.join(a.run, "zigzag_measure.json")
    old = json.load(open(out)) if os.path.exists(out) else {}
    old.update(res)
    old["_meta"] = {"level": a.level, "t0": a.t0, "sigma": sig, "lat_nodes": LAT_NODES, "ro_nodes": RO_NODES,
                    "stab_nodes": ST_NODES}
    json.dump(old, open(out, "w"))


def solve(a):
    r = json.load(open(os.path.join(a.run, "zigzag_measure.json")))
    meta = r["_meta"]

    def rate(v, collapse=False):
        b, o = np.array(r[v]["births"]), np.array(r[v]["occ"])
        if collapse:  # latitude-only: sum over the Ro and stability nodes
            return b.sum((-1, -2), keepdims=True) / np.maximum(o.sum((-1, -2), keepdims=True), 1e-12)
        return b / np.maximum(o, 1e-12)

    def gains(collapse):
        t, b0, p = rate("truth", collapse), rate(a.base, collapse), rate(a.probe, collapse)
        k = np.log(np.maximum(p, 1e-9) / np.maximum(b0, 1e-9)) / np.log(a.g0)
        g = np.where(k > 0.05, np.exp(np.log(np.maximum(t, 1e-9) / np.maximum(b0, 1e-9)) / np.maximum(k, 0.05)),
                     np.where(b0 < t, a.g0, 1.0))
        return np.clip(g, a.g_min, a.g_max), k

    g_full, k_full = gains(False)
    g_lat, _ = gains(True)
    n = np.array(r["truth"]["n"])
    w = n / (n + a.n0)
    g = np.exp(w * np.log(g_full) + (1 - w) * np.log(np.broadcast_to(g_lat, g_full.shape)))
    names = [f"{f} n{b[0]}-{b[1]}" for b in BANDS for f, _ in FIELDS]
    for bi in range(len(BANDS)):
        for fi in range(len(FIELDS)):
            print(f"{FIELDS[fi][0]} n{BANDS[bi][0]}-{BANDS[bi][1]}: lat-only gain {np.round(g_lat[bi, fi, :, 0, 0], 2).tolist()}"
                  f" | node gains per lat [Ro × S]:")
            for li, la in enumerate(meta["lat_nodes"]):
                print(f"   {la:>3}°", np.round(g[bi, fi, li], 2).tolist(), "elasticity", np.round(k_full[bi, fi, li], 2).tolist())
    spec = {"cover": "state", "bands": BANDS, "fields": [f for _, f in FIELDS], "lat_nodes": meta["lat_nodes"],
            "ro_nodes": meta["ro_nodes"], "stab_nodes": meta["stab_nodes"], "env_n": 12, "gains": g.tolist(),
            "calibrated_on": {"run": a.run, "base": a.base, "probe": a.probe, "g0": a.g0, "target": "zigzag births",
                              "names": names}}
    json.dump(spec, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def solve2(a):
    """Two modes, two targets per node: the spontaneous gain g (additive, probe A: g = g0) and the stimulated
    fraction s (probe S: s = s0) against the zigzag births and splits. log r_e = log r_e,0 + K_e,g log g + K_e,s s,
    K from the probes; (log g, s) by least squares on a grid inside the trust region, shrunk to the latitude-only
    solution where ERA5 has few events."""
    r = json.load(open(os.path.join(a.run, "zigzag_measure.json")))
    meta = r["_meta"]
    ev = ("births", "splits")
    if a.mass_weight > 0:
        ev = ev + ("mass",)

    def rate(v, e, collapse=False):
        b, o = np.array(r[v][e]), np.array(r[v]["occ"])
        if collapse:
            return b.sum((-1, -2), keepdims=True) / np.maximum(o.sum((-1, -2), keepdims=True), 1e-12)
        return b / np.maximum(o, 1e-12)

    U = np.linspace(np.log(a.g_min), np.log(a.g_max), 161)
    S = np.linspace(0.0, a.s_max, 151)

    def count(e, collapse=False):
        if e == "mass":  # as many as there are births
            e = "births"
        c = np.array(r["truth"]["n" if e == "births" else "n_split"])
        return c.sum((-1, -2), keepdims=True) if collapse else c

    def fit(collapse):
        lg = lambda x: np.log(np.maximum(x, 1e-9))  # noqa: E731
        Ug = U.reshape((-1, 1) + (1,) * 5)
        Ss = S.reshape((1, -1) + (1,) * 5)
        res = a.ridge * (Ug ** 2 + Ss ** 2)  # with no information: stay at g = 1, s = 0
        K = {}
        tot = sum(rate("truth", e, collapse) for e in ("births", "splits"))
        for e in ev:
            t, b0 = rate("truth", e, collapse), rate(a.base, e, collapse)
            kg = (lg(rate(a.probe, e, collapse)) - lg(b0)) / np.log(a.g0)
            ks = (lg(rate(a.probe_s, e, collapse)) - lg(b0)) / a.s0
            K[e] = (kg, ks)
            n = count(e, collapse)
            # each event type counts by its share of ERA5's new structures in the node (a relative miss of the rare
            # type matters less) and by how many ERA5 events the node has
            share = a.mass_weight if e == "mass" else t / np.maximum(tot, 1e-12)
            w = share * n / (n + a.n_target)
            res = res + w * (lg(b0) + kg * Ug + ks * Ss - lg(t)) ** 2
        res = np.broadcast_to(res, (len(U), len(S)) + res.shape[2:])
        iu, js = np.unravel_index(res.reshape(len(U) * len(S), -1).argmin(0), (len(U), len(S)))
        shape = res.shape[2:]
        return np.exp(U[iu].reshape(shape)), S[js].reshape(shape), K

    g_full, s_full, K = fit(False)
    g_lat, s_lat, _ = fit(True)
    n = np.array(r["truth"]["n"]) + np.array(r["truth"]["n_split"])
    w = n / (n + a.n0)
    g = np.exp(w * np.log(g_full) + (1 - w) * np.log(np.broadcast_to(g_lat, g_full.shape)))
    st = w * s_full + (1 - w) * np.broadcast_to(s_lat, s_full.shape)
    names = [f"{f} n{b[0]}-{b[1]}" for b in BANDS for f, _ in FIELDS]
    for bi in range(len(BANDS)):
        for fi in range(len(FIELDS)):
            print(f"{FIELDS[fi][0]} n{BANDS[bi][0]}-{BANDS[bi][1]}: lat-only g {np.round(g_lat[bi, fi, :, 0, 0], 2).tolist()}"
                  f" s {np.round(s_lat[bi, fi, :, 0, 0], 2).tolist()}; K_g{ev} "
                  f"{[np.round(K[e][0][bi, fi].mean((1, 2)), 2).tolist() for e in ev]} K_s "
                  f"{[np.round(K[e][1][bi, fi].mean((1, 2)), 2).tolist() for e in ev]}")
    spec = {"cover": "state", "bands": BANDS, "fields": [f for _, f in FIELDS], "lat_nodes": meta["lat_nodes"],
            "ro_nodes": meta["ro_nodes"], "stab_nodes": meta["stab_nodes"], "env_n": 12, "gains": g.tolist(),
            "stim": st.tolist(),
            "calibrated_on": {"run": a.run, "base": a.base, "probe": a.probe, "g0": a.g0, "probe_s": a.probe_s,
                              "s0": a.s0, "target": "zigzag " + " + ".join(ev), "mass_weight": a.mass_weight,
                              "names": names}}
    json.dump(spec, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--run", required=True)
    m.add_argument("--variants", nargs="+", required=True)
    m.add_argument("--level", type=float, default=1.0)
    m.add_argument("--t0", type=int, default=2, help="first day index whose births count")
    m.add_argument("--c", type=float, default=0.5, help="topological mass: persistence threshold in band std")
    m.add_argument("--law", default="runs/topo/law.arg")
    m.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    s = sub.add_parser("solve")
    s.add_argument("--run", required=True)
    s.add_argument("--base", required=True)
    s.add_argument("--probe", required=True)
    s.add_argument("--g0", type=float, required=True)
    s.add_argument("--g-min", type=float, default=0.1)
    s.add_argument("--g-max", type=float, default=6.0)
    s.add_argument("--n0", type=float, default=20.0, help="ERA5 births in a node at which its own gain gets half weight")
    s.add_argument("--out", required=True)
    s2 = sub.add_parser("solve2")
    s2.add_argument("--run", required=True)
    s2.add_argument("--base", required=True)
    s2.add_argument("--probe", required=True, help="spontaneous probe (gain g0)")
    s2.add_argument("--g0", type=float, required=True)
    s2.add_argument("--probe-s", required=True, help="stimulated probe (stim s0)")
    s2.add_argument("--s0", type=float, required=True)
    s2.add_argument("--g-min", type=float, default=1 / 3)
    s2.add_argument("--g-max", type=float, default=3.0)
    s2.add_argument("--s-max", type=float, default=1.5)
    s2.add_argument("--n0", type=float, default=20.0)
    s2.add_argument("--n-target", type=float, default=5.0, help="ERA5 events in a node at which its target gets half weight")
    s2.add_argument("--ridge", type=float, default=0.02)
    s2.add_argument("--mass-weight", type=float, default=0.0, help="weight of the topological-mass target (0: off)")
    s2.add_argument("--out", required=True)
    a = ap.parse_args()
    {"measure": measure, "solve": solve, "solve2": solve2}[a.cmd](a)


if __name__ == "__main__":
    main()
