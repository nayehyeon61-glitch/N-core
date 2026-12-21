"""Non-isotropic persistent homology of the space–time structure clouds (design.md §65.13).

After Grande & Schaub, "Non-isotropic Persistent Homology: Leveraging the Metric Dependency of PH" (LoG 2023): the
persistence of a point cloud depends on the metric; stretching the metric along a direction u by a factor s and
measuring how much the death times move (optimal transport of the death distributions, multiplicative shift) gives
the preferred orientations of the cloud.

Here the cloud is space–time: the centres of the structures of a band field (the vertices where the bars of the
lower-star diagram are born: lows, and separately highs, above the threshold of ``cmap_calib``) of every day of one
forecast (or of ERA5 over the same days), in a latitude belt, as points (x, y, τ) = (a cos φ̄ Δλ, a Δφ, c₀ t)
(longitude periodic). Its H0 deaths under the Vietoris–Rips filtration are the edge lengths of its minimum spanning
tree. Stretching along u_v ∝ (v, 0, c₀) (a structure moving zonally at v km/day) lengthens exactly the edges that join
a structure to itself on the next day if it moves at v: the velocity whose stretch moves the deaths most is the
space–time direction of the tracks (how the structures move under the rotation of the Earth and the flow), the size of
that shift says how much of the cloud lies on such tracks (temporal coherence), and the same in the (x, y) plane gives
the spatial orientation (tilt, zonal elongation).

    python -I scripts/topo/niph.py --worlds runs/topo/e12:truth runs/topo/e12:ip8 runs/topo/e12cmap:cmap
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ncore.manifold.persistence import diagram  # noqa: E402
from cmap_calib import BANDS  # noqa: E402

A = 6371.0
C0 = 500.0  # km per day of time
VEL = np.arange(-1500, 1501, 100.0)  # km/day, zonal
ANG = np.deg2rad(np.arange(0, 180, 15.0))  # orientation in the (x, y) plane, from east, anticlockwise
BELTS = {"30-60": (30, 60), "0-30": (0, 30)}


def deaths(P, lat0, u=None, s=2.0):
    """H0 deaths (MST edge lengths) of the space–time cloud P [n, 3] = (λ rad, φ rad, t day), with the metric stretched
    by ``s`` along the unit vector ``u`` of (x, y, τ)."""
    dl = (P[:, None, 0] - P[None, :, 0] + np.pi) % (2 * np.pi) - np.pi
    D = np.stack([A * np.cos(np.deg2rad(lat0)) * dl, A * (P[:, None, 1] - P[None, :, 1]),
                  C0 * (P[:, None, 2] - P[None, :, 2])], -1)
    if u is not None:
        D = D + (s - 1) * (D @ u)[..., None] * u
    d = np.sqrt((D ** 2).sum(-1)) + 1e-9
    np.fill_diagonal(d, 0)
    return np.sort(minimum_spanning_tree(d).data)


def shift(base, other):
    """Multiplicative shift of the death distribution (1-D optimal transport = matching of quantiles)."""
    q = np.linspace(0.05, 0.95, 19)
    return float(np.exp(np.mean(np.log(np.quantile(other, q) / np.quantile(base, q)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="+", required=True, help="run_dir:variant (variant 'truth' = ERA5 of that run)")
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--out", default="runs/topo/niph.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    from ncore.forecast import Forecaster
    from ph_bands import law_kw
    fc = Forecaster(a.data, {"law": "core:" + json.dumps(law_kw(a.law))})
    model = fc.models["law"]
    pi, remap, mesh = model.core.pi, model.remap, model.mesh
    E = np.asarray(mesh.edges)
    xyz = np.asarray(mesh.xyz, dtype=float)
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    lat_mesh, lon_mesh = np.rad2deg(np.arcsin(xyz[:, 2])), np.arctan2(xyz[:, 1], xyz[:, 0])
    fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg
    masks = [((deg >= lo) & (deg <= hi)).double() for lo, hi in BANDS]
    rdt = (remap.to_mesh_S if remap.sparse else remap.to_mesh_T).dtype
    out, thr = {}, {}

    def band_fields(x):  # [n, H, W] → [bands][n, V]
        c = remap.scalar_to_mesh(torch.as_tensor(np.asarray(x), dtype=rdt)).double() @ fwd
        return [((c * mk) @ inv).numpy() for mk in masks]

    for spec in a.worlds:
        run, v = spec.rsplit(":", 1)
        T = np.load(os.path.join(run, "truth.fields.npy"), mmap_mode="r")  # [N, D, K, H, W]
        if v == "truth":
            X = np.asarray(T)[:, None]  # [N, 1, D, K, H, W]
        else:
            X = np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")
        N, M, D = X.shape[:3]
        res = {}
        for fi, fname in enumerate(("z500", "t850")):
            for bi, band in enumerate(BANDS):
                key = f"{fname} n{band[0]}-{band[1]}"
                if key not in thr:
                    tb = band_fields(np.asarray(T[:, :, fi]).reshape(-1, *T.shape[-2:]))[bi]
                    thr[key] = a.c * float(np.median(tb.std(-1)))
                curves = {b: {"vel": [], "ang": [], "n": []} for b in BELTS}
                for i in range(N):
                    for m in range(M):
                        xb = band_fields(np.asarray(X[i, m, :, fi]))[bi]  # [D, V]
                        pts = {(sgn, hemi, b): [] for sgn in (1.0, -1.0) for hemi in (1, -1) for b in BELTS}
                        for d in range(D):
                            for sgn in (1.0, -1.0):
                                Dg, pr = diagram(torch.as_tensor(xb[d]), E, sgn)
                                p = (Dg[:, 1] - Dg[:, 0]).numpy()
                                for j in np.where(p > thr[key])[0]:
                                    vtx = int(pr[j, 0])
                                    la = lat_mesh[vtx]
                                    for b, (lo, hi) in BELTS.items():
                                        if lo <= abs(la) < hi:
                                            pts[(sgn, int(np.sign(la) or 1), b)].append(
                                                (lon_mesh[vtx], np.deg2rad(la), d))
                        for (sgn, hemi, b), P in pts.items():
                            if len(P) < 12:
                                continue
                            P = np.array(P)
                            lat0 = (BELTS[b][0] + BELTS[b][1]) / 2
                            base = deaths(P, lat0)
                            vel = [shift(base, deaths(P, lat0, np.array([vv, 0, C0]) / np.hypot(vv, C0))) for vv in VEL]
                            ang = [shift(base, deaths(P, lat0, np.array([np.cos(t), np.sin(t) * hemi, 0.0])))
                                   for t in ANG]  # angles mirrored in the south: + = poleward tilt to the east
                            curves[b]["vel"].append(vel)
                            curves[b]["ang"].append(ang)
                            curves[b]["n"].append(len(P) / D)
                for b in BELTS:
                    if not curves[b]["vel"]:
                        continue
                    cv, ca = np.mean(curves[b]["vel"], 0), np.mean(curves[b]["ang"], 0)
                    res[f"{key} {b}"] = {"vel": cv.round(4).tolist(), "ang": ca.round(4).tolist(),
                                         "v_peak": float(VEL[cv.argmax()]), "shift_peak": float(cv.max()),
                                         "shift_min": float(cv.min()), "ang_peak": float(np.rad2deg(ANG[ca.argmax()])),
                                         "aniso": float(ca.max() / ca.min()), "per_day": float(np.mean(curves[b]["n"]))}
                    r = res[f"{key} {b}"]
                    print(f"{v:6s} {key} {b}: track velocity {r['v_peak']:+.0f} km/day (shift {r['shift_peak']:.3f},"
                          f" min {r['shift_min']:.3f}), orientation {r['ang_peak']:.0f}° aniso {r['aniso']:.3f},"
                          f" {r['per_day']:.1f} structures/day", flush=True)
        out[v] = res
    old = json.load(open(a.out)) if os.path.exists(a.out) else {}
    old.update(out)
    json.dump(old, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
