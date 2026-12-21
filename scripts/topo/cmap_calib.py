"""Calibrate the PH creation map of the Π field per node of its cover (design.md §65.12).

``measure``: for ensemble runs of ``scripts/ito_exchange.py --save-fields z500 t850`` (``NAME.fields.npy`` [N, M, D, K,
H, W], ``truth.fields.npy``) the fields are put on the mesh and split into the bands of the map (the law's modes).
In each band the structures (lows and highs, lower-star persistence on the mesh, threshold ``--c`` × the median
spatial std of the ERA5 band field) are weighted by the partition of unity of the cover at their critical vertex
(|lat| node × season node of the valid day): the topological mass of a node is the sum of the weighted persistences.
The ratio members / ERA5 per node (summed over dates, members and leads) is what the map is calibrated on; the same
ratio of the band variance is kept as a check.

``solve``: from a base run (map gain g = 1, the fitted Π noise) and a probe run (gain g₀ everywhere) the response of
the squared ratio to g² is read per node, r²(g) = D + g² S (D: the core, the Itô kicks and the rest; S: what one unit
of Π creation leaves in the band), and g is chosen so that r = 1 (bounded to [0, g_max]). z500 sets the ζ gains,
t850 the T gains.

    python -I scripts/topo/cmap_calib.py measure --run runs/topo/cal17 --variants ip8 cm3
    python -I scripts/topo/cmap_calib.py solve --run runs/topo/cal17 --base ip8 --probe cm3 --g0 3 --out runs/topo/cmap1.json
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
from ncore.manifold.persistence import diagram  # noqa: E402
from ncore.stochastic.creation_map import CreationMap  # noqa: E402
from ph_bands import law_kw  # noqa: E402

BANDS = [[13, 20], [21, 30]]
FIELDS = (("z500", "zeta"), ("t850", "temp"))
LAT_NODES = [0, 30, 60, 90]


def setup(a):
    from ncore.forecast import Forecaster
    fc = Forecaster(a.data, {"law": "core:" + json.dumps(law_kw(a.law))})
    m = fc.models["law"]
    pi, remap, mesh = m.core.pi, m.remap, m.mesh
    cm = CreationMap(m.core, pi, {"bands": BANDS, "fields": [f for _, f in FIELDS], "lat_nodes": LAT_NODES})
    area = m.core.ops.mass.double()
    return pi, remap, np.asarray(mesh.edges), cm, area / area.sum()


def measure(a):
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    pi, remap, E, cm, area = setup(a)
    fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg
    masks = [((deg >= lo) & (deg <= hi)).double() for lo, hi in BANDS]
    rdt = (remap.to_mesh_S if remap.sparse else remap.to_mesh_T).dtype
    meta = json.load(open(os.path.join(a.run, "result.json")))["meta"]
    dates = [dt.date.fromisoformat(d) for d in meta["dates"]]
    T = np.load(os.path.join(a.run, "truth.fields.npy"))  # [N, D, K, H, W]
    N, D = T.shape[:2]
    leads = range(a.lead_from, min(D, a.leads))

    def bands_of(x):  # [n, H, W] → [bands][n, V]
        c = remap.scalar_to_mesh(torch.as_tensor(np.asarray(x), dtype=rdt)).double() @ fwd
        return [((c * mk) @ inv) for mk in masks]

    def node_mass(xb, w, thr):  # xb [n, V], w [n, nl, 2, V] → topological mass and variance per node [nl, 2]
        mass = torch.zeros(w.shape[1:3], dtype=torch.float64)
        for i in range(xb.shape[0]):
            for sign in (1.0, -1.0):
                Dg, pr = diagram(xb[i], E, sign)
                p = (Dg[:, 1] - Dg[:, 0])
                keep = p > thr
                if keep.any():
                    v = torch.as_tensor(pr[keep.numpy(), 0], dtype=torch.long)
                    mass += (w[i][..., v] * p[keep]).sum(-1)
        var = torch.einsum("nlsv,v,nv->ls", w, area, xb ** 2)
        return mass, var

    res = {}
    for fi, (fname, _) in enumerate(FIELDS):
        tb = {d: bands_of(T[:, d, fi]) for d in leads}
        for bi, band in enumerate(BANDS):
            thr = a.c * float(torch.cat([tb[d][bi] for d in leads]).std(-1).median())
            acc = {}
            for d in leads:
                doy = [(x + dt.timedelta(days=d + 1)).timetuple().tm_yday - 1 for x in dates]
                w = cm.weights(doy, N).double()  # [N, nl, 2, V]
                acc.setdefault("truth", [0, 0])
                m_, v_ = node_mass(tb[d][bi], w, thr)
                acc["truth"][0] += m_
                acc["truth"][1] += v_
                for name in a.variants:
                    X = np.load(os.path.join(a.run, f"{name}.fields.npy"), mmap_mode="r")  # [N, M, D, K, H, W]
                    Mm = X.shape[1]
                    xb = bands_of(np.asarray(X[:, :, d, fi]).reshape(-1, *X.shape[-2:]))[bi]
                    wm = w.repeat_interleave(Mm, 0)
                    m_, v_ = node_mass(xb, wm, thr)
                    acc.setdefault(name, [0, 0])
                    acc[name][0] += m_ / Mm
                    acc[name][1] += v_ / Mm
            for name in a.variants:
                r_m = (acc[name][0] / acc["truth"][0]).tolist()
                r_v = (acc[name][1] / acc["truth"][1]).sqrt().tolist()
                res.setdefault(name + a.tag, {}).setdefault(fname, {})[f"n{band[0]}-{band[1]}"] = {"topo": r_m, "amp": r_v}
                print(f"{name}{a.tag} {fname} n{band[0]}-{band[1]} (thr {thr:.3g}): topological mass ratio [lat node][summer, winter]",
                      " ".join(f"{LAT_NODES[l]}°:{r_m[l][0]:.2f}/{r_m[l][1]:.2f}" for l in range(len(LAT_NODES))),
                      "| amplitude", " ".join(f"{r_v[l][0]:.2f}/{r_v[l][1]:.2f}" for l in range(len(LAT_NODES))), flush=True)
    out = os.path.join(a.run, "cmap_measure.json")
    old = json.load(open(out)) if os.path.exists(out) else {}
    old.update(res)
    json.dump(old, open(out, "w"), indent=1)


def solve(a):
    res = json.load(open(os.path.join(a.run, "cmap_measure.json")))
    base, probe = res[a.base], res[a.probe]
    gains = []
    for bi, band in enumerate(BANDS):
        key = f"n{band[0]}-{band[1]}"
        gb = []
        for fname, _ in FIELDS:
            r1 = np.array(base[fname][key][a.measure]) ** 2
            r2 = np.array(probe[fname][key][a.measure]) ** 2
            S = (r2 - r1) / (a.g0 ** 2 - 1)
            Dd = r1 - S
            g2 = np.where(S > 1e-4, (1 - Dd) / np.maximum(S, 1e-4), np.where(r1 < 1, a.g0 ** 2, 0.0))
            g = np.sqrt(np.clip(g2, 0, a.g_max ** 2))
            gb.append(g.tolist())
            print(f"{fname} {key}: r(base) {np.sqrt(r1).round(2).tolist()} r(probe) {np.sqrt(r2).round(2).tolist()}"
                  f" S {S.round(3).tolist()} → gain {g.round(2).tolist()}")
        gains.append(gb)
    spec = {"bands": BANDS, "fields": [f for _, f in FIELDS], "lat_nodes": LAT_NODES, "gains": gains,
            "calibrated_on": {"run": a.run, "base": a.base, "probe": a.probe, "g0": a.g0, "measure": a.measure}}
    json.dump(spec, open(a.out, "w"), indent=1)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--run", required=True)
    m.add_argument("--variants", nargs="+", required=True)
    m.add_argument("--leads", type=int, default=5, help="last lead (days) of the window")
    m.add_argument("--lead-from", type=int, default=0, help="first lead index of the window (0 = day 1)")
    m.add_argument("--tag", default="", help="suffix of the result key (e.g. a lead window)")
    m.add_argument("--c", type=float, default=0.5)
    m.add_argument("--law", default="runs/topo/law.arg")
    m.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    s = sub.add_parser("solve")
    s.add_argument("--run", required=True)
    s.add_argument("--base", required=True)
    s.add_argument("--probe", required=True)
    s.add_argument("--g0", type=float, required=True)
    s.add_argument("--g-max", type=float, default=6.0)
    s.add_argument("--measure", choices=("topo", "amp"), default="topo")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"measure": measure, "solve": solve}[a.cmd](a)


if __name__ == "__main__":
    main()


def grid_conditions(u5, v5, t5, t8, lat_deg, q5=0.0, q8=0.0):
    """The state-cover conditions from pressure-level grid fields [n, H, W] (as the model takes them from its σ levels):
    Ro = ζ₅₀₀ sign φ / (2Ω max(|sin φ|, sin 15°)) and S = θe₅₀₀ − θe₈₅₀ (K). Kept on the grid; smooth them on the mesh."""
    from ncore.stochastic.creation_map import theta_e
    a, om = 6.371e6, 7.292e-5
    phi = np.deg2rad(np.asarray(lat_deg))[:, None]
    W = u5.shape[-1]
    dl = 2 * np.pi / W
    dvdl = (np.roll(v5, -1, -1) - np.roll(v5, 1, -1)) / (2 * dl)
    uc = u5 * np.cos(phi)
    dphi = np.gradient(phi[:, 0])
    duc = np.gradient(uc, axis=-2) / dphi[:, None]
    zeta = (dvdl - duc) / (a * np.cos(phi))
    f = 2 * om * np.maximum(np.abs(np.sin(phi)), np.sin(np.deg2rad(15)))
    ro = zeta * np.sign(np.sin(phi)) / f
    S = theta_e(t5, q5, 0.5) - theta_e(t8, q8, 0.85)
    return ro, S
