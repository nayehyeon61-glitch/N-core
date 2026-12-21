"""Life cycles of the structures by H0 zigzag persistence over time (design.md §65.13; ``zigzag_h0``).

감자 (12-21 22:47 KST): the topology in time and its inclusion relations should be applied as well. For each forecast
(and for ERA5 over the same days) and each band field the regions X_t = {f_t ≤ −L} (lows) and {−f_t ≤ −L} (highs),
L = ``--level`` × the median spatial std of the ERA5 band field, are joined day to day by X_t ⊂ X_t ∪ X_{t+1} ⊃ X_{t+1}.
Per latitude belt of the birth vertex: births (a region with no ancestor), splits, deaths (a region with no
descendant), merges per day, and the lifetimes of the bars born after the first day.

    python -I scripts/topo/zigzag.py --worlds runs/topo/e12:truth runs/topo/e12:ip8 runs/topo/e12cmap:cmap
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
from ncore.manifold.persistence import zigzag_h0  # noqa: E402
from cmap_calib import BANDS  # noqa: E402

BELTS = {"0-30": (0, 30), "30-60": (30, 60), "60-90": (60, 91)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", nargs="+", required=True)
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--law", default="runs/topo/law.arg")
    ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
    ap.add_argument("--out", default="runs/topo/zigzag.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 2)))
    from ncore.forecast import Forecaster
    from ph_bands import law_kw
    fc = Forecaster(a.data, {"law": "core:" + json.dumps(law_kw(a.law))})
    model = fc.models["law"]
    pi, remap, mesh = model.core.pi, model.remap, model.mesh
    E = np.asarray(mesh.edges)
    xyz = np.asarray(mesh.xyz, dtype=float)
    lat = np.rad2deg(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    fwd, inv, deg = pi.fwd.double(), pi.inv.double(), pi.deg
    masks = [((deg >= lo) & (deg <= hi)).double() for lo, hi in BANDS]
    rdt = (remap.to_mesh_S if remap.sparse else remap.to_mesh_T).dtype

    def band_fields(x):
        c = remap.scalar_to_mesh(torch.as_tensor(np.asarray(x), dtype=rdt)).double() @ fwd
        return [((c * mk) @ inv).numpy() for mk in masks]

    sig, out = {}, {}
    for spec in a.worlds:
        run, v = spec.rsplit(":", 1)
        T = np.load(os.path.join(run, "truth.fields.npy"), mmap_mode="r")
        X = np.asarray(T)[:, None] if v == "truth" else np.load(os.path.join(run, f"{v}.fields.npy"), mmap_mode="r")
        N, M, D = X.shape[:3]
        res = {}
        for fi, fname in enumerate(("z500", "t850")):
            for bi, band in enumerate(BANDS):
                key = f"{fname} n{band[0]}-{band[1]}"
                if key not in sig:
                    sig[key] = float(np.median(band_fields(np.asarray(T[:, :, fi]).reshape(-1, *T.shape[-2:]))[bi].std(-1)))
                L = a.level * sig[key]
                st = {b: {"birth": 0, "split": 0, "death": 0, "merge": 0, "life": [], "alive": 0} for b in BELTS}
                for i in range(N):
                    for m in range(M):
                        xb = band_fields(np.asarray(X[i, m, :, fi]))[bi]  # [D, V]
                        for sgn in (1.0, -1.0):
                            for bar in zigzag_h0(sgn * xb, E, -L):
                                belt = next(b for b, (lo, hi) in BELTS.items() if lo <= abs(lat[bar["vertex"]]) < hi)
                                s = st[belt]
                                s["alive"] += (D if bar["death"] is None else bar["death"] + 1) - bar["birth"]
                                if bar["how"] in ("birth", "split"):
                                    s[bar["how"]] += 1
                                if bar["end"] in ("death", "merge"):
                                    s[bar["end"]] += 1
                                if bar["how"] == "birth" and bar["death"] is not None:
                                    s["life"].append(bar["death"] - bar["birth"] + 1)
                runs = N * M * (D - 1)
                for b, s in st.items():
                    life = np.array(s["life"]) if s["life"] else np.zeros(1)
                    r = {k: s[k] / runs for k in ("birth", "split", "death", "merge")}
                    r.update(alive=s["alive"] / (N * M * D), life_mean=float(life.mean()),
                             life_1day=float((life == 1).mean()), n_life=len(s["life"]))
                    res[f"{key} {b}"] = r
                    print(f"{v:6s} {key} {b}: per day births {r['birth']:.2f} splits {r['split']:.2f} deaths "
                          f"{r['death']:.2f} merges {r['merge']:.2f} | alive {r['alive']:.1f} | life of births "
                          f"{r['life_mean']:.2f} d, one-day {100 * r['life_1day']:.0f} %", flush=True)
        out[v] = res
    old = json.load(open(a.out)) if os.path.exists(a.out) else {}
    old.update(out)
    old["_meta"] = {"level": a.level, "sigma": sig}
    json.dump(old, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
