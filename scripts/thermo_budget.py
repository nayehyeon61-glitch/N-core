"""First- and second-law budget of the column physics on ERA5 states (design.md §17).

Applies the fibre physics once (one IMEX sub-step) to ERA5 initial states and reports global means of the
frictional dissipation that reappears as heat (Gay-Balmaz & Yoshimura 2019), the rain-process dissipation and the
entropy productions of friction, rain and phase change (Gay-Balmaz 2019), with the precipitation for scale.

    python -I scripts/thermo_budget.py --data data/era5_5p625_daily --year 2018 --n-ics 16 \
        --out docs/results/papers/thermo_budget_2018.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.data.era5 import VARS, ERA5Pairs  # noqa: E402
from ncore.model import RiemannianGCM  # noqa: E402
from ncore.physics import daily_insolation  # noqa: E402

DEFAULT = {"bl_scalars": False, "convection": True, "condensation": True, "radiation": False, "entrainment": 3e-4,
           "dissipative_heating": True, "rain_friction": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625_daily")
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--n-ics", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--substeps", type=int, default=16)
    ap.add_argument("--column-physics", default=json.dumps(DEFAULT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    ds = ERA5Pairs(a.data, [a.year], horizon=0, extra=("sp", "t2m"))
    t_ref = np.load(os.path.join(a.data, "2015", "t.npy"), mmap_mode="r")[::40].mean(axis=(0, 2, 3))
    opts = json.loads(a.column_physics)
    model = RiemannianGCM(ds.levels, ds.lat, ds.lon, step_hours=ds.step_hours, n_substeps=a.substeps, t_ref=t_ref,
                          vertical="sigma", orography=ds.orog, column_physics=opts, lsm=ds.lsm).eval()
    dt = model.step_seconds / a.substeps
    area = model.core.ops.mass.to(torch.float64)
    area = area / area.sum()
    keys = ["dissipation", "entropy_production_friction", "rain_dissipation", "entropy_production_rain",
            "entropy_production_phase", "entropy_production_phase_subgrid", "conv_precip", "ls_precip", "stress"]
    acc = {k: 0.0 for k in keys}
    n = 0
    ics = np.linspace(0, len(ds) - 1, a.n_ics).astype(int)
    with torch.no_grad():
        for chunk in np.array_split(ics, max(1, len(ics) // a.batch)):
            b = [ds[int(i)] for i in chunk]
            x = {v: torch.stack([s_[v][0] for s_ in b]) for v in (*VARS, "sp", "t2m")}
            times = torch.stack([s_["time"][0] for s_ in b])
            s = model.encode(x)
            bc = {"ts": model.column.surface_temperature(model.remap.scalar_to_mesh(x["t2m"])),
                  "insolation": daily_insolation(model.mesh_lat, times)}
            _, fl = model.column(s, dt, bc)
            for k in keys:
                if k not in fl:
                    continue
                f = fl[k].double()
                if k == "stress":
                    f = f.norm(dim=-1)
                acc[k] += float((f * area).sum(-1).sum())
            n += len(chunk)
    res = {k: v / n for k, v in acc.items()}
    res["precip_mm_day"] = (res["conv_precip"] + res["ls_precip"]) * 86400
    res["n_ics"] = n
    res["dt_s"] = dt
    res["options"] = opts
    for k, v in res.items():
        print(f"{k:<36} {v}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
