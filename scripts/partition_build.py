"""Build non-uniform partitions of the sphere (design.md §29).

  static    one partition from the stored one-day residuals: ρ ∝ (mean squared residual)^power
  state     one partition per date from the monitor operator (scripts/partition_monitor.py): ρ = G(x₀)

Each partition is written as OUT/NAME.npz (unit vertices, faces, the density's harmonic coefficients) and read by
``RiemannianGCM(partition=...)``; ``--cvt`` also writes the Voronoi/Delaunay version, whose connectivity changes.

    python scripts/partition_build.py static --samples runs/pifield/samples.pt --out runs/partition
    python scripts/partition_build.py state --monitor runs/partition/monitor/monitor_operator.pt \\
        --data data/era5_5p625_daily --dates 2018-01-01 2018-03-12 --out runs/partition/state
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.manifold import SphereMesh  # noqa: E402
from ncore.manifold.monitor import MonitorOperator, density, eigenbasis  # noqa: E402
from ncore.manifold.operators import ManifoldOperators  # noqa: E402
from ncore.manifold.partition import (  # noqa: E402
    SmoothDensity, TabulatedDensity, cvt_partition, quality, save_partition, warp_partition,
)


def build(name, rho, out, level, cvt, lmax=10):
    """Partition for a density given at the vertices of the icosahedral mesh; returns its quality numbers."""
    base = SphereMesh.icosahedral(level)
    xyz0 = base.xyz / base.radius
    dens = SmoothDensity.fit(xyz0, np.asarray(rho, dtype=np.float64), np.asarray(base.mass, dtype=np.float64), power=1.0, lmax=lmax)
    tab = TabulatedDensity(dens)
    xyz, faces = warp_partition(tab, level=level)
    q = {"warp": quality(SphereMesh.from_simplicial(xyz, faces, base.radius), dens)}
    save_partition(os.path.join(out, f"{name}.npz"), xyz, faces, coef=dens.coef, lmax=dens.lmax)
    if cvt:
        x, fc = cvt_partition(tab, start=xyz, level=level)
        q["cvt"] = quality(SphereMesh.from_simplicial(x, fc, base.radius), dens)
        save_partition(os.path.join(out, f"{name}_cvt.npz"), x, fc, coef=dens.coef, lmax=dens.lmax)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("static", "state"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--cvt", action="store_true")
    ap.add_argument("--samples", help="static: residual samples of scripts/pi_field_fit.py collect")
    ap.add_argument("--power", type=float, default=1.0 / 3.0)
    ap.add_argument("--zonal", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--monitor", help="state: monitor_operator.pt of scripts/partition_monitor.py")
    ap.add_argument("--data", help="state: ERA5 daily directory")
    ap.add_argument("--dates", nargs="+", default=[])
    ap.add_argument("--static-too", action="store_true", help="state: also write the operator's own static density")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    base = SphereMesh.icosahedral(a.level)
    xyz0 = base.xyz / base.radius
    mass = np.asarray(base.mass, dtype=np.float64)
    report = {}
    if a.mode == "static":
        smp = torch.load(a.samples, weights_only=False)
        D = torch.cat(smp["D"], 0).double()
        w = torch.as_tensor(mass / mass.sum())
        L = (D.shape[1] - 1) // 2
        d2 = D**2 / ((D**2) * w).sum(-1).mean(0)[None, :, None]
        f = ((d2[:, :L].mean(1) + d2[:, L:2 * L].mean(1) + d2[:, 2 * L]) / 3).mean(0).numpy()
        dens = SmoothDensity.fit(xyz0, f, mass, power=a.power, lmax=6, zonal=a.zonal)
        name = a.name or f"static_p{round(100 * a.power):03d}{'_zonal' if a.zonal else ''}"
        t = time.time()
        report[name] = build(name, dens(xyz0), a.out, a.level, a.cvt, lmax=6)
        print(name, round(time.time() - t), "s", json.dumps(report[name]), flush=True)
    else:
        from ncore.forecast import CORE_E2, Forecaster
        from ncore.stochastic.pifield import PiField

        ck = torch.load(a.monitor, weights_only=False)
        arg = ck["args"]
        ops = ManifoldOperators(base, dtype=torch.float64)
        fwd, inv, deg = eigenbasis(ops, 20)
        fwd, inv, deg = fwd.float(), inv.float(), deg.long()
        w = (ops.mass / ops.mass.sum()).float()
        kw = json.loads(json.dumps(CORE_E2))
        kw.update(structure_preserving=True, conservation=[])
        fc = Forecaster(a.data, {"base": "core:" + json.dumps(kw)})
        model = fc.models["base"]
        x0, _ = fc.initial_state(a.dates)
        with torch.no_grad():
            X = PiField.pack(model.balance(model.encode(x0))).float()
            lat = torch.as_tensor(base.lat).float()
            feat = torch.cat([(X - ck["mean"]) / ck["std"], torch.sin(lat).expand(len(X), 1, -1),
                              torch.cos(lat).expand(len(X), 1, -1)], 1)
            net = MonitorOperator(feat.shape[1], arg["width"], arg["depth"], 20, arg["scale"], span=np.log(arg["ratio"]))
            net.load_state_dict(ck["state_dict"])
            rho = density(ck["s_static"][None] + net(feat, fwd, inv, deg), w, arg["ratio"]).numpy()
            rho_static = density(ck["s_static"], w, arg["ratio"]).numpy()
        todo = [(d, r) for d, r in zip(a.dates, rho)] + ([("static", rho_static)] if a.static_too else [])
        for d, r in todo:
            t = time.time()
            report[d] = build(d, r, a.out, a.level, a.cvt)
            report[d]["rho_min_max"] = [round(float(r.min()), 3), round(float(r.max()), 3)]
            print(d, round(time.time() - t), "s", json.dumps(report[d]), flush=True)
        np.savez(os.path.join(a.out, "densities.npz"), dates=np.array(a.dates), rho=rho, static=rho_static, lat=base.lat, lon=base.lon)
    json.dump(report, open(os.path.join(a.out, "quality.json"), "w"), indent=1)
    print("build-done", flush=True)


if __name__ == "__main__":
    main()
