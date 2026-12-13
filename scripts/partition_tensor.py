"""Tensor (metric) partitions: a cell gets a shape as well as a size (design.md §30).

A scalar density ρ says how large a cell is. A metric M = ρ Â also says in which direction it is short. Two sources
of the direction part Â are built here on the icosahedral level-4 budget of vertices:

  residual   the structure tensor ⟨∇D ⊗ ∇D⟩ of the core's one-day residual D: short edges along the direction in
             which the error varies fastest (the density stays that of the static partition of §29)
  terrain    a virtual third dimension z = α h (h the terrain height): the metric g = P + α²∇h ⊗ ∇h of the lifted
             surface. "dz" uses g for size and shape (uniform on the lifted surface); "static+terrain" keeps the
             static density and takes only the shape from g

``metric_partition`` moves the vertices towards equal edge lengths in M and flips edges where the connectivity has to
change; ``--also`` measures how uniform other partitions are in the residual's metric.

    python scripts/partition_tensor.py --samples runs/pifield/samples.pt --data data/era5_5p625_daily \\
        --static docs/results/partition/warp_p033.npz --out runs/partition/tensor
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
from ncore.manifold.operators import ManifoldOperators  # noqa: E402
from ncore.manifold.partition import (  # noqa: E402
    ShapeField, SmoothDensity, TabulatedDensity, cvt_partition, embedding_metric, icosahedral_points, metric_partition,
    quality, save_partition,
)
from ncore.manifold.remap import LatLonRemap  # noqa: E402


def structure_tensor(D: torch.Tensor, mesh: SphereMesh) -> np.ndarray:
    """⟨∇D ⊗ ∇D⟩ [V, 3, 3] of samples D [T, P, V] (P = 2L + 1: ζ and T on L layers, ln pₛ), each component in units
    of its own mean square and the three fields weighted alike, as the density of §29."""
    ops = ManifoldOperators(mesh, dtype=torch.float32, poisson=False)
    w = ops.mass / ops.mass.sum()
    T, P, V = D.shape
    L = (P - 1) // 2
    sc = ((D**2) * w).sum(-1).mean(0)
    coords = [torch.as_tensor(mesh.xyz[:, k] / mesh.radius, dtype=torch.float32) for k in range(3)]
    G = torch.zeros(3, V, 3, 3)
    for i in range(0, T, 32):
        g = torch.stack([ops.grad_dot(D[i:i + 32], c) for c in coords], -1) / sc.sqrt()[None, :, None, None]   # [B, P, V, 3]
        gg = g[..., :, None] * g[..., None, :]
        for k, sl in enumerate((slice(0, L), slice(L, 2 * L), slice(2 * L, P))):
            G[k] += gg[:, sl].mean(1).sum(0)
    G = G / T
    return (G / G.diagonal(dim1=-2, dim2=-1).sum(-1).mul(w).sum(-1)[:, None, None, None]).mean(0).double().numpy()


def direction_stats(shape: ShapeField, lat_bands=((-90, -65), (-65, -40), (-40, -20), (-20, 20), (20, 40), (40, 65), (65, 90))):
    """Mean length ratio and the share of it that is north–south refinement, by latitude band (equal-area points)."""
    q = shape.points
    lat = np.degrees(np.arcsin(q[:, 2]))
    north = np.stack([-q[:, 2] * q[:, 0], -q[:, 2] * q[:, 1], 1 - q[:, 2] ** 2], 1)
    north /= np.maximum(np.linalg.norm(north, axis=1, keepdims=True), 1e-12)
    east = np.cross(north, q)
    nn = np.einsum("ni,nij,nj->n", north, shape.tensors, north)
    ee = np.einsum("ni,nij,nj->n", east, shape.tensors, east)
    return {"ratio_mean": round(float(shape.ratio.mean()), 3), "share_ratio_gt_1p3": round(float((shape.ratio > 1.3).mean()), 3),
            "bands_ratio": [round(float(shape.ratio[(lat >= a) & (lat < b)].mean()), 2) for a, b in lat_bands],
            "bands_north_over_east": [round(float(np.sqrt(nn / ee)[(lat >= a) & (lat < b)].mean()), 2) for a, b in lat_bands]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="residual samples of scripts/pi_field_fit.py collect")
    ap.add_argument("--data", required=True, help="ERA5 daily directory (static.npz: terrain)")
    ap.add_argument("--static", required=True, help="the static partition of §29 (its density and its vertices are the start)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--cap", type=float, default=1.5, help="largest length ratio of a cell")
    ap.add_argument("--contrast", type=float, default=2.4, help="largest max ρ / min ρ of the virtual-dz density")
    ap.add_argument("--lmax-terrain", type=int, default=12)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--also", nargs="*", default=[], help="name=partition.npz: measured in the residual's metric as well")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    t0 = time.time()
    base = SphereMesh.icosahedral(a.level)
    xyz0, faces0 = base.xyz / base.radius, np.asarray(base.faces)
    mass = np.asarray(base.mass, dtype=np.float64)
    zs = np.load(a.static)
    rho_static = SmoothDensity(zs["coef"], int(zs["lmax"]))
    tab_static = TabulatedDensity(rho_static)
    report = {}

    def log(msg):
        print(f"[{round(time.time() - t0):4d} s] {msg}", flush=True)

    def write(name, tab, shape, start, start_faces):
        x, f = metric_partition(tab, shape, start, start_faces, iters=a.iters)
        report[name] = quality(SphereMesh.from_simplicial(x, f, base.radius), tab, shape)
        report[name]["moved_from_start_km"] = round(float(np.linalg.norm(x - start, axis=1).mean() * base.radius / 1e3), 1)
        save_partition(os.path.join(a.out, name + ".npz"), x, f)
        log(f"{name}: {json.dumps(report[name])}")

    # 1. direction from the residual's structure tensor, size from the static density
    smp = torch.load(a.samples, weights_only=False)
    S = structure_tensor(torch.cat(smp["D"], 0).float(), base)
    del smp
    shape_res = ShapeField.fit(xyz0, S, mass, lmax=6, cap=a.cap, by_trace=True)
    report["shape_residual"] = direction_stats(shape_res)
    log(f"shape_residual {json.dumps(report['shape_residual'])}")
    report["uniform"] = quality(base, tab_static, shape_res)
    for item in [f"static={a.static}", *a.also]:
        nm, path = item.split("=", 1)
        z = np.load(path)
        report[nm] = quality(SphereMesh.from_simplicial(z["xyz"], z["faces"], base.radius), tab_static, shape_res)
        log(f"{nm}: {json.dumps(report[nm])}")
    write("tensor_res", tab_static, shape_res, zs["xyz"], zs["faces"])

    # 2. the virtual third dimension z = α h
    st = np.load(os.path.join(a.data, "static.npz"))
    remap = LatLonRemap(base, np.asarray(st["lat"]), np.asarray(st["lon"]))
    h = remap.scalar_to_mesh(torch.as_tensor(st["geopotential_at_surface"], dtype=torch.float32)).double().numpy() / 9.80665
    H = embedding_metric(xyz0, faces0, [h], [1.0]) - embedding_metric(xyz0, faces0, [], [])     # ∇h ⊗ ∇h, m² per radian²
    P0 = embedding_metric(xyz0, faces0, [], [])
    contrast_of = lambda al, n: (lambda s: float(s.area.max() / s.area.min()))(
        ShapeField.fit(xyz0, P0 + al**2 * H, mass, lmax=a.lmax_terrain, cap=a.cap, samples=n))
    # α by bisection on the contrast of the smoothed density. Start low: for a very large α the truncated harmonic
    # series of α²∇h⊗∇h overshoots between the mountains and the smoothed tensor is no longer positive there.
    lo, hi = 0.0, 0.5 / float(np.sqrt(np.einsum("nii->n", H).max()))
    while contrast_of(hi, 20_000) < a.contrast:
        lo, hi = hi, 2 * hi
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if contrast_of(mid, 20_000) < a.contrast else (lo, mid)
    alpha = 0.5 * (lo + hi)
    shape_dz = ShapeField.fit(xyz0, P0 + alpha**2 * H, mass, lmax=a.lmax_terrain, cap=a.cap)
    report["shape_terrain"] = {**direction_stats(shape_dz), "alpha_radian_per_m": alpha,
                               "one_km_of_height_counts_as_km": round(alpha * 1e3 * base.radius / 1e3, 1),
                               "density_max_over_min": round(float(shape_dz.area.max() / shape_dz.area.min()), 3)}
    log(f"shape_terrain {json.dumps(report['shape_terrain'])}")
    tab_dz = shape_dz.density()
    start, start_faces = cvt_partition(tab_dz, start=icosahedral_points(a.level)[0], iters=300)
    report["dz_terrain_isotropic"] = quality(SphereMesh.from_simplicial(start, start_faces, base.radius), tab_dz, shape_dz)
    save_partition(os.path.join(a.out, "dz_terrain_isotropic.npz"), start, start_faces)
    log(f"dz_terrain_isotropic: {json.dumps(report['dz_terrain_isotropic'])}")
    write("dz_terrain", tab_dz, shape_dz, start, start_faces)
    write("tensor_terrain", tab_static, shape_dz, zs["xyz"], zs["faces"])
    np.savez(os.path.join(a.out, "fields.npz"), structure_tensor=S, height=h, points=shape_res.points[::10],
             ratio_residual=shape_res.ratio[::10], ratio_terrain=shape_dz.ratio[::10], density_dz=shape_dz.area[::10])
    json.dump(report, open(os.path.join(a.out, "quality.json"), "w"), indent=1)
    log("tensor-done")


if __name__ == "__main__":
    main()
