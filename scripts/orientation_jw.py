"""The Jablonowski–Williamson steady state (design.md §44) on several orientations of the mesh (§51): how much of the
grid-seeded departure survives the average over orientations.

    python scripts/orientation_jw.py OUT.json [--days 10] [--world cored] [--design docs/results/group/orientations.json]

Runs the steady jet on the default orientation, on the designed orientations (K = 4) and on random ones, reads each
day's surface pressure on a common 2° grid (linear interpolation on each mesh) and reports the rms departure from
1000 hPa of single runs and of the averages, and the zonal wavenumber amplitudes (35–55°N) of each."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    import torch
    from dual_consistency import edge_line_average, east_north, jw_fields
    from ncore.dynamics.sigma_dual import SigmaDualState
    from ncore.forecast import Forecaster, core_d
    from ncore.manifold.symmetry import interpolate_vertex_field

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt, it = {}, iter(sys.argv[1:])
    for x in it:
        if x.startswith("--"):
            opt[x[2:]] = next(it)
    days = int(opt.get("days", 10))
    design = json.load(open(opt.get("design", "docs/results/group/orientations.json")))
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    runs = {"default": [0.0, 0.0, 0.0]}
    for k, rv in enumerate(design["4"]["rotvec"][1:]):
        runs[f"design{k + 1}"] = rv
    from scipy.spatial.transform import Rotation
    for k, rv in enumerate(Rotation.random(3, random_state=11).as_rotvec().tolist()):
        runs[f"random{k + 1}"] = rv
    glat = np.radians(np.arange(-89.0, 90.0, 2.0))
    glon = np.radians(np.arange(0.0, 360.0, 2.0))
    LA, LO = np.meshgrid(glat, glon, indexing="ij")
    pts = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
    gw = np.cos(LA).ravel() / np.cos(LA).sum()
    fields = {}
    for name, rv in runs.items():
        spec = {**core_d(), "mesh_orientation": rv}
        fc = Forecaster("data/era5_5p625_daily", {name: "core:" + json.dumps(spec)})
        core = fc.models[name].core
        if hasattr(core, "reset_partner"):
            core.reset_partner()
        mesh = core.ops.mesh
        xyz = np.asarray(mesh.xyz, dtype=np.float64)
        lat, lon, east, north = east_north(xyz)
        sig = core.sigma.double().numpy()
        u0, t0, phis = jw_fields(lat[None], sig[:, None])
        core.orography.copy_(torch.as_tensor(phis[0], dtype=core.orography.dtype))
        V, L = len(lat), len(sig)
        ue = edge_line_average(core.dual, sig, lambda la, et, lo: jw_fields(la, et)[0])
        s = SigmaDualState(torch.as_tensor(ue, dtype=torch.float32)[None], torch.as_tensor(t0, dtype=torch.float32)[None],
                           torch.zeros(1, L, V), torch.full((1, V), float(np.log(1e5))))
        daily = []
        t_b = time.time()
        with torch.no_grad():
            for d in range(1, days + 1):
                s = core.integrate(s, 86400.0, 16)
                ps = np.exp(s.lnps[0].double().numpy()) / 100 - 1000.0
                daily.append(interpolate_vertex_field(xyz, mesh.faces, ps, pts))
        fields[name] = np.array(daily)  # [days, N]
        print(name, f"{time.time() - t_b:.0f} s", "rms d5/7/10",
              [round(float(np.sqrt((fields[name][d - 1] ** 2 * gw).sum())), 3) for d in (5, 7, days)], flush=True)

    def rms(f):
        return [float(np.sqrt((f[d] ** 2 * gw).sum())) for d in range(days)]

    def zonal(f):
        g = f.reshape(len(glat), len(glon))
        band = (np.degrees(glat) >= 35) & (np.degrees(glat) <= 55)
        c = np.fft.rfft(g[band], axis=1) / len(glon) * 2
        return np.abs(c[:, 1:13]).mean(0).tolist()

    sets = {"default": ["default"], "design4": ["default", "design1", "design2", "design3"],
            "random4": ["default", "random1", "random2", "random3"]}
    out = {"days": days, "runs": runs, "single_rms": {n: rms(f) for n, f in fields.items()}, "mean_rms": {},
           "mean_zonal_d7": {}, "mean_zonal_dlast": {}}
    for k, names in sets.items():
        m = np.mean([fields[n] for n in names], 0)
        out["mean_rms"][k] = rms(m)
        out["mean_zonal_d7"][k] = zonal(m[min(6, days - 1)])
        out["mean_zonal_dlast"][k] = zonal(m[-1])
        print(k, "rms of mean d3/5/7/10", [round(out["mean_rms"][k][d - 1], 3) for d in (3, 5, 7, days)],
              "zonal m1..8 at d7", [round(x, 3) for x in out["mean_zonal_d7"][k][:8]], flush=True)
    json.dump(out, open(args[0], "w"))


if __name__ == "__main__":
    main()
