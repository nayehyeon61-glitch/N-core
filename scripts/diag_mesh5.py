"""Diagnose mesh-5 core blow-up: pure core from ERA5 2.8125° IC, track grid-scale growth.

mode=grid: model.forward each 6 h (re-encode from lat-lon grid, as in the experiment)
mode=mesh: integrate on the mesh continuously (no grid round trip)
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ncore.data.era5 import VARS, ERA5Pairs
from ncore.model import RiemannianGCM
from ncore.dynamics.primitive import KAPPA

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/user/data/era5_2p8125_6h")
ap.add_argument("--mesh", type=int, default=5)
ap.add_argument("--mode", default="mesh")
ap.add_argument("--ic", type=int, default=0)
ap.add_argument("--steps", type=int, default=28)
ap.add_argument("--substeps", type=int, default=12)
ap.add_argument("--tau", type=float, default=0.5)
ap.add_argument("--novadv", action="store_true")
ap.add_argument("--adjust", action="store_true")
ap.add_argument("--upwind", action="store_true")
ap.add_argument("--save-at", type=int, nargs="*", default=[])
ap.add_argument("--tag", default="x")
a = ap.parse_args()
torch.set_num_threads(4)
ds = ERA5Pairs(a.data, [2018], horizon=0)
ck = torch.load("/home/user/N-core/docs/results/hybrid_v1_checkpoint.pt", map_location="cpu")
t_ref = np.array(ck["meta"]["t_ref"])
m = RiemannianGCM(ds.levels, ds.lat, ds.lon, mesh_level=a.mesh, n_substeps=a.substeps, t_ref=t_ref,
                  hyperdiffusion_tau_h=a.tau, convective_adjustment=a.adjust, clip_q=a.adjust, upwind_boundary=a.upwind)
core = m.core
if a.novadv:
    core.include_vertical_advection = False
ops = core.ops
x = {v: ds[a.ic][v][:1].float() for v in VARS}
lat = ops.unit_xyz[:, 2].clamp(-1, 1).asin().rad2deg()
lon = torch.atan2(ops.unit_xyz[:, 1], ops.unit_xyz[:, 0]).rad2deg()
lev = ds.levels

def diag(s, h):
    T = s.temp[0]
    stab = KAPPA * T / core.p[:, None] - core._vmat(core.Dp, T)
    nun = int((stab < 0).sum())
    lapT = ops.laplacian(T) / ops.lambda_max   # grid-scale indicator (K)
    g = lapT.abs().amax(-1)
    k = int(g.argmax()); v = int(lapT[k].abs().argmax())
    psi, chi = core.streamfunctions(s)
    u = ops.velocity_xyz(psi, chi)[0].norm(dim=-1)
    div = s.div[0].abs().amax().item()
    kt, vt = divmod(int(T.argmin()), T.shape[-1])
    gz = (ops.laplacian(s.div[0]).abs() / ops.lambda_max).amax(-1)
    extra = f" Tmin@{lev[kt]}hPa({lat[vt]:.0f},{lon[vt]:.0f}) gsT@({lat[v]:.0f},{lon[v]:.0f}) gsT/lev " + \
        " ".join(f"{x:.1f}" for x in g.tolist()) + " | gsDiv/lev " + " ".join(f"{x*1e5:.1f}" for x in gz.tolist())
    print(f"{h:4d}h unstable={nun:5d} gsT max={g.max():.3f}K @ {lev[k]}hPa lat {lat[v]:.0f} "
          f"|u|max={u.max():.1f} |div|max={div:.2e} Tmin={T.min():.0f} Tmax={T.max():.0f} "
          f"q<0 frac={(s.q<0).float().mean():.3f}" + extra, flush=True)
    return not torch.isfinite(T).all()

t0 = time.time()
with torch.no_grad():
    s = m.encode(x)
    diag(s, 0)
    for k in range(1, a.steps + 1):
        if a.mode == "grid":
            x = m(x)
            s = m.encode(x)
        else:
            s = core.integrate(s, 6 * 3600.0, a.substeps)
        if diag(s, 6 * k):
            break
        if 6 * k in a.save_at:
            torch.save(s, f"/home/user/runs/diag_state_{a.tag}_{6*k}.pt")
print(f"done {time.time()-t0:.0f}s")
