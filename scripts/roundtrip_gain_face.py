"""Round-trip gain per mesh eigenmode for the face-spectral maps (scalars, and ζ/δ through grid winds)."""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.forecast import Forecaster
from ncore.manifold.face_spectral import FaceSpectralRemap
from ncore.stochastic.pifield import degrees
torch.set_num_threads(2)
nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rings = int(sys.argv[2]) if len(sys.argv) > 2 else 2
fc = Forecaster("/home/user/data/era5_5p625_daily", {"b": "core"})
m = fc.models["b"]; core = m.core
t0 = time.time()
hi = FaceSpectralRemap(m.mesh, np.asarray(fc.lat), np.asarray(fc.lon), nmax=nmax, rings=rings)
print("built", round(time.time() - t0, 1), "s", flush=True)
mu = core.hm_mu.double(); deg = degrees(mu, float(core.ops.mesh.radius)).numpy()
fwd, inv = core.hm_fwd.double(), core.hm_inv.double()
idx = np.flatnonzero((deg >= 1) & (deg <= 30)); dd = deg[idx]
F = inv[idx].float()
with torch.no_grad():
    g = hi.scalar_to_mesh(hi.scalar_to_grid(F)); c = (g.double() @ fwd)[:, idx]
    gs = torch.diagonal(c).numpy(); ks = (c ** 2).sum(1).numpy()
    # partial maps: mesh→grid alone and grid→mesh alone, measured against the old maps' grid values is not exact;
    # use the scalar round trip for both and also the winds
    u, v = hi.vortdiv_to_grid(F, torch.zeros_like(F))
    z1, d1 = hi.winds_to_mesh(u, v)
    cz = (z1.double() @ fwd)[:, idx]; cd = (d1.double() @ fwd)
    gz = torch.diagonal(cz).numpy(); leak = np.sqrt((cd ** 2).sum(1).numpy())
    u, v = hi.vortdiv_to_grid(torch.zeros_like(F), F)
    z2, d2 = hi.winds_to_mesh(u, v)
    gd = torch.diagonal((d2.double() @ fwd)[:, idx]).numpy()
def bydeg(a): return [float(np.mean(a[dd == n])) for n in range(1, 31)]
res = {"nmax": nmax, "rings": rings, "scalar_gain": bydeg(gs), "scalar_kept": bydeg(ks), "zeta_gain": bydeg(gz),
       "div_gain": bydeg(gd), "zeta_leak_to_div": bydeg(leak)}
json.dump(res, open(f"roundtrip_face_n{nmax}_r{rings}.json", "w"), indent=1)
old = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "results", "integral", "roundtrip_p1.json")))
for n in (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 30):
    i = n - 1
    print(f"n{n:2d} scalar old {old['scalar_gain'][i]:.3f} new {res['scalar_gain'][i]:.3f} (kept {res['scalar_kept'][i]:.3f}) | "
          f"wind old {old['psi_round_trip'][i]:.3f} new zeta {res['zeta_gain'][i]:.3f} div {res['div_gain'][i]:.3f} leak {res['zeta_leak_to_div'][i]:.3f}")
