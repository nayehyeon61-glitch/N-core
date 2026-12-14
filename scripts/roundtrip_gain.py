"""Gain of the grid ↔ mesh round trip per mesh eigenmode (degree): scalars, and winds made from ψ or χ modes.
Also the mesh operators alone (vort_div ∘ velocity_xyz, no remap) as the reference."""
import sys, json, numpy as np, torch
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), ".."))
from ncore.forecast import Forecaster
from ncore.stochastic.pifield import degrees
torch.set_num_threads(4)
fc = Forecaster("/home/user/data/era5_5p625_daily", {"v6": "core6"})
m = fc.models["v6"]; core = m.core; ops = core.ops; R = m.remap
mu = core.hm_mu.double(); deg = degrees(mu, float(ops.mesh.radius)).numpy()
fwd, inv = core.hm_fwd.double(), core.hm_inv.double()      # [V, K], [K, V]
keep = (deg >= 1) & (deg <= 30)
idx = np.flatnonzero(keep)
F = inv[idx].float()                                       # [K', V] mode fields
r = ops.unit_xyz
def proj(u): return u - (u * r).sum(-1, keepdim=True) * r
with torch.no_grad():
    # scalars
    g = R.scalar_to_mesh(R.scalar_to_grid(F))              # [K', V]
    cs = (g.double() @ fwd)[:, idx]                         # coefficients in the same basis
    gain_s = torch.diagonal(cs).numpy(); keep_s = (cs ** 2).sum(1).numpy()
    # winds from ψ modes (rotational) and χ modes (divergent)
    out = {}
    for name in ("psi", "chi"):
        z = torch.zeros_like(F)
        u = ops.velocity_xyz(F, z) if name == "psi" else ops.velocity_xyz(z, F)
        zeta0, div0 = ops.vort_div(proj(u))                   # mesh only (no remap)
        uu, vv = R.vector_to_grid(u)
        u2 = proj(R.vector_to_mesh(uu, vv))
        zeta1, div1 = ops.vort_div(u2)
        a0 = zeta0 if name == "psi" else div0; a1 = zeta1 if name == "psi" else div1
        leak = div1 if name == "psi" else zeta1
        ref = -mu[idx].float()[:, None] * F                   # exact Δ of the mode
        c_ref = (ref.double() @ fwd)[:, idx]; c0 = (a0.double() @ fwd)[:, idx]; c1 = (a1.double() @ fwd)[:, idx]
        cl = (leak.double() @ fwd)
        dref = torch.diagonal(c_ref)
        out[name] = {"mesh_only": (torch.diagonal(c0) / dref).numpy(), "round_trip": (torch.diagonal(c1) / dref).numpy(),
                     "round_trip_over_mesh": (torch.diagonal(c1) / torch.diagonal(c0)).numpy(),
                     "leak": (np.sqrt((cl ** 2).sum(1)).numpy() / np.abs(dref.numpy()))}
dd = deg[idx]
res = {"degrees": list(range(1, 31))}
def bydeg(a): return [float(np.mean(a[dd == n])) if (dd == n).any() else None for n in range(1, 31)]
res["scalar_gain"] = bydeg(gain_s); res["scalar_kept_var"] = bydeg(keep_s)
for name in out:
    for k, v in out[name].items():
        res[f"{name}_{k}"] = bydeg(v)
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "roundtrip_p1.json", "w"), indent=1)
for n in (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 30):
    i = n - 1
    print(f"n{n:2d} scalar gain {res['scalar_gain'][i]:.3f} kept {res['scalar_kept_var'][i]:.3f} | psi mesh {res['psi_mesh_only'][i]:.3f} rt {res['psi_round_trip'][i]:.3f} rt/mesh {res['psi_round_trip_over_mesh'][i]:.3f} leak {res['psi_leak'][i]:.3f} | chi mesh {res['chi_mesh_only'][i]:.3f} rt/mesh {res['chi_round_trip_over_mesh'][i]:.3f}")
