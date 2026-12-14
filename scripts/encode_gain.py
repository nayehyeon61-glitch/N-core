"""How much of the wind's vorticity and divergence reaches the mesh (design.md §33.7): the P1 encode (bilinear wind
vectors at the vertices + the mesh curl) against the winds as a 1-form on the rhombi of the two staggered manifolds
(Stokes and Gauss on the dual cells) and against the harmonic point values.

Usage: python scripts/encode_gain.py [OUT.json]"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ncore.manifold.face_spectral import FaceSpectralRemap, real_sh
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.operators import ManifoldOperators
from ncore.manifold.remap import LatLonRemap

LAT = np.linspace(-90 + 2.8125, 90 - 2.8125, 32); LON = np.arange(64) * 5.625


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "encode_gain.json"
    mesh = SphereMesh.icosahedral(4); a = mesh.radius; M = mesh.mass
    fs = FaceSpectralRemap(mesh, LAT, LON, dtype=torch.float64, stokes=True)
    ops = ManifoldOperators(mesh, dtype=torch.float64, poisson=False); rm = LatLonRemap(mesh, LAT, LON, dtype=torch.float64)
    la, lo = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij")
    Yg, Yl, Yp, deg, _ = real_sh(24, np.pi / 2 - la.ravel(), lo.ravel()); Ym = real_sh(24, np.pi / 2 - mesh.lat, mesh.lon)[0]
    cl = np.cos(la.ravel())[:, None]; r = ops.unit_xyz; res = {}
    for n in (4, 8, 12, 16, 20, 24):
        sel = np.where(deg == n)[0]; ex = -(n * (n + 1) / a**2) * Ym[:, sel].T
        gain = lambda z: float((M * z.numpy() * ex).sum() / (M * ex * ex).sum())  # noqa: E731
        leak = lambda d: float(np.sqrt((M * d.numpy() ** 2).sum() / (M * ex * ex).sum()))  # noqa: E731
        row = {}
        for kind, (u, v) in {"rotational": (-Yp[:, sel] / a, Yl[:, sel] / (a * cl)), "divergent": (Yl[:, sel] / (a * cl), Yp[:, sel] / a)}.items():
            u, v = (torch.as_tensor(w.T.reshape(-1, 32, 64)) for w in (u, v))
            uxyz = rm.vector_to_mesh(u, v); z0, d0 = ops.vort_div(uxyz - (uxyz * r).sum(-1, keepdim=True) * r)
            z1, d1 = fs.edges_to_vortdiv(*fs.winds_to_edges(u, v)); z2, d2 = fs.winds_to_mesh(u, v)
            pick = (lambda z, d: (z, d)) if kind == "rotational" else (lambda z, d: (d, z))
            row[kind] = {name: {"gain": gain(pick(z, d)[0]), "leak": leak(pick(z, d)[1])}
                         for name, (z, d) in {"p1": (z0, d0), "stokes": (z1, d1), "harmonic_points": (z2, d2)}.items()}
        res[n] = row
        print(f"n{n:2d} ζ of a rotational wind: P1 {row['rotational']['p1']['gain']:.3f} (leak {row['rotational']['p1']['leak']:.3f})  "
              f"Stokes {row['rotational']['stokes']['gain']:.3f} (leak {row['rotational']['stokes']['leak']:.3f})  "
              f"points {row['rotational']['harmonic_points']['gain']:.3f} | δ of a divergent wind: P1 {row['divergent']['p1']['gain']:.3f}  "
              f"Stokes {row['divergent']['stokes']['gain']:.3f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
