"""Fourth-order advecting stream function (design.md §34.3): gain of ψ = Δ_h⁻¹ζ and of ψ − p Kψ, p = 1/(8√3), against the
exact Δ⁻¹ζ = −a² ζ / (n(n+1)) for ζ = Y_n^m on the core's mesh, and the invariants of the Jacobian with it.
    python scripts/poisson_gain.py OUT.json"""
import json, sys, numpy as np, torch
from scipy.special import sph_harm_y
from ncore.manifold.mesh import SphereMesh
from ncore.manifold.operators import ManifoldOperators

P, C = 1.0 / (8.0 * np.sqrt(3.0)), 1.0 / (4.0 * np.sqrt(3.0))
mesh = SphereMesh.icosahedral(4); ops = ManifoldOperators(mesh, dtype=torch.float64)
x = mesh.unit_xyz if hasattr(mesh, "unit_xyz") else mesh.xyz / np.linalg.norm(mesh.xyz, axis=1, keepdims=True)
lat, lon = np.arcsin(x[:, 2]), np.arctan2(x[:, 1], x[:, 0]); a = float(mesh.radius); M = ops.mass.double()
out = {"p": P, "gain": {}}
for n in (2, 4, 6, 8, 10, 12, 16, 20, 24):
    g0, g1 = [], []
    for m in sorted({0, n // 2, n}):
        z = torch.as_tensor(np.real(sph_harm_y(n, m, np.pi / 2 - lat, lon)) if m == 0 else
                            np.sqrt(2) * np.real(sph_harm_y(n, m, np.pi / 2 - lat, lon)), dtype=torch.float64)
        z = z - (M * z).sum() / M.sum()
        exact = -a * a * z / (n * (n + 1)); psi = ops.inverse_laplacian(z); pa = psi - P * ops.stiffness(psi)
        pr = lambda u: float((M * u * exact).sum() / (M * exact * exact).sum())  # noqa: E731
        g0.append(pr(psi)); g1.append(pr(pa))
    out["gain"][n] = {"psi": round(float(np.mean(g0)), 4), "psi_corrected": round(float(np.mean(g1)), 4)}
    print(n, out["gain"][n])
# invariants of ∂ζ/∂t = −J(ψ_a, ζ + cKζ) for a random smooth ζ: circulation, the modified energy −½⟨ζ, ψ_a⟩_M
g = torch.Generator().manual_seed(0); lam, U = None, None
z = sum(torch.randn((), generator=g, dtype=torch.float64) / (n + 1) * torch.as_tensor(
    np.sqrt(2) * np.real(sph_harm_y(n, m, np.pi / 2 - lat, lon)), dtype=torch.float64) for n in range(2, 13) for m in (1, n))
z = z - (M * z).sum() / M.sum(); psi = ops.inverse_laplacian(z); pa = psi - P * ops.stiffness(psi)
tend = -ops.jacobian(pa, z + C * ops.stiffness(z))
sc = float((M * z * z).sum().sqrt() * (M * tend * tend).sum().sqrt())
out["invariants_relative_rate"] = {"circulation": float((M * tend).sum().abs() / (M * tend.abs()).sum()),
                                   "energy_modified": float((M * tend * pa).sum().abs() / (M * (tend * pa).abs()).sum()),
                                   "energy_plain": float((M * tend * psi).sum().abs() / (M * (tend * psi).abs()).sum())}
print(out["invariants_relative_rate"])
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
