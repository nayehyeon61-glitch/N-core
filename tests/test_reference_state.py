"""The standard-atmosphere reference state of the σ cores (design.md §46): a resting atmosphere with T = T_r(p) over
steep terrain stays at rest, in both cores; the reference functions are consistent with each other."""
import numpy as np
import torch

from ncore.dynamics import reference
from ncore.dynamics.primitive import GRAVITY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.dynamics.sigma_dual import SigmaDualCore, SigmaDualState
from ncore.manifold import ManifoldOperators, SphereMesh


def test_reference_functions_are_hydrostatic_and_inverse():
    p = torch.logspace(np.log10(3000.0), np.log10(101325.0), 400, dtype=torch.float64)
    phi = reference.geopotential(p)
    # dΦ/d ln p = −R T
    lnp = torch.log(p)
    dphi = (phi[2:] - phi[:-2]) / (lnp[2:] - lnp[:-2])
    from ncore.dynamics.primitive import R_DRY
    assert torch.allclose(dphi, -R_DRY * reference.temperature(p[1:-1]), rtol=5e-4)  # 3.6e-4 at the 11 km kink
    z = torch.linspace(0.0, 8000.0, 50, dtype=torch.float64) * GRAVITY
    assert torch.allclose(reference.geopotential(torch.exp(reference.log_pressure_of_geopotential(z))), z, atol=1e-6)


def _resting(core, zs):
    lnps = reference.log_pressure_of_geopotential(torch.as_tensor(zs * GRAVITY))[None]
    t = reference.temperature(core.sigma.double()[:, None] * torch.exp(lnps).unsqueeze(-2))
    return lnps, t


def _terrain(mesh):
    x = mesh.xyz / mesh.radius
    return 5000.0 * np.exp(-((x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2 + (x[:, 2] - 0.6) ** 2) / 0.05)


def test_resting_standard_atmosphere_stays_at_rest_over_terrain():
    mesh = SphereMesh.icosahedral(3)
    zs = _terrain(mesh)
    oro = torch.as_tensor(zs * GRAVITY)
    for cls in (SigmaDualCore, SigmaPrimitiveEquations):
        ops = ManifoldOperators(mesh, dtype=torch.float64)
        kw = {"vertical_scheme": "sb81"}
        core = cls(ops, oro, **kw)
        lnps, t = _resting(core, zs)
        q = torch.zeros_like(t)
        if cls is SigmaDualCore:
            s = SigmaDualState(torch.zeros(1, t.shape[-2], core.dual.n_edges, dtype=torch.float64), t, q, lnps)
            wind = lambda tend: tend.u.abs().max()  # noqa: E731
        else:
            z0 = torch.zeros_like(t)
            s = SigmaState(z0, z0.clone(), t, q, lnps)
            wind = lambda tend: max(tend.zeta.abs().max(), tend.div.abs().max())  # noqa: E731
        full = core.tendency(s)
        core.set_reference_state("standard")
        ref = core.tendency(s)
        # the full force over a 5 km mountain is far from zero; the reference form leaves round-off only
        assert float(wind(full)) > 1e3 * float(wind(ref)), (cls.__name__, float(wind(full)), float(wind(ref)))
        assert float(ref.temp.abs().max()) < 1e-9 and float(ref.lnps.abs().max()) < 1e-12
