"""Continuous columns of the two-manifold σ core (design.md §47): a resting atmosphere whose ln T is straight in
ln p piece by piece (any lapse rate, a tropopause between two levels, isothermal) feels no pressure-gradient force
over steep terrain below the two highest layers, and the ∇⁴ of T (a gradient flow of the isobaric roughness) and of
ln pₛ (along height surfaces) leave it alone."""
import numpy as np
import pytest
import torch

from ncore.dynamics.columns import ContinuousColumns
from ncore.dynamics.primitive import GRAVITY, R_DRY
from ncore.dynamics.sigma_dual import SigmaDualCore, SigmaDualState
from ncore.manifold import ManifoldOperators, SphereMesh

PROFILES = {"tropical": (300.0, 0.0060, 195.0), "polar": (255.0, 0.0040, 215.0), "isothermal": (250.0, 0.0, 250.0)}
_CORE = {}


def _core():
    if not _CORE:
        mesh = SphereMesh.icosahedral(3)
        x = mesh.xyz / mesh.radius
        zs = 5000.0 * np.exp(-((x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2 + (x[:, 2] - 0.6) ** 2) / 0.05)
        ops = ManifoldOperators(mesh, dtype=torch.float64)
        _CORE["c"] = SigmaDualCore(ops, torch.as_tensor(zs * GRAVITY), vertical_scheme="sb81",
                                   continuous_columns="median")
    return _CORE["c"]


def _resting(c, t0, gam, tmin):
    oro = c.orography
    if gam == 0:
        lnps = np.log(101325.0) - oro / (R_DRY * t0)
        t = torch.full((len(c.sigma), len(oro)), t0, dtype=torch.float64)
    else:
        ps = 101325.0 * (1 - gam * oro / GRAVITY / t0) ** (GRAVITY / (R_DRY * gam))
        lnps = torch.log(ps)
        t = torch.clamp(t0 * (c.sigma.double()[:, None] * ps[None] / 101325.0) ** (R_DRY * gam / GRAVITY), min=tmin)
    L = len(c.sigma)
    return SigmaDualState(torch.zeros(1, L, c.dual.n_edges, dtype=torch.float64), t[None], torch.zeros_like(t)[None],
                          lnps[None])


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_resting_profiles_feel_no_force(name):
    c = _core()
    s = _resting(c, *PROFILES[name])
    tend = c.tendency(s)
    assert float(tend.u.abs().max()) < 1e-9, float(tend.u.abs().max())  # m/s²; the σ-leaf form: up to 5e-4
    assert float(tend.temp.abs().max()) < 1e-9 and float(tend.lnps.abs().max()) < 1e-12


def test_columns_reproduce_two_lapse_rates_and_integrate_exactly():
    sig = torch.tensor([0.0375, 0.1, 0.15, 0.2, 0.25, 0.3125, 0.4, 0.5, 0.6, 0.7125, 0.8313, 0.9212, 0.9775],
                       dtype=torch.float64)
    ps = torch.tensor([101325.0, 70000.0, 55000.0], dtype=torch.float64)
    t0, gam, tmin = PROFILES["tropical"]
    T = lambda p: torch.clamp(t0 * (p / 101325.0) ** (R_DRY * gam / GRAVITY), min=tmin)  # noqa: E731
    col = ContinuousColumns(sig, T(sig[:, None] * ps[None]), torch.zeros(3, dtype=torch.float64))
    xi = torch.linspace(np.log(0.05), -0.01, 200, dtype=torch.float64)[:, None].expand(200, 3)
    p = torch.exp(xi) * ps[None]
    assert torch.allclose(col.temperature(xi), T(p), atol=1e-9)
    # Φ̃ between two points = R ∫ T d ln p of the true profile (fine quadrature)
    a, b = col.geopotential(xi[:1]), col.geopotential(xi[-1:])
    xs = torch.linspace(float(xi[0, 0]), float(xi[-1, 0]), 20001, dtype=torch.float64)[:, None]
    tt = T(torch.exp(xs) * ps[None])
    integral = R_DRY * torch.trapezoid(tt, xs, dim=0)
    assert torch.allclose(a - b, integral[None], rtol=1e-6)
