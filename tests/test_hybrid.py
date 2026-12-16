"""Hybrid σ–p layers of the two-manifold core (design.md §48): the σ core in the σ limit, the layers' pressures,
an isothermal atmosphere at rest over terrain, mass and energy of the inviscid core, and resting polytropes with the
continuous columns."""
import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import GRAVITY, R_DRY
from ncore.dynamics.sigma_dual import SigmaDualCore, SigmaDualState
from ncore.manifold import ManifoldOperators, SphereMesh

from test_continuous_columns import PROFILES
from test_sigma_dual import state

HYBRID = {"eta_top": 0.2, "exponent": 1.2}
_C = {}


def _ops():
    if "ops" not in _C:
        mesh = SphereMesh.icosahedral(3)
        x = mesh.xyz / mesh.radius
        _C["ops"] = ManifoldOperators(mesh, dtype=torch.float64)
        _C["oro"] = torch.as_tensor(GRAVITY * 5000.0 * np.exp(-((x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2
                                                                  + (x[:, 2] - 0.6) ** 2) / 0.05))
    return _C["ops"], _C["oro"]


def core(hybrid=HYBRID, columns=None):
    key = (str(hybrid), columns)
    if key not in _C:
        ops, oro = _ops()
        _C[key] = SigmaDualCore(ops, oro, apvm_tau=3600.0, hybrid=hybrid, continuous_columns=columns)
    return _C[key]


@pytest.mark.parametrize("columns", [None, "median"])
def test_sigma_limit_is_the_sigma_core(columns):
    c0, c1 = core(None, columns), core({"eta_top": 0.0, "exponent": 1.0}, columns)
    nu = c0.nu
    c0.nu = c1.nu = 0.0  # the T ∇⁴ differs on purpose (pressure-surface correction outside the ∇⁴; ∫Δp T kept)
    s0 = s1 = state(c0)
    try:
        for _ in range(3):
            s0, s1 = c0.step_imex_mass(s0, 1800.0), c1.step_imex_mass(s1, 1800.0)
    finally:
        c0.nu = c1.nu = nu
    for n in ("u", "temp", "q", "lnps"):
        a, b = getattr(s0, n), getattr(s1, n)
        assert float((a - b).abs().max() / a.abs().max()) < 1e-10, n


def test_layers_flatten_above_eta_top_and_stay_positive():
    c = core()
    ps = torch.tensor([[1.0e5, 5.0e4]], dtype=torch.float64)
    p = c.layer_pressure(ps)[0]
    top = c.hybrid_b[1:] <= 0  # layers whose lower boundary is above η_t: pure pressure
    assert torch.allclose(p[top, 0], p[top, 1])
    assert torch.allclose(p[:, 0], c.sigma * 1e5)  # p = η p₀ where pₛ = p₀
    assert float(c.layer_dp(ps).min()) > 0
    with pytest.raises(ValueError):
        SigmaDualCore(*_ops(), hybrid={"eta_top": 0.2, "exponent": 3.0})  # folds over high ground


def test_isothermal_rest_over_terrain():
    c = core()
    L, V, E = len(c.sigma), c.dual.n_cells, c.dual.n_edges
    T0 = 260.0
    lnps = (np.log(1e5) - c.orography / (R_DRY * T0))[None]
    s = SigmaDualState(torch.zeros(1, L, E, dtype=torch.float64), torch.full((1, L, V), T0, dtype=torch.float64),
                       torch.zeros(1, L, V, dtype=torch.float64), lnps)
    nu, c.nu = c.nu, 0.0
    try:
        t = c.tendency(s)
    finally:
        c.nu = nu
    assert float(t.u.abs().max()) < 1e-9
    assert float(t.temp.abs().max()) < 1e-9


def test_mass_and_energy_inviscid():
    c = core()
    s = state(c, wind=5.0)
    m0 = c.total_mass(s)
    nu, apvm = c.nu, c.apvm_tau
    c.nu, c.apvm_tau = 0.0, 0.0
    try:
        e0 = c.total_energy(s)
        for _ in range(12):
            s = c.step_imex_mass(s, 900.0)
        rel = float(c.total_energy(s) / e0 - 1)
    finally:
        c.nu, c.apvm_tau = nu, apvm
    assert torch.isfinite(s.u).all()
    assert abs(float(c.total_mass(s) / m0 - 1)) < 1e-12
    assert abs(rel) < 2e-6, rel


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_resting_profiles_with_columns(name):
    c = core(columns="median")
    t0, gam, tmin = PROFILES[name]
    oro = c.orography
    if gam == 0:
        lnps = np.log(101325.0) - oro / (R_DRY * t0)
    else:
        lnps = torch.log(101325.0 * (1 - gam * oro / GRAVITY / t0) ** (GRAVITY / (R_DRY * gam)))
    p = c.layer_pressure(torch.exp(lnps))
    t = torch.clamp(t0 * (p / 101325.0) ** (R_DRY * gam / GRAVITY), min=tmin)
    L = len(c.sigma)
    s = SigmaDualState(torch.zeros(1, L, c.dual.n_edges, dtype=torch.float64), t[None], torch.zeros_like(t)[None],
                       lnps[None])
    tend = c.tendency(s)
    assert float(tend.u.abs().max()) < 1e-9, float(tend.u.abs().max())
    assert float(tend.temp.abs().max()) < 1e-9 and float(tend.lnps.abs().max()) < 1e-12


def test_ito_and_pi_masses_follow_the_hybrid_layers():
    """The Itô reservoir and the Π budget weigh each layer by its own Δp (ΔA + ΔB pₛ), not by pₛΔσ (design.md §51)."""
    from ncore.stochastic.exchange import ItoEnergyExchange, layer_dp

    c, c0 = core(), core(None)
    s = state(c)
    ps = torch.exp(s.lnps)
    assert torch.allclose(layer_dp(c, ps), c.layer_dp(ps))
    assert torch.allclose(layer_dp(c0, ps), ps.unsqueeze(-2) * c0.dsigma[:, None])
    assert torch.allclose(ItoEnergyExchange._mpa(c, s) * GRAVITY, c.layer_dp(ps))
    over = layer_dp(c, ps)[..., 0, :] / layer_dp(c0, ps)[..., 0, :]  # top layer: pressure-based on the hybrid core
    assert float(over.max() / over.min()) > 1.01
