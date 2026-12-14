"""Terrain-following σ core: balance over orography, IMEX inverse, Killing-preserving viscosity, columns."""

import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.dynamics.vertical import interp_fixed_source


@pytest.fixture(scope="module")
def mountain(mesh, ops):
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    lon = torch.tensor(mesh.lon, dtype=torch.float32)
    oro = 9.81 * 3000 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.05)
    return SigmaPrimitiveEquations(ops, oro), oro


def test_resting_atmosphere_over_mountain_stays_at_rest(mountain, ops):
    """Isothermal rest state with pₛ in hydrostatic balance with a 3 km mountain: −∇Φ − RT∇ln pₛ = 0
    discretely (D(a,b) = aΔb for constant a), and the diffusion acts on balanced departures."""
    core, oro = mountain
    L, V = len(core.sigma), ops.mass.shape[0]
    T0 = 280.0
    s0 = SigmaState(torch.zeros(1, L, V), torch.zeros(1, L, V), torch.full((1, L, V), T0), torch.zeros(1, L, V),
                    (np.log(1e5) - oro / (R_DRY * T0))[None])
    s1 = core.integrate(s0, 24 * 3600.0, 24)
    assert s1.div.abs().max() < 1e-7 and s1.zeta.abs().max() < 1e-7  # vs synoptic δ ~ 1e-6, ζ ~ 1e-5
    assert (s1.temp - T0).abs().max() < 0.1


def test_sigma_implicit_inverse(mountain, ops):
    core, _ = mountain
    L, V = len(core.sigma), ops.mass.shape[0]
    g = torch.Generator().manual_seed(0)
    s = SigmaState(torch.zeros(2, L, V), torch.randn(2, L, V, generator=g) * 1e-6,
                   core.t_ref[:, None] + torch.randn(2, L, V, generator=g), torch.zeros(2, L, V),
                   np.log(1e5) + 0.01 * torch.randn(2, V, generator=g))
    y = core.implicit_inverse(s, 600.0)
    G = core.implicit_terms(y)
    for f in ("div", "temp", "lnps"):
        lhs, ref = getattr(y, f) - 600.0 * getattr(G, f), getattr(s, f)
        assert ((lhs - ref).abs().max() / ref.abs().max()) < 1e-3


def test_viscosity_does_not_spin_down_rigid_rotation(mountain, mesh, ops):
    """(Δ + μ₁)² vanishes on the l = 1 (Killing) vorticity; plain Δ² would damp it."""
    core, _ = mountain
    zeta = torch.sin(torch.tensor(mesh.lat, dtype=torch.float32)).double()
    lap = lambda x: ops.laplacian(x.float()).double()  # noqa: E731
    kil = lap(zeta) + core.mu1 * zeta
    m = ops.mass.double()
    # damping rates (Rayleigh quotients) of the two viscosities on solid-body-rotation vorticity
    rate_kil = ((lap(kil) + core.mu1 * kil) * zeta * m).sum() / (zeta * zeta * m).sum()
    rate_plain = (lap(lap(zeta)) * zeta * m).sum() / (zeta * zeta * m).sum()
    assert abs(rate_kil) < 1e-3 * abs(rate_plain)


def test_column_interpolation_linear_in_log_p():
    src = torch.log(torch.tensor([100.0, 500.0, 1000.0]))
    x = (2.0 * src + 1.0)[None, :, None].expand(1, 3, 4).contiguous()
    tgt = torch.log(torch.tensor([[50.0, 200.0, 700.0, 1100.0]])).T[None].expand(1, 4, 4).contiguous()
    val, below, above = interp_fixed_source(x, src, tgt)
    np.testing.assert_allclose(val[0, 1:3, 0], (2.0 * tgt[0, 1:3, 0] + 1.0), rtol=1e-6)
    assert below[0, 0, 0] and above[0, 3, 0]


TROPICAL_COLUMN = np.array([206.0, 193.9, 206.4, 219.8, 231.8, 243.9, 256.6, 269.2, 276.3, 282.6, 290.2, 296.7, 300.0])


def test_vertical_scheme_is_neutral_for_stable_columns(mountain):
    """Simmons–Burridge/Durran (dinosaur) σ scheme: every gravity mode of a statically stable column is
    neutral. The legacy v2 scheme had a growing near-null mode for realistic tropical soundings (ERA5,
    5°S 52°W, July 2018), which blew the integration up after ~3.5 days."""
    core, oro = mountain
    assert core.vertical_scheme == "sb81"
    for col in (TROPICAL_COLUMN, core.t_ref.double().numpy(), np.full(13, 250.0)):
        lam = np.linalg.eigvals(core.gravity_wave_matrix(col)).real
        assert lam.max() < 1e-6 * np.abs(lam).max(), lam.max()
    legacy = SigmaPrimitiveEquations(core.ops, oro, vertical_scheme="legacy")
    assert np.linalg.eigvals(legacy.gravity_wave_matrix(TROPICAL_COLUMN)).real.max() > 0.1


def test_noether_fixers_hold_mass_and_energy(mountain, mesh, ops):
    """The mass fixer restores ∫pₛ/g exactly after every sub-step; the energy fixer also restores the total
    energy ∫∫(K + c_pT)dp/g + ∫Φₛpₛ/g that the hyperdiffusion and time stepping lose (design.md §13)."""
    core, oro = mountain
    L, V = len(core.sigma), ops.mass.shape[0]
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    g = torch.Generator().manual_seed(1)
    zeta = 2e-5 * torch.sin(2 * lat)[None, None] * torch.ones(1, L, 1) + 1e-6 * torch.randn(1, L, V, generator=g)
    s0 = SigmaState(zeta, torch.zeros(1, L, V), core.t_ref[:, None] + 10 * torch.cos(lat)[None, None],
                    torch.zeros(1, L, V), (np.log(1e5) - oro / (R_DRY * 280.0))[None])
    m0, e0 = core.total_mass(s0), core.total_energy(s0)
    try:
        core.mass_fixer, core.energy_fixer = True, True
        s1 = core.integrate(s0, 12 * 3600.0, 12)
    finally:
        core.mass_fixer, core.energy_fixer = False, False
    assert ((core.total_mass(s1) - m0).abs() / m0).max() < 1e-5
    assert ((core.total_energy(s1) - e0).abs() / e0).max() < 1e-5


def test_viscous_heating_returns_the_kinetic_energy(mesh, ops64):
    """M∇H = 0 for the ∇⁴ viscosity (design.md §18.5): the heating ε ≥ 0 puts back, layer by layer, exactly the
    kinetic energy that the viscosity of ζ and δ removes (dK from the core's own quadratic K, checked against a
    central difference of the total K)."""
    from ncore.dynamics.primitive import CP_DRY, GRAVITY

    V = mesh.n_vertices
    core = SigmaPrimitiveEquations(ops64, torch.zeros(V, dtype=torch.float64))
    L = len(core.sigma)
    lat = torch.tensor(mesh.lat, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    zeta = (2e-5 * torch.sin(2 * lat)[None, None] * torch.ones(1, L, 1, dtype=torch.float64)
            + 3e-6 * torch.randn(1, L, V, generator=g, dtype=torch.float64))
    div = 1e-6 * torch.randn(1, L, V, generator=g, dtype=torch.float64)
    s = SigmaState(zeta, div, core.t_ref[:, None] + 10 * torch.cos(lat)[None, None],
                   torch.zeros(1, L, V, dtype=torch.float64),
                   np.log(1e5) + 0.01 * torch.randn(1, V, generator=g, dtype=torch.float64))
    psi, chi = core.streamfunctions(s)
    kil = lambda x: ops64.laplacian(x) + core.mu1 * x  # noqa: E731
    fz, fd = -core.nu * kil(kil(s.zeta)), -core.nu * kil(kil(s.div))
    heat = core.viscous_heating(s, psi, chi, fz, fd)
    dm = torch.exp(s.lnps).unsqueeze(-2) * core.dsigma[:, None] / GRAVITY

    def kinetic(z, d):
        return ops64.integrate((dm * ops64.kinetic_energy(ops64.inverse_laplacian(z), ops64.inverse_laplacian(d)))
                               .sum(-2))

    dk = 0.5 * (kinetic(s.zeta + fz, s.div + fd) - kinetic(s.zeta - fz, s.div - fd))  # exact for a quadratic
    assert (dk < 0).all()
    assert torch.allclose(ops64.integrate((dm * heat).sum(-2)), -dk, rtol=1e-6)
    assert heat.min() >= 0
    # the tendency carries it: with hyper_heating on, dT/dt changes by exactly ε/c_p
    core.hyper_heating = True
    t_on = core.tendency(s).temp
    core.hyper_heating = False
    t_off = core.tendency(s).temp
    assert torch.allclose(t_on - t_off, heat / CP_DRY, rtol=1e-9, atol=1e-16)
