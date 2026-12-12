"""Dynamical core: conservation laws, IMEX solver, stability."""

import torch

from ncore.dynamics import CoreState


def rossby_haurwitz_psi(mesh, ops, R=4, w=7.848e-6, K=7.848e-6):
    lat = torch.tensor(mesh.lat, dtype=ops.mass.dtype)
    lon = torch.tensor(mesh.lon, dtype=ops.mass.dtype)
    a = mesh.radius
    return -(a**2) * w * torch.sin(lat) + a**2 * K * torch.cos(lat) ** R * torch.sin(lat) * torch.cos(R * lon)


def test_barotropic_energy_enstrophy_conserved(mesh, ops64):
    """ζ̇ = −J(ψ, ζ+f): Arakawa-type J ⇒ energy ½ψᵀKψ and enstrophy ½∫η² conserved (up to RK4 error)."""
    f = 2 * 7.292e-5 * torch.tensor(mesh.xyz[:, 2] / mesh.radius)
    zeta = ops64.laplacian(rossby_haurwitz_psi(mesh, ops64))

    def tend(z):
        psi = ops64.inverse_laplacian(z)
        return -ops64.jacobian(psi, z + f)

    def inv(z):
        psi = ops64.inverse_laplacian(z)
        return 0.5 * (psi * ops64.stiffness(psi)).sum().item(), 0.5 * ops64.integrate((z + f) ** 2).item()

    E0, Z0 = inv(zeta)
    dt = 1800.0
    for _ in range(48):  # one day
        k1 = tend(zeta)
        k2 = tend(zeta + dt / 2 * k1)
        k3 = tend(zeta + dt / 2 * k2)
        k4 = tend(zeta + dt * k3)
        zeta = zeta + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    E1, Z1 = inv(zeta)
    assert abs(E1 - E0) / E0 < 1e-6
    assert abs(Z1 - Z0) / Z0 < 1e-6


def test_implicit_inverse_solves_linear_system(core, ops):
    B, L, V = 2, len(core.p), ops.mass.shape[0]
    g = torch.Generator().manual_seed(0)
    s = CoreState(
        torch.zeros(B, L, V), torch.randn(B, L, V, generator=g) * 1e-6,
        core.t_ref[:, None] + torch.randn(B, L, V, generator=g), torch.zeros(B, L, V),
        torch.randn(B, V, generator=g) * 100,
    )
    gamma = 600.0
    y = core.implicit_inverse(s, gamma)
    G = core.implicit_terms(y)
    for f in ("div", "temp", "phib"):
        lhs = getattr(y, f) - gamma * getattr(G, f)
        ref = getattr(s, f)
        assert ((lhs - ref).abs().max() / ref.abs().max()) < 1e-3


def test_resting_atmosphere_stays_at_rest(core, ops):
    """T = T_ref(p), no wind, flat Φ_b: an exact steady state (no spurious pressure-gradient force)."""
    L, V = len(core.p), ops.mass.shape[0]
    s = CoreState(torch.zeros(1, L, V), torch.zeros(1, L, V), core.t_ref[:, None].expand(1, L, V).clone(),
                  torch.zeros(1, L, V), torch.full((1, V), 800.0))
    s1 = core.integrate(s, 6 * 3600.0, 6)
    # float32 round-off only (typical synoptic δ ~ 1e-6 s⁻¹, ζ ~ 1e-5 s⁻¹)
    assert s1.div.abs().max() < 1e-8 and s1.zeta.abs().max() < 1e-8
    assert (s1.temp - s.temp).abs().max() < 1e-2  # K, float32 round-off


def test_imex_stable_beyond_explicit_limit(mesh, core, ops):
    """dt = 1 h exceeds the explicit RK4 limit for the 300 m/s Lamb wave on this mesh; IMEX stays bounded."""
    L, V = len(core.p), ops.mass.shape[0]
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    bump = torch.exp(-((lat - 0.5) ** 2) / 0.05) * 50.0
    s = CoreState(torch.zeros(1, L, V), torch.zeros(1, L, V), core.t_ref[:, None].expand(1, L, V).clone(),
                  torch.zeros(1, L, V), (800.0 + bump)[None])
    s1 = core.integrate(s, 24 * 3600.0, 24)
    assert torch.isfinite(s1.phib).all() and (s1.phib - 800).abs().max() < 100
