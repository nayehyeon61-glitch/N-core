"""The σ core with both manifolds carrying variables (design.md §38): mass, Coriolis work, viscosity on rigid
rotations, an isothermal atmosphere at rest over terrain, energy of the inviscid adiabatic core."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch

from ncore.dynamics.sigma_dual import SigmaDualCore, SigmaDualState
from ncore.dynamics.primitive import CP_DRY as CP, GRAVITY, R_DRY
from ncore.manifold import ManifoldOperators, SphereMesh

torch.manual_seed(0)
_CORE = {}


def core(level=3):
    if level not in _CORE:
        mesh = SphereMesh.icosahedral(level)
        ops = ManifoldOperators(mesh, dtype=torch.float64)
        z = torch.as_tensor(mesh.xyz[:, 2] / mesh.radius, dtype=torch.float64)
        x = torch.as_tensor(mesh.xyz[:, 0] / mesh.radius, dtype=torch.float64)
        oro = 9.81 * 2000.0 * torch.exp(-((x - 0.6) ** 2 + (z - 0.5) ** 2) / 0.05)  # a 2 km mountain
        _CORE[level] = SigmaDualCore(ops, oro, apvm_tau=3600.0)
    return _CORE[level]


def state(c, wind=10.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    L, E, V = len(c.sigma), c.dual.n_edges, c.dual.n_cells
    lat = torch.as_tensor(np.arcsin(c.dual.x[:, 2]), dtype=torch.float64)
    temp = c.t_ref[:, None] + 5 * torch.cos(2 * lat)[None] + 0.5 * torch.randn(L, V, generator=g, dtype=torch.float64)
    lnps = np.log(1e5) - c.orography / (R_DRY * 280.0) + 0.002 * torch.randn(V, generator=g, dtype=torch.float64)
    u = wind * torch.randn(L, E, generator=g, dtype=torch.float64) * 0.3 + wind * torch.as_tensor(
        np.cos(np.arcsin(c.dual.mid[:, 2])) * c.dual.n_e[:, 1], dtype=torch.float64)[None]  # a smooth jet + noise
    q = 1e-3 * torch.ones(L, V, dtype=torch.float64)
    return SigmaDualState(u[None], temp[None], q[None], lnps[None])


def test_mass_exact():
    c = core()
    s = state(c)
    m0 = c.total_mass(s)
    for _ in range(6):
        s = c.step_imex_mass(s, 1800.0)
    assert torch.isfinite(s.u).all()
    assert abs(float(c.total_mass(s) / m0 - 1)) < 1e-12


def test_coriolis_no_work():
    c = core()
    s = state(c)
    ps = torch.exp(s.lnps - c.ln_p0)
    F = c.C2E(ps).unsqueeze(-2) * s.u
    cor = c.coriolis(s.u, F, ps)
    work = (c.area_edge * F * cor).sum()
    assert abs(float(work)) < 1e-12 * float((c.area_edge * F.abs() * cor.abs()).sum())


def test_viscosity_keeps_rigid_rotation():
    c = core()
    d = c.dual
    KB = (sp.diags(d.area_tri) @ (d.CURL @ d.SKEW)).tocsr()
    sB = np.sqrt(d.area_tri)
    KBs = sp.diags(1 / sB) @ (0.5 * (KB + KB.T)) @ sp.diags(1 / sB)
    w, vec = spl.eigsh(KBs.tocsc(), k=4, sigma=-1e-3 / d.radius**2, which="LM")
    psi = vec[:, np.argsort(w)[1]] / sB  # an l = 1 mode of B (a rigid rotation)
    u = torch.as_tensor(d.SKEW @ psi, dtype=torch.float64)
    s = SigmaDualState(u.expand(1, len(c.sigma), -1).clone(), c.t_ref[None, :, None].expand(1, -1, d.n_cells).clone(),
                       torch.zeros(1, len(c.sigma), d.n_cells, dtype=torch.float64),
                       torch.full((1, d.n_cells), np.log(1e5), dtype=torch.float64))
    f_u, _ = c.hyper_forcing(s)
    ur = -c.SKEW(c.CURL(s.u))
    assert float(f_u.abs().max()) < 1e-8 * c.nu * float(c.SKEW(c.CURL(ur)).abs().max())


def test_isothermal_rest_over_terrain():
    c = core()
    L, V, E = len(c.sigma), c.dual.n_cells, c.dual.n_edges
    T0 = 260.0
    lnps = (np.log(1e5) - c.orography / (R_DRY * T0))[None]
    s = SigmaDualState(torch.zeros(1, L, E, dtype=torch.float64), torch.full((1, L, V), T0, dtype=torch.float64),
                       torch.zeros(1, L, V, dtype=torch.float64), lnps)
    nu = c.nu
    c.nu = 0.0
    try:
        t = c.tendency(s)
    finally:
        c.nu = nu
    assert float(t.u.abs().max()) < 1e-9
    assert float(t.temp.abs().max()) < 1e-9


def test_energy_inviscid():
    c = core()
    s = state(c, wind=5.0)
    nu, apvm = c.nu, c.apvm_tau
    c.nu, c.apvm_tau = 0.0, 0.0
    try:
        e0 = c.total_energy(s)
        for _ in range(12):
            s = c.step_imex_mass(s, 900.0)
        rel = float(c.total_energy(s) / e0 - 1)
    finally:
        c.nu, c.apvm_tau = nu, apvm
    assert abs(rel) < 2e-6, rel


def _partner_exchange_only(c, s, dt, n):
    """n partner steps alone (pₛ fixed): returns (u, KE + E* before, after, heating integrated)."""
    ps = torch.exp(s.lnps)
    u = s.u
    c.reset_partner()
    e0 = float(c.kinetic_energy_total(s))
    heat = torch.zeros_like(s.temp)
    for _ in range(n):
        u, dT = c.partner_step(u, ps, dt)
        heat = heat + dT
    s1 = SigmaDualState(u, s.temp, s.q, s.lnps)
    return u, e0, float(c.kinetic_energy_total(s1) + c.partner_energy(s1)), heat


def test_partner_exchange_closes_energy():
    """Wind + partners + heat: the energy that leaves the wind is held by A*, B* or heats A's cells (design.md §40)."""
    c = core()
    s = state(c)
    old = (c.partner_gamma, c.partner_heat)
    try:
        c.partner_gamma = 1 / (6 * 3600.0)
        u, e0, e1, heat = _partner_exchange_only(c, s, 1800.0, 12)
        ps = torch.exp(s.lnps)
        q = (CP * ps.unsqueeze(-2) * c.dsigma[:, None] / GRAVITY * heat * c.area_cell).sum()
        assert e1 < e0
        assert abs((e1 + float(q)) / e0 - 1) < 1e-6  # RK4 truncation; the loss itself is 3.5 % of e0
    finally:
        c.partner_gamma, c.partner_heat = old
        c.reset_partner()


def test_memoryless_partner_is_hyperdiffusion():
    """γ ≫ the flow's rates: an hour of exchange equals an hour of the wind's ∇⁴ (μ₁ shift aside)."""
    c = core()
    s = state(c)
    old = c.partner_gamma
    try:
        c.partner_gamma = 1 / 30.0
        u, _, _, _ = _partner_exchange_only(c, s, 10.0, 360)
        ref = s.u.clone()
        for _ in range(36):  # the same hour with explicit ∇⁴ (no μ₁): −ν(c_ζ L_r² + L_d²)u, p̄/pₛ,e weighting
            ps = torch.exp(s.lnps)
            fac = c.cell_mean(ps)[..., None, None] / c.C2E(ps).unsqueeze(-2)
            lr, ld = -c.SKEW(c.CURL(ref)), c.GRAD(c.DIV(ref))
            ref = ref - 100.0 * c.nu * fac * (c.zeta_hyper_scale * (-c.SKEW(c.CURL(lr))) + c.GRAD(c.DIV(ld)))
        du, dr = u - s.u, ref - s.u
        assert float((du - dr).norm() / dr.norm()) < 0.05
    finally:
        c.partner_gamma = old
        c.reset_partner()
