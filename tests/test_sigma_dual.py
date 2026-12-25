"""The σ core with both manifolds carrying variables (design.md §38): mass, Coriolis work, viscosity on rigid
rotations, an isothermal atmosphere at rest over terrain, energy of the inviscid adiabatic core."""
import numpy as np
import pytest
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


def _modes(c, n_max, seed):
    """A random field on A's cells with A-cell modes of degree 1..n_max only, and its degree per mode."""
    g = torch.Generator().manual_seed(seed)
    a = float(c.dual.radius)
    n = torch.round((-1 + torch.sqrt(1 + 4 * c.hm_mu * a * a)) / 2)
    keep = (n >= 1) & (n <= n_max)
    coef = torch.randn(2, len(c.hm_mu), generator=g, dtype=torch.float64) * keep
    return coef @ c.hm_inv, n


def test_wind_increment_inverts_the_vertex_view():
    """Π's increments of (ζ, δ) on A's vertices become a rhombus wind whose vertex view is the increment: δ exactly,
    ζ in every mode the inverse holds (design.md §41)."""
    c = core()
    x, n = _modes(c, 8, 3)
    dz, dd = 1e-5 * x[0], 1e-5 * x[1]
    du = c.wind_increment(dz[None, None], dd[None, None])
    from ncore.dynamics.sigma_dual import SigmaDualState
    v = c.vertex_view(SigmaDualState(du, torch.zeros(1, 1, len(dz), dtype=torch.float64),
                                     torch.zeros(1, 1, len(dz), dtype=torch.float64), torch.zeros(1, len(dz),
                                                                                                  dtype=torch.float64)))
    assert float((v.div[0, 0] - dd).abs().max()) < 1e-9 * float(dd.abs().max())
    lo = (n >= 1) & (n <= 8)
    cz, cv = dz @ c.hm_fwd, v.zeta[0, 0] @ c.hm_fwd
    assert float((cv[lo] - cz[lo]).norm() / cz[lo].norm()) < 1e-8
    assert float(c.DIV(c.SKEW(c.C2V(dz @ c.rot_inverse()))).abs().max()) < 1e-12 * float(dz.abs().max())


def test_dual_ito_exchange_books_the_rhombus_energy():
    """The reservoir takes what the wind's ∇⁴ removes from the rhombi's kinetic energy and pays, on every path,
    exactly the kinetic energy the divergence-free kick adds there."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s = state(c)
    ex = DualItoExchange(c, tau_b_h=6.0, band=(2, 8), init="zero", c_visc=1.0, c_ape=0.0, spread_km=0.0)
    ex.generator = torch.Generator().manual_seed(0)
    dt = 1800.0
    f_u, _ = c.hyper_forcing(s)
    ps_e = c.C2E(torch.exp(s.lnps)).unsqueeze(-2)
    loss = -(2 * ps_e * c.dsigma[:, None] / GRAVITY * s.u * f_u * c.area_edge).sum() * dt
    s = ex.feed(c, s, dt)
    assert abs(float(ex.book["fed_visc"].sum() / loss - 1)) < 1e-10
    for _ in range(3):
        k0 = c.kinetic_energy_total(s)
        e0 = ex.energy()
        before = ex.book.get("realised", torch.zeros(1, dtype=torch.float64)).clone()
        s1 = ex.release(c, s, dt)
        dK = ex.book["realised"] - before
        assert abs(float((c.kinetic_energy_total(s1) - k0) / dK - 1)) < 1e-9
        assert abs(float((e0 - ex.energy()) / dK - 1)) < 1e-9
        assert float(c.DIV(s1.u - s.u).abs().max()) < 1e-12 * float((s1.u - s.u).abs().max())
        s = s1


def test_cfl_split_steps():
    """A step whose wind is too fast for it is taken as k equal steps (design.md §41.4), mass kept."""
    c = core()
    s = state(c, wind=40.0)
    k = int(np.ceil(float(s.u.abs().max()) * 3600.0 / (0.1 * c.dc_min)))
    assert k > 1
    ref = s
    for _ in range(k):
        ref = c.imex_step(ref, 3600.0 / k)
    c.cfl_max = 0.1
    try:
        out = c.step_imex_mass(s, 3600.0)
    finally:
        c.cfl_max = None
    assert float((out.u - ref.u).abs().max()) == 0.0
    assert abs(float(c.total_mass(out) / c.total_mass(s) - 1)) < 1e-12


def test_steps_that_carry_too_much_are_split():
    """``advective_number`` is a |u| Δt/d for a rigid rotation and has the layers crossed on top; a balanced jet far beyond
    √3 blows up within eight steps, and stays as it is when the steps are split by it (design.md §65.57)."""
    mesh = SphereMesh.icosahedral(3)
    c = SigmaDualCore(ManifoldOperators(mesh, dtype=torch.float64), torch.zeros(mesh.n_vertices, dtype=torch.float64),
                      scalar_order=4, pv_order=4)
    a, L, dt, U = mesh.radius, len(c.sigma), 14400.0, 95.0
    d = (c.area_cell * 2 / 3**0.5).sqrt()
    z, mid = torch.as_tensor(c.dual.x[:, 2]), c.dual.mid / np.linalg.norm(c.dual.mid, axis=1, keepdims=True)
    u = torch.as_tensor(U * (np.cross([0.0, 0.0, 1.0], mid) * c.dual.n_e).sum(1))
    lnps = np.log(1e5) - (a * 7.292e-5 * U + U**2 / 2) * z**2 / (R_DRY * 280.0)  # the wind's balance at 280 K
    flat = SigmaDualState(u.expand(1, L, -1), torch.full((1, L, len(z)), 280.0, dtype=torch.float64),
                          torch.full((1, L, len(z)), 1e-3, dtype=torch.float64), torch.full_like(lnps, np.log(1e5))[None])
    n = c.advective_number(flat, dt)  # nothing moves up or down over an even surface pressure
    want = 1.77 * U * dt * (1 - z**2).sqrt() / d
    assert float((n - want).abs().max()) < 0.03 * float(want.max())
    up = SigmaDualState(flat.u + 3.0 * c.GRAD(z) * a, flat.temp, flat.q, flat.lnps)  # a circulation towards the pole
    even = SigmaDualState(up.u * torch.linspace(-1, 1, L, dtype=torch.float64)[:, None], up.temp, up.q, up.lnps)
    ps = torch.exp(even.lnps - c.ln_p0)
    w = c._vmat(c.Wm, c.DIV(c.C2E(ps).unsqueeze(-2) * even.u) / ps.unsqueeze(-2))
    crossed = (w.abs() / (c.sigma[1:] - c.sigma[:-1])[:, None]).amax() * dt
    speed = 1.77 * dt * (2 * c.KE(even.u * even.u)).sqrt() / d
    assert float(crossed) > 0.05 and abs(float((c.advective_number(even, dt) - speed).amax()) / float(crossed) - 1) < 1e-9
    jet = SigmaDualState(flat.u, flat.temp, flat.q, lnps[None])
    assert float(c.advective_number(jet, dt).amax()) > 2.5
    out = {}
    for limit in (None, 1.7):
        c.cfl_total, c.cfl_splits, s = limit, 0, jet
        for _ in range(8):
            s = c.step_imex_mass(s, dt)
        out[limit] = float(s.u.abs().max())
        assert c.cfl_splits == (0 if limit is None else 8)
    assert not out[None] < 2 * U and abs(out[1.7] / U - 1) < 0.05


def test_local_stability_and_column_release():
    """§42: γ from each column's own profile is the reference γ on the reference profile; the column release
    (``release_profile="mass"``) still pays exactly the kinetic energy it adds, and kicks the light lowest layer no
    harder than the column."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s = state(c)
    ref = DualItoExchange(c, init="zero", c_visc=1.0, c_ape=1.0, spread_km=0.0)
    loc = DualItoExchange(c, init="zero", c_visc=1.0, c_ape=1.0, spread_km=0.0, stability="local")
    flat = type(s)(s.u, c.t_ref[None, :, None].expand_as(s.temp).clone(), s.q, s.lnps)
    g = loc.gamma_of(c, flat)
    assert float((g - ref.gamma[None, :, None]).abs().max() / ref.gamma.max()) < 1e-5
    with pytest.raises(ValueError):
        DualItoExchange(c, stability="column")
    ex = DualItoExchange(c, tau_b_h=6.0, band=(2, 8), init="zero", c_visc=1.0, c_ape=1.0, spread_km=0.0,
                         stability="local", release_profile="mass")
    ex.generator = torch.Generator().manual_seed(0)
    dt = 1800.0
    s = ex.feed(c, s, dt)
    ex.pool[:, -1] *= 50.0  # a reservoir piled up in the lowest layer
    for _ in range(3):
        k0 = c.kinetic_energy_total(s)
        e0 = ex.energy()
        before = ex.book.get("realised", torch.zeros(1, dtype=torch.float64)).clone()
        s1 = ex.release(c, s, dt)
        dK = ex.book["realised"] - before
        assert abs(float((c.kinetic_energy_total(s1) - k0) / dK - 1)) < 1e-9
        assert abs(float((e0 - ex.energy()) / dK - 1)) < 1e-9
        du = (s1.u - s.u).double()
        rms = du.pow(2).mean((0, 2)).sqrt()
        assert float(rms[-1]) < 2.0 * float(rms[:-1].mean())
        s = s1


def _fourth_core(level=3):
    if ("fourth", level) not in _CORE:
        mesh = SphereMesh.icosahedral(level)
        ops = ManifoldOperators(mesh, dtype=torch.float64)
        _CORE[("fourth", level)] = SigmaDualCore(ops, torch.zeros(len(mesh.xyz), dtype=torch.float64),
                                                 fourth_rotation=1.0)
    return _CORE[("fourth", level)]


def _rotation_wind(c, axis):
    """The rhombus wind of a rigid rotation (10 m/s at its equator) about ``axis``: (axis × r)·n at the crossing."""
    d = c.dual
    return torch.as_tensor(10.0 * np.einsum("ei,ei->e", np.cross(np.asarray(axis, float)[None], d.mid), d.n_e))


def test_fourth_rotation_exchanges_energy_and_spares_zonal_wind():
    """The rotation through the fourth direction (design.md §45): wind + fourth velocity keep their energy, a zonal
    wind is left alone and a meridional one turns into the fourth direction at N₄ = 2Ω₄ cos φ."""
    c = _fourth_core()
    s = state(c)
    ps = torch.exp(s.lnps)
    c.reset_partner()
    e0 = float(c.kinetic_energy_total(s))
    u = s.u
    for _ in range(24):
        u = c.fourth_step(u, ps, 900.0)
    s1 = SigmaDualState(u, s.temp, s.q, s.lnps)
    k1, f1 = float(c.kinetic_energy_total(s1)), float(c.fourth_energy(s1))
    assert f1 > 0.02 * e0  # energy did move
    assert abs((k1 + f1) / e0 - 1) < 1e-6  # RK4 truncation
    # one layer of a rigid rotation about the pole (zonal) and about an equatorial axis (meridional at lon 0 / 180)
    rate = {}
    for name, axis in (("zonal", (0, 0, 1)), ("meridional", (0, 1, 0))):
        c.reset_partner()
        uu = _rotation_wind(c, axis).expand(1, len(c.sigma), -1).clone()
        c.fourth_step(uu, torch.full_like(ps, 1e5), 1.0)
        rate[name] = c.fourth[0, 0].clone()  # ≈ ∂s/∂t over one second
    lat = np.arcsin(c.dual.x[:, 2])
    lon = np.arctan2(c.dual.x[:, 1], c.dual.x[:, 0])
    from ncore.dynamics.primitive import OMEGA
    expected = 2 * OMEGA * np.cos(lat) * (-10.0 * np.cos(lon))  # N₄ × the northward wind of the rotation about y
    err = (rate["meridional"].numpy() - expected) / np.abs(expected).max()
    assert np.sqrt(np.mean(err**2)) < 0.03 and np.abs(err).max() < 0.12
    # a zonal wind leaks only through the rhombus inner product's own error on the bisected mesh (first order in
    # the mean, not in the maximum: 1.3 % / 4.8 % at level 3, 0.66 % / 4.7 % at level 4; design.md §44.1)
    leak = rate["zonal"].numpy()
    assert np.sqrt(np.mean(leak**2)) < 0.02 * np.sqrt(np.mean(expected**2))
    assert np.abs(leak).max() < 0.06 * np.abs(expected).max()
    c.reset_partner()


def test_fixed_amplitude_control_releases_the_same_power_everywhere_and_books_nothing():
    """§52 control: without the reservoir (``fixed_specific``, c_visc = c_ape = 0) every column is kicked as if it
    held k J/kg: the expected release is Σ Δm k dt/τ_b, the kick is divergence-free, the (empty) pool stays empty."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s = state(c)
    k, tau, dt = 8.0, 6.0, 1800.0
    ex = DualItoExchange(c, tau_b_h=tau, band=(2, 8), init="zero", c_visc=0.0, c_ape=0.0, spread_km=0.0,
                         release_profile="mass", fixed_specific=k)
    ex.generator = torch.Generator().manual_seed(0)
    s = ex.feed(c, s, dt)
    assert float(ex.pool.abs().max()) == 0.0
    s1 = ex.release(c, s, dt)
    dm = ex._dm(c, s)
    want = (dm * k * dt / (tau * 3600.0)).sum()
    assert abs(float(ex.book["expected"].sum() / want - 1)) < 1e-9
    assert float(ex.book["quadratic"].sum()) > 0
    assert float(ex.pool.abs().max()) == 0.0
    assert float(c.DIV(s1.u - s.u).abs().max()) < 1e-12 * float((s1.u - s.u).abs().max())


def test_kick_gate_scales_the_release_layer_by_layer_and_keeps_the_rest_in_the_reservoir():
    """design.md §65.23: with a gate g [B, L, V] (the attractor controller's creation factor) the expected release is
    Σ Δm k g dt/τ_b; a layer with a uniform g gets the same kick times √g, and what is held back stays in the pool."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s = state(c)
    L, V = s.temp.shape[-2:]
    k, tau, dt = 8.0, 6.0, 1800.0
    kw = dict(tau_b_h=tau, band=(2, 8), init="zero", c_visc=0.0, c_ape=0.0, spread_km=0.0, release_profile="mass")
    g = torch.ones(1, L, V, dtype=torch.float64)
    g[:, :3] = 0.25

    class Gate:
        def kick_gate(self, lo, hi):
            assert (lo, hi) == (2, 8)
            return g

    du = []
    for gate in (None, Gate()):
        ex = DualItoExchange(c, fixed_specific=k, **kw)
        ex.generator = torch.Generator().manual_seed(0)
        ex.gate = gate
        s0 = ex.feed(c, s, dt)
        du.append(ex.release(c, s0, dt).u - s0.u)
        dm = ex._dm(c, s0)
        want = (dm * k * (1.0 if gate is None else g) * dt / (tau * 3600.0)).sum()
        assert abs(float(ex.book["expected"].sum() / want - 1)) < 1e-9
    assert torch.allclose(du[1][:, :3], 0.5 * du[0][:, :3]) and torch.allclose(du[1][:, 3:], du[0][:, 3:])
    # with a reservoir: the pool loses less
    left = []
    for gate in (None, Gate()):
        ex = DualItoExchange(c, **kw)
        ex.generator = torch.Generator().manual_seed(0)
        ex.gate = gate
        ex.feed(c, s, dt)
        ex.pool = torch.full_like(s.temp, 50.0) * ex._mpa(c, s)
        e0 = ex.energy()
        ex.release(c, s, dt)
        left.append(float((ex.energy() / e0).sum()))
    assert left[0] < left[1] < 1.0
    ex.gate = type("Bad", (), {"kick_gate": lambda self, lo, hi: g[:, :2]})()
    with pytest.raises(ValueError):
        ex.release(c, s, dt)


def test_dual_ito_exchange_route_pi_debits_the_release_without_a_kick():
    """§54: route="pi" leaves the state alone, debits the reservoir by exactly its release R = k Δt/τ_b and reports
    the release rate (W/m²) that drives the Π field's random force."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s = state(c)
    ex = DualItoExchange(c, tau_b_h=6.0, band=(2, 8), init="zero", c_visc=1.0, c_ape=1.0, spread_km=0.0,
                         stability="local", release_profile="mass", route="pi")
    dt = 1800.0
    s = ex.feed(c, s, dt)
    e0 = ex.energy()
    s1 = ex.release(c, s, dt)
    assert s1 is s
    rel = ex.book["expected"]
    assert torch.allclose(e0 - ex.energy(), rel, rtol=1e-9)
    assert torch.allclose(ex.rate, rel / (dt * float(c.area_cell.double().sum())), rtol=1e-12)
    assert float(rel.min()) > 0
    with pytest.raises(ValueError):
        DualItoExchange(c, route="pi", fixed_specific=1.0)
    # a reservoir that starts with its climatological content: released at that rate, decaying with τ_b
    pre = DualItoExchange(c, tau_b_h=6.0, band=(2, 8), init="zero", c_visc=1.0, c_ape=1.0, spread_km=0.0,
                          stability="local", release_profile="mass", route="pi", prefill_wm2=0.8)
    s2 = pre.feed(c, state(c), dt)
    pre.release(c, s2, dt)
    rel = pre.book["expected"]
    assert torch.allclose(pre.rate, rel / (dt * float(c.area_cell.double().sum())) + 0.8, rtol=1e-12)
    assert abs(pre._prefill_left - 0.8 * (1 - dt / (6 * 3600))) < 1e-12
    pre.reset()
    assert pre._prefill_left == 0.8


def test_dual_ito_exchange_pathwise_ledger_pays_what_the_force_injected():
    """§55: ledger="pathwise" starts the reservoir with τ_b × prefill as real content, pays exactly what the Π field
    booked (``debit``, either sign), reports content/τ_b as the rate and books an overdraft instead of a negative pool."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s = state(c)
    dt, tau, pre = 1800.0, 6.0, 0.8
    area = float(c.area_cell.double().sum())
    kw = dict(tau_b_h=tau, band=(2, 8), init="zero", c_visc=0.0, c_ape=0.0, spread_km=0.0, stability="local",
              release_profile="mass", route="pi", prefill_wm2=pre, ledger="pathwise")
    ex = DualItoExchange(c, **kw)
    s = ex.feed(c, s, dt)
    # c_visc = c_ape = 0 feeds nothing: the reservoir is its prefill (built on the first feed with a loss)
    ex2 = DualItoExchange(c, **{**kw, "c_visc": 1e-30})
    ex2.feed(c, state(c), dt)
    e0 = ex2.energy()
    assert torch.allclose(e0, torch.full_like(e0, tau * 3600 * pre * area), rtol=1e-6)
    pay = torch.tensor([0.1, -0.05], dtype=torch.float64)[: e0.shape[0]] * e0
    ex2.debit(pay)
    ex2.release(c, state(c), dt)
    assert torch.allclose(ex2.energy(), e0 - pay, rtol=1e-9)
    assert torch.allclose(ex2.rate, ex2.energy() / (tau * 3600 * area), rtol=1e-12)
    assert torch.allclose(ex2.book["realised"], pay, rtol=1e-12)
    ex2.debit(2 * ex2.energy())  # more than it holds: empty, and the overdraft is booked
    ex2.release(c, state(c), dt)
    assert float(ex2.energy().abs().max()) == 0.0 and float(ex2.book["overdraft"].min()) > 0
    with pytest.raises(ValueError):
        DualItoExchange(c, ledger="pathwise")  # the kick route already pays on every path


def test_hodge_polynomial_coriolis_does_no_work_and_keeps_gradients():
    """§56: P∘Q⊥∘P with P = p(SKEW CURL/λ_r) is still work-free; P maps a gradient to itself and SKEW ψ into SKEW(·)."""
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    c = SigmaDualCore(ops, torch.zeros(len(mesh.xyz), dtype=torch.float64), apvm_tau=3600.0, pv_order=4,
                      hodge_poly={"flux": [1.366, 5.052, -9.361, 2.943], "pv": [-1.0915, 1.0915]})
    s = state(c)
    ps = torch.exp(s.lnps - c.ln_p0)
    F = c.C2E(ps).unsqueeze(-2) * s.u
    cor = c.coriolis(s.u, F, ps)
    work = (c.area_edge * F * cor).sum()
    assert abs(float(work)) < 1e-12 * float((c.area_edge * F.abs() * cor.abs()).sum())
    rot = lambda x: c.SKEW(c.CURL(x))  # noqa: E731
    g = c.GRAD(torch.randn(1, 1, c.dual.n_cells, dtype=torch.float64))
    assert torch.allclose(c._hodge(g, c.hodge_flux, rot), g, atol=1e-12 * float(g.abs().max()))
    r = c.SKEW(torch.randn(1, 1, c.dual.cB.shape[0], dtype=torch.float64))
    assert float(c.DIV(c._hodge(r, c.hodge_flux, rot)).abs().max()) < 1e-10 * float(r.abs().max())


def test_hodge_polynomial_keeps_the_rigid_rotations():
    """§56 keep_l1: P is exactly 1 on B's discrete rigid rotations (SKEW of the l = 1 eigenvectors) and still no work."""
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    c = SigmaDualCore(ops, torch.zeros(len(mesh.xyz), dtype=torch.float64), pv_order=4,
                      hodge_poly={"flux": [1.5882, 2.1136, -28.6153, 48.6366, -23.6116], "keep_l1": True})
    rot = lambda x: c.SKEW(c.CURL(x))  # noqa: E731
    r = c.hodge_r1.unsqueeze(0)  # [1, 3, E]
    assert torch.allclose(c._hodge(r, c.hodge_flux, rot), r, atol=1e-10 * float(r.abs().max()))
    s = state(c)
    ps = torch.exp(s.lnps - c.ln_p0)
    F = c.C2E(ps).unsqueeze(-2) * s.u
    cor = c.coriolis(s.u, F, ps)
    assert abs(float((c.area_edge * F * cor).sum())) < 1e-12 * float((c.area_edge * F.abs() * cor.abs()).sum())


def test_dual_ito_exchange_returns_the_temperatures_loss_in_kind():
    """``ape_return="temperature"`` (design.md §65.27): the share of the reservoir that the diffusion of T fed goes
    back as a temperature increment of zero layer mean. The reservoir pays the available energy the increment adds
    (cross term and quadratic term of Lorenz's form), the layer gets back as uniform heat the enthalpy the feed
    took, and the wind kick gets the viscous share only. With nothing fed by the temperature it is the wind kick."""
    from ncore.stochastic.exchange import DualItoExchange

    c = core()
    s0 = state(c)
    dt = 1800.0
    kw = dict(tau_b_h=6.0, band=(2, 8), init="zero", spread_km=0.0)
    with pytest.raises(ValueError, match="ape_return"):
        DualItoExchange(c, ape_return="heat", **kw)

    def added(ex, s, s1):
        """The available energy the zero-mean part of the increment adds, and the layers' uniform part."""
        w = torch.exp(s.lnps).unsqueeze(-2) * c.area_cell
        mean = lambda x: (w * x).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)  # noqa: E731
        d = s1.temp - s.temp
        warm, th = mean(d), d - mean(d)
        dtp = c.balanced_temperature(type(s)(s.u, th, s.q, s.lnps))
        dtp = dtp - mean(dtp)
        tb = c.balanced_temperature(s)
        cg = CP * ex.gamma_of(c, s) * ex._dm(c, s)
        return (cg * ((tb - mean(tb)) * dtp + 0.5 * dtp**2)).sum((-1, -2)), warm, th

    # (a) only the temperature feeds the reservoir: no wind kick at all
    ex = DualItoExchange(c, c_visc=0.0, c_ape=1.0, ape_return="temperature", **kw)
    ex.generator = torch.Generator().manual_seed(0)
    s = ex.feed(c, s0, dt)
    assert float(ex.book["fed_ape"].sum()) > 0 and torch.allclose(ex._pool_a, ex.energy(), rtol=1e-12)
    for _ in range(3):
        e0, a0 = ex.energy(), ex._pool_a.clone()
        before = ex.book.get("realised_ape", torch.zeros(1, dtype=torch.float64)).clone()
        s1 = ex.release(c, s, dt)
        dA = ex.book["realised_ape"] - before
        assert float((s1.u - s.u).abs().max()) < 1e-6  # m/s: what rounding leaves of the pool's viscous share (with one thread)
        got, warm, th = added(ex, s, s1)
        assert float(th.abs().max()) > 0 and abs(float(got / dA - 1)) < 1e-9
        assert abs(float((e0 - ex.energy()) / dA - 1)) < 1e-9 and abs(float((a0 - ex._pool_a) / dA - 1)) < 1e-9
        # the uniform part is the enthalpy of what was paid, layer by layer summed
        dm = ex._dm(c, s)
        assert abs(float((CP * warm * dm).sum() / dA.sum() - 1)) < 1e-9
        s = s1
    # (b) nothing fed by the temperature: the wind kick alone, with the same random numbers
    out = {}
    for kind in ("wind", "temperature"):
        ex = DualItoExchange(c, c_visc=1.0, c_ape=0.0, ape_return=kind, **kw)
        ex.generator = torch.Generator().manual_seed(3)
        s = ex.feed(c, s0, dt)
        out[kind] = ex.release(c, ex.release(c, s, dt), dt)
    assert torch.equal(out["wind"].u, out["temperature"].u) and torch.equal(out["wind"].temp, out["temperature"].temp)
    # (c) both feed: each share pays for its own return, the reservoir for both
    ex = DualItoExchange(c, c_visc=1.0, c_ape=1.0, ape_return="temperature", **kw)
    ex.generator = torch.Generator().manual_seed(1)
    s = ex.feed(c, s0, dt)
    share = ex._pool_a / ex.energy()
    assert 0 < float(share) < 1 and abs(float(share - ex.book["fed_ape"] / (ex.book["fed_ape"] + ex.book["fed_visc"]))) < 1e-12
    e0, k0 = ex.energy(), c.kinetic_energy_total(s)
    s1 = ex.release(c, s, dt)
    dK, dA = ex.book["realised"], ex.book["realised_ape"]
    assert abs(float((c.kinetic_energy_total(s1) - k0) / dK - 1)) < 1e-9
    assert abs(float(added(ex, s, s1)[0] / dA - 1)) < 1e-9
    assert abs(float((e0 - ex.energy()) / (dK + dA) - 1)) < 1e-9
    if "limited" not in ex.book and "limited_ape" not in ex.book:  # the quadratic parts are the two shares
        exp = ex.book["expected"]
        assert abs(float(ex.book["quadratic"] / ((1 - share) * exp) - 1)) < 1e-9
        assert abs(float(ex.book["quadratic_ape"] / (share * exp) - 1)) < 2e-2  # over terrain the layers mix a little


def test_kinetic_energy_from_the_corners_keeps_the_total_and_calms_the_grid_in_strong_winds():
    """``ke_corners`` (design.md §65.66): off, the wind is driven by the cells' own energy; on, the whole globe's
    energy stays the same to rounding, and small disturbances of a 100 m/s rotation, which the vector-invariant form
    lets grow (Hollingsworth et al. 1983), grow much less."""
    mesh = SphereMesh.icosahedral(2)
    ops = ManifoldOperators(mesh, dtype=torch.float64)
    make = lambda a: SigmaDualCore(ops, torch.zeros(mesh.n_vertices, dtype=torch.float64), scalar_order=4,  # noqa: E731
                                   pv_order=4, zeta_scale=0.5, ke_corners=a)
    c, m = make(0.0), make(-0.37)
    assert c.KE_drive is c.KE
    u = 30.0 * torch.randn(3, c.dual.n_edges, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    total = lambda k: (c.area_cell * k).sum(-1)  # noqa: E731
    assert torch.allclose(total(m.KE_drive(u * u)), total(c.KE(u * u)), rtol=1e-12)
    assert float((m.KE_drive(u * u) - c.KE(u * u)).abs().max()) > 1.0
    # one internal mode with 10 m/s waves on the rotation, [φ, u] linear: the largest growth a day
    n, d = mesh.n_vertices, c.dual
    wind = np.cross([0.36, 0.48, 0.8], d.mid / np.linalg.norm(d.mid, axis=1, keepdims=True))
    u0 = torch.as_tensor(100.0 * (wind * d.n_e).sum(1))
    eye, one = torch.eye(n + d.n_edges, dtype=torch.float64), torch.ones(1, n, dtype=torch.float64)
    p, w = eye[:, :n], eye[:, n:]

    def growth(k):
        flux = lambda x: k.coriolis(x[None], x[None], one)[0]  # noqa: E731
        du = 0.5 * (flux(u0 + w) - flux(u0 - w)) - k.GRAD(k.KE_drive(2 * u0 * w)) - 10.0 * k.GRAD(p)
        dp = -k.DIV(u0 * k.scalar_edge(p)) - 10.0 * k.DIV(w)
        return float(torch.linalg.eigvals(torch.cat([dp, du], 1)).real.max()) * 86400
    assert 0 < growth(m) < 0.7 * growth(c)
