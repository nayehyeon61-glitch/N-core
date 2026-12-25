"""Column physics on the fibres (design.md §14): flux form ⇒ exact column budgets, insolation, drag."""

import math

import numpy as np
import pytest
import torch

from ncore.dynamics.moisture import LATENT_HEAT, q_sat
from ncore.dynamics.primitive import CP_DRY, GRAVITY, KAPPA
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.physics import ColumnOptions, ColumnPhysics, daily_insolation


@pytest.fixture(scope="module")
def setup(mesh, ops):
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    lon = torch.tensor(mesh.lon, dtype=torch.float32)
    oro = 9.81 * 1500 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.05)
    core = SigmaPrimitiveEquations(ops, oro)
    land = (torch.sin(3 * lon) > 0.3).float()
    L, V = len(core.sigma), ops.mass.shape[0]
    p = core.sigma[:, None] * 1e5
    t = 300 * (p / 1e5) ** 0.19 - 10 * torch.sin(lat) ** 2  # ~6.5 K/km lapse rate
    t = t.clamp_min(205.0)[None]
    q = (0.8 * q_sat(t, p) * (p / 1e5) ** 2).clamp_max(0.02)
    zeta = 3e-5 * torch.sin(2 * lat)[None, None].expand(1, L, V).clone()
    s = SigmaState(zeta, torch.zeros(1, L, V), t, q, (math.log(1e5) - oro / (287.0 * 280.0))[None])
    ts = t[:, -1] + 2.0
    ins = daily_insolation(lat, torch.tensor([1.5e9], dtype=torch.float64))
    return core, land, s, {"ts": ts, "insolation": ins}


def _column(core, s):
    m = core.dsigma[:, None] * torch.exp(s.lnps).unsqueeze(-2) / GRAVITY
    return (m * (CP_DRY * s.temp.double() + LATENT_HEAT * s.q.double())).sum(1), (m * s.q.double()).sum(1)


def test_column_budgets_close(setup):
    """Σ m ΔX = boundary fluxes × dt for enthalpy and water: the physics is a divergence on each fibre."""
    core, land, s, bc = setup
    col = ColumnPhysics(core, land, {})
    dt = 3600.0
    s1, fl = col(s, dt, bc)
    e0, w0 = _column(core, s)
    e1, w1 = _column(core, s1)
    rhs_e = fl["sensible"] + LATENT_HEAT * fl["evaporation"] + fl["rad_atm"]
    rhs_w = fl["evaporation"] - fl["conv_precip"] - fl["ls_precip"]
    assert ((e1 - e0) / dt - rhs_e).abs().max() < 1e-3 * rhs_e.abs().max() + 0.5
    assert ((w1 - w0) / dt - rhs_w).abs().max() < 1e-3 * rhs_w.abs().max() + 1e-8
    assert torch.equal(s1.lnps, s.lnps)  # dry mass untouched


def test_surface_drag_takes_out_momentum(setup, ops):
    core, land, s, bc = setup
    col = ColumnPhysics(core, land, ColumnOptions(convection=False, condensation=False, radiation=False))
    psi, chi = core.streamfunctions(s)
    u0 = ops.velocity_xyz(psi, chi)
    _, _, u1, fl = col.boundary_layer(s.temp, s.q, u0, s.lnps, 3600.0, bc["ts"])
    m = core.dsigma[:, None] * torch.exp(s.lnps).unsqueeze(-2) / GRAVITY
    # column momentum changes only by the surface stress, Σ m Δu = −τ dt
    dmom = (m.unsqueeze(-1) * (u1 - u0)).sum(1)
    assert (dmom + fl["stress"] * 3600.0).abs().max() < 1e-3 * (fl["stress"] * 3600.0).abs().max() + 1e-3
    ke0, ke1 = (m * (u0**2).sum(-1)).sum(), (m * (u1**2).sum(-1)).sum()
    assert ke1 < ke0


def test_daily_insolation_matches_textbook():
    lat = torch.tensor(np.deg2rad(np.linspace(-89, 89, 179)), dtype=torch.float32)
    w = torch.cos(lat)
    days = torch.arange(0, 365, 5, dtype=torch.float64) * 86400 + 1.5e9 - (1.5e9 % (365.2422 * 86400))
    q = daily_insolation(lat, days)
    glob = float(((q * w).sum(-1) / w.sum()).mean())
    assert abs(glob - 1361 / 4) < 3  # S0/4
    # polar night: no sun at 89°N around the December solstice
    dec = daily_insolation(lat, torch.tensor([1.5e9 - (1.5e9 % (365.2422 * 86400)) + 354 * 86400.0]))
    assert dec[0, -1] < 1.0 and dec[0, 0] > 400


def test_held_suarez_forcing(setup):
    """Newtonian relaxation (Held & Suarez 1994): T_eq values, implicit step moves T toward T_eq, budget closes."""
    core, land, s, bc = setup
    col = ColumnPhysics(core, land, {"surface": False, "convection": False, "condensation": False,
                                     "radiation": False, "newtonian": True, "rayleigh_kf_days": 1.0})
    lnps = torch.full_like(s.lnps, math.log(1e5))
    teq, kt = col.held_suarez_teq(lnps)
    lat = col.lat
    eq, pole = lat.abs().argmin(), lat.abs().argmax()
    assert abs(float(teq[0, -1, eq]) - 315 * core.sigma[-1] ** (2 / 7)) < 1.0  # near-surface tropics
    assert float(teq.min()) >= 200.0 and float(teq[0, 0, pole]) == 200.0  # stratospheric floor
    assert abs(float(kt[0, -1, eq]) * 86400 - (1 / 40 + (1 / 4 - 1 / 40) * (core.sigma[-1] - 0.7) / 0.3)) < 3e-3
    dt = 5400.0
    s1, fl = col(s, dt, bc)
    teq_s, _ = col.held_suarez_teq(s.lnps)
    d0, d1 = (s.temp - teq_s).abs(), (s1.temp - teq_s).abs()
    assert (d1 <= d0 + 1e-4).all()
    m = core.dsigma[:, None] * torch.exp(s.lnps).unsqueeze(-2) / GRAVITY
    heat = (CP_DRY * (s1.temp - s.temp).double() * m).sum(1) / dt
    assert torch.allclose(heat, fl["newtonian_heating"].double(), rtol=1e-4, atol=1e-3)
    # Rayleigh friction acts only below σ_b and only removes kinetic energy
    assert (s1.zeta[:, core.sigma < 0.7] == s.zeta[:, core.sigma < 0.7]).all()
    c = 5400.0 * ((core.sigma[-1] - 0.7) / 0.3) / 86400
    ratio = float(s1.zeta[:, -1].norm() / s.zeta[:, -1].norm())
    assert abs(ratio - 1 / (1 + c)) < 2e-2


def test_dissipative_heating_closes_the_first_law(setup):
    """Friction with dissipative heating (Gay-Balmaz 2019): Σ m (c_p T + ½|u|²) is unchanged by the boundary-layer
    momentum exchange (no heat or water exchange), and the heating is ≥ 0 in every layer (second law)."""
    core, land, s, bc = setup
    opts = {"bl_scalars": False, "convection": False, "condensation": False, "radiation": False,
            "dissipative_heating": True}
    col = ColumnPhysics(core, land, opts)
    psi, chi = core.streamfunctions(s)
    u = core.ops.velocity_xyz(psi, chi)
    dt = 5400.0
    t1, q1, u1, fl = col.boundary_layer(s.temp, s.q, u, s.lnps, dt, bc["ts"])
    m = (core.dsigma[:, None] * torch.exp(s.lnps).unsqueeze(-2) / GRAVITY).double()
    e0 = (m * (CP_DRY * s.temp.double() + 0.5 * (u.double() ** 2).sum(-1))).sum(1)
    e1 = (m * (CP_DRY * t1.double() + 0.5 * (u1.double() ** 2).sum(-1))).sum(1)
    assert float(fl["dissipation"].max()) > 10.0  # W/m²
    assert float(((e1 - e0) / dt).abs().max()) < 0.01 * float(fl["dissipation"].max()) + 0.1  # float32 round-off
    assert (t1 >= s.temp - 1e-4).all() and (fl["entropy_production_friction"] >= 0).all()


def test_rain_friction_returns_the_condensate_potential_energy(setup):
    """Rain process (Gay-Balmaz 2019): condensate falling at terminal velocity heats the air by its potential energy
    above the surface, Σ_k c_k (Φ_k − Φ_s), and both entropy productions of the grid-resolved condensation are ≥ 0."""
    core, land, s, bc = setup
    p = core.sigma[:, None] * torch.exp(s.lnps).unsqueeze(-2)
    lev = torch.arange(len(core.sigma))[None, :, None]
    q = torch.where((lev >= 8) & (lev <= 14), 1.2 * q_sat(s.temp, p), s.q)  # supersaturated mid troposphere
    s2 = SigmaState(s.zeta, s.div, s.temp, q, s.lnps)
    base = {"surface": False, "convection": False, "condensation": True, "radiation": False}
    dt = 86400.0
    s_off, _ = ColumnPhysics(core, land, base)(s2, dt, bc)
    s_on, fl = ColumnPhysics(core, land, {**base, "rain_friction": True})(s2, dt, bc)
    m = core.dsigma[:, None] * torch.exp(s.lnps).unsqueeze(-2) / GRAVITY
    c = m * (q - s_on.q)
    pe = (c * (core.geopotential(s.temp, q) - core.orography.unsqueeze(-2))).sum(1)  # J/m²
    heat = (CP_DRY * m * (s_on.temp - s_off.temp)).sum(1)
    assert float(pe.max()) > 1e4
    assert torch.allclose(heat, fl["rain_dissipation"] * dt, rtol=1e-3, atol=1.0)
    assert float(((heat - pe).abs() / pe.clamp_min(1.0)).max()) < 0.1  # Δz = m R T / p vs the SB81 geopotential
    assert (fl["entropy_production_rain"] >= 0).all() and (fl["entropy_production_phase"] >= 0).all()
    assert float(fl["entropy_production_phase"].max()) > 0


def test_climatology_port_relaxes_to_the_reference(setup):
    """Open thermodynamic port (design.md §18): the Newtonian relaxation toward a climatological T given on pressure
    levels interpolates it to the σ levels (linear in ln p) and moves T toward it at the Held–Suarez rates."""
    core, land, s, bc = setup
    lev = torch.tensor([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0]) * 100
    ln_p = torch.log(lev)
    tref = (200.0 + 15.0 * (ln_p - ln_p[0]))[None, :, None].expand(1, 13, s.temp.shape[-1]).contiguous()
    opts = {"surface": False, "convection": False, "condensation": False, "radiation": False,
            "newtonian": True, "newtonian_ref": "climatology"}
    col = ColumnPhysics(core, land, opts)
    teq, kt = col.climatology_teq(s.lnps, tref, ln_p)
    lnp = torch.log(core.sigma[:, None] * torch.exp(s.lnps).unsqueeze(-2)).clamp(ln_p[0], ln_p[-1])
    assert torch.allclose(teq, 200.0 + 15.0 * (lnp - ln_p[0]), atol=1e-3)  # exact for a profile linear in ln p
    s1, fl = col(s, 86400.0, {**bc, "t_ref_p": tref, "ln_p": ln_p})
    assert ((s1.temp - teq).abs() <= (s.temp - teq).abs() + 1e-4).all()
    assert torch.isfinite(fl["newtonian_heating"]).all()


def test_long_range_boundary_conditions(setup):
    """design.md §34: the surface coupling at every latitude (hs_lat_power = 0), on the ocean alone (hs_ocean_only)
    and the absorbing layer under the lid (top_relax_days) change k_T only where they act; the defaults are
    Held & Suarez."""
    core, land, s, bc = setup
    base = {"surface": False, "convection": False, "condensation": False, "radiation": False, "newtonian": True}
    lnps = torch.full_like(s.lnps, math.log(1e5))
    kt = lambda **kw: ColumnPhysics(core, land, {**base, **kw}).held_suarez_teq(lnps)[1][0]  # noqa: E731
    k0, k_all, k_top = kt(), kt(hs_lat_power=0.0), kt(top_relax_days=5.0)
    k_sea = kt(hs_lat_power=0.0, hs_ocean_only=True)
    sig = core.sigma
    ka, ks = 1 / (40 * 86400), 1 / (4 * 86400)
    w = ((sig - 0.7) / 0.3).clamp_min(0)[:, None]
    assert torch.allclose(k_all, (ka + (ks - ka) * w).expand_as(k_all), rtol=1e-5)  # the same at every latitude
    assert (k_all >= k0 - 1e-12).all() and torch.equal(k_all[sig <= 0.7], k0[sig <= 0.7])
    assert torch.allclose(k_sea, ka + (ks - ka) * w * (1 - land), rtol=1e-5)  # land keeps the free-atmosphere rate
    top = sig < 0.15
    assert top.any() and torch.equal(k_top[~top], k0[~top])
    add = ((0.15 - sig[top]) / 0.15 / (5 * 86400))[:, None]
    assert torch.allclose(k_top[top] - k0[top], add.expand_as(k0[top]), rtol=1e-4, atol=1e-12)
    col = ColumnPhysics(core, land, {**base, "top_relax_days": 5.0, "hs_lat_power": 0.0})
    s1, _ = col(s, 5400.0, bc)  # the implicit step moves T toward T_eq, faster where the conditions act
    teq, _ = col.held_suarez_teq(s.lnps)
    s0, _ = ColumnPhysics(core, land, base)(s, 5400.0, bc)
    assert ((s1.temp - teq).abs() <= (s0.temp - teq).abs() + 1e-4).all()


def test_dry_adjustment_mixes_only_inverted_layers_and_keeps_the_enthalpy(setup):
    """design.md §34.4: adjacent layers whose potential temperature decreases upward are mixed to one θ with
    Σ T Δσ of the column unchanged; a stable column is returned as it is; off by default."""
    core, land, s, bc = setup
    assert not ColumnPhysics(core, land, {}).opt.dry_adjustment
    base = {"surface": False, "convection": False, "condensation": False, "radiation": False}
    col = ColumnPhysics(core, land, {**base, "dry_adjustment": True, "dry_adjustment_sweeps": 8})
    theta = lambda t: t * core.sigma[:, None] ** (-KAPPA)  # noqa: E731
    stable = (theta(s.temp)[:, :-1] >= theta(s.temp)[:, 1:]).all()
    assert stable and torch.equal(col.dry_adjustment(s.temp), s.temp)
    t = s.temp.clone()
    t[0, 4, :50] -= 12.0  # θ of layer 4 falls below that of layer 5 in fifty columns
    t[0, 9, 200:230] += 15.0  # layer 9 warmer than layer 8 above it: inverted
    assert (theta(t)[0, 4, :50] < theta(t)[0, 5, :50]).all()
    t1 = col.dry_adjustment(t)
    th1 = theta(t1)
    assert (th1[:, :-1] - th1[:, 1:]).min() > -0.05  # no inversion left (to the sweeps' tolerance)
    h = lambda x: (x.double() * core.dsigma[:, None].double()).sum(-2)  # noqa: E731
    assert torch.allclose(h(t1), h(t), rtol=1e-6)
    untouched = torch.ones(t.shape[-1], dtype=torch.bool)
    untouched[:50] = False
    untouched[200:230] = False
    assert torch.equal(t1[..., untouched], t[..., untouched])
    s_in = type(s)(s.zeta, s.div, t, s.q, s.lnps)
    s1, _ = col(s_in, 5400.0, bc)  # the step applies it
    assert torch.allclose(s1.temp, t1, atol=1e-5)
    above = (float(core.sigma[4]) + float(core.sigma[5])) / 2  # layers 0 … 4 only: the pair (4, 5) is left to itself
    part = ColumnPhysics(core, land, {**base, "dry_adjustment": True, "dry_adjustment_sweeps": 8, "dry_adjustment_above": above})
    assert torch.equal(part.dry_adjustment(t)[:, 5:], t[:, 5:]) and torch.equal(part.dry_adjustment(t)[:, 4, :50], t[:, 4, :50])
    t[0, 3, 400:420] -= 40.0  # and the pair (3, 4) is mixed
    t2 = part.dry_adjustment(t)
    assert (theta(t2)[0, 3, 400:420] >= theta(t2)[0, 4, 400:420] - 0.05).all() and torch.allclose(h(t2), h(t), rtol=1e-6)


def test_kt_sigma_from_pressure_is_the_nominal_sigma_on_sigma_layers(setup):
    """design.md §49: k_T read at the layer's p/pₛ equals the nominal-σ form on σ layers (they differ only on hybrid
    layers over high terrain)."""
    core, land, s, bc = setup
    base = {"surface": False, "convection": False, "condensation": False, "radiation": False, "newtonian": True,
            "top_relax_days": 5.0, "hs_lat_power": 0.0}
    k_nom = ColumnPhysics(core, land, base).held_suarez_teq(s.lnps)[1]
    k_p = ColumnPhysics(core, land, {**base, "kt_sigma": "pressure"}).held_suarez_teq(s.lnps)[1]
    assert torch.allclose(k_nom, k_p, rtol=1e-5, atol=1e-12)


def test_planetary_damping_acts_only_on_the_large_scales(setup, ops):
    """design.md §49: the planetary damping shrinks the anomaly's degrees n ≤ 5 and leaves the smaller scales."""
    from ncore.manifold.spectra import ModalSpectrum

    core, land, s, bc = setup
    base = {"surface": False, "convection": False, "condensation": False, "radiation": False, "newtonian": True,
            "hs_ka_days": 1e9, "hs_ks_days": 1e9}  # no local relaxation: only the planetary damping acts
    spec = ModalSpectrum(ops)
    col0 = ColumnPhysics(core, land, base)
    col = ColumnPhysics(core, land, {**base, "planetary_damping_days": 2.0})
    teq, _ = col.held_suarez_teq(s.lnps)
    s0, _ = col0(s, 86400.0, bc)
    s1, _ = col(s, 86400.0, bc)
    deg = torch.as_tensor(spec.degree)
    a0 = spec.coefficients(s0.temp - teq)
    a1 = spec.coefficients(s1.temp - teq)
    lev = (core.sigma > 0.15).nonzero().squeeze(-1)
    big, small = deg <= 5, deg > 5
    r = 86400.0 / (2 * 86400)
    rel = lambda x, y: float((x - y).norm() / y.norm())  # noqa: E731
    assert rel(a1[0][lev][:, big], a0[0][lev][:, big] / (1 + r)) < 1e-4
    assert rel(a1[0][lev][:, small], a0[0][lev][:, small]) < 1e-4
    top = (core.sigma <= 0.15).nonzero().squeeze(-1)
    assert torch.allclose(s1.temp[0, top], s0.temp[0, top])
