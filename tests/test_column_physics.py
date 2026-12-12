"""Column physics on the fibres (design.md §14): flux form ⇒ exact column budgets, insolation, drag."""

import math

import numpy as np
import pytest
import torch

from ncore.dynamics.moisture import LATENT_HEAT, q_sat
from ncore.dynamics.primitive import CP_DRY, GRAVITY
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
