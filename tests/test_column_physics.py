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
