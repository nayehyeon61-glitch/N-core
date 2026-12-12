"""Condensation field (design.md §24): the phase change q → T keeps c_p T + L q at every point, acts only in rising
air above the critical relative humidity, never makes vapour, and its recorded increments replay exactly."""

import numpy as np
import pytest
import torch

from ncore.dynamics.moisture import LATENT_HEAT, q_sat
from ncore.dynamics.primitive import CP_DRY, R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.physics.moist import CondensationField

F64 = torch.float64


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    lat = torch.tensor(mesh.lat, dtype=F64)
    core = SigmaPrimitiveEquations(ops, torch.zeros_like(lat))
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]
    g = torch.Generator().manual_seed(3)

    def smooth():
        x = ops.inverse_laplacian(ops.inverse_laplacian(torch.randn(2, L, V, generator=g, dtype=F64)))
        return x / x.std()

    zeta = 3e-5 * torch.sin(2 * lat)[None, None] + 1e-5 * smooth()
    div = 5e-6 * smooth()
    temp = core.t_ref[:, None] + 15 * torch.cos(lat)[None, None] + 2 * smooth()
    lnps = torch.full((2, V), np.log(1e5), dtype=F64)
    p = core.sigma[:, None] * 1e5
    rh = (0.7 + 0.25 * torch.tanh(smooth())).clamp(0.3, 0.99)
    q = rh * q_sat(temp, p)
    return core, SigmaState(zeta, div, temp, q, lnps)


def test_phase_change_keeps_moist_enthalpy_and_only_condenses(setup):
    core, s = setup
    cf = CondensationField(core, rh_crit=0.8, tau_h=3.0)
    dT, dq = cf.increments(core, s, 5400.0)
    assert (dq <= 0).all()
    assert dq.abs().max() > 0
    assert torch.allclose(CP_DRY * dT + LATENT_HEAT * dq, torch.zeros_like(dT), atol=1e-9)


def test_condensation_needs_rising_air_and_moisture(setup):
    core, s = setup
    cf = CondensationField(core, rh_crit=0.8, tau_h=3.0)
    dT, dq = cf.increments(core, s, 5400.0)
    psi, chi = core.streamfunctions(s)
    omega_p = core.vertical(s, psi, chi)[2]
    p = core.pressure(s)
    rh = s.q / q_sat(s.temp, p)
    assert (dq[omega_p >= 0] == 0).all()
    assert (dq[rh < 0.79] == 0).all()
    # a relaxation towards RH_c q_s: condensing points never dry below RH_c q_s of their warmed temperature
    q1, t1 = s.q + dq, s.temp + dT
    c = dq < 0
    # (q_s(T, p/RH_c) is RH_c q_s(T, p) to within (1 − ε)(1 − RH_c) e_s/p, a few tenths of a per cent)
    assert (q1[c] >= 0.8 * q_sat(t1, p)[c] * (1 - 1e-2)).all()


def test_record_and_replay_give_the_same_state(setup):
    core, s = setup
    cf = CondensationField(core, rh_crit=0.8, tau_h=3.0)
    cf.start("record")
    a = cf(core, s, 5400.0)
    tape = cf.tape
    cf.start("replay", tape)
    b = cf(core, s, 5400.0)
    assert torch.equal(a.temp, b.temp) and torch.equal(a.q, b.q)
    assert cf.ledger()["precip_mm_day"] > 0


def test_planetary_heating_is_left_to_the_relaxation(setup):
    """heat_min_degree: the n < 6 part of the latent heating is removed (it is inside the climatological reference
    of the Newtonian relaxation), the moisture sink is not."""
    from ncore.stochastic.pifield import degrees
    core, s = setup
    full = CondensationField(core, scheme="ascent", rh_crit=0.3, gain=2.0)
    cut = CondensationField(core, scheme="ascent", rh_crit=0.3, gain=2.0, heat_min_degree=6)
    a, b = full(core, s, 5400.0), cut(core, s, 5400.0)
    assert torch.equal(a.q, b.q)
    deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
    dT_full, dT_cut = (a.temp - s.temp) @ core.hm_fwd, (b.temp - s.temp) @ core.hm_fwd
    lo = deg < 6
    assert dT_full[..., lo].abs().max() > 1e-6
    assert dT_cut[..., lo].abs().max() < 1e-9 * dT_full[..., lo].abs().max().item() + 1e-12
    assert torch.allclose(dT_cut[..., ~lo], dT_full[..., ~lo], atol=1e-10)


def test_seasonal_mean_heating_is_left_to_the_relaxation(setup, tmp_path):
    """heat_clim: the column heats with Q(x) − Q̄(season); the moisture sink is unchanged."""
    core, s = setup
    L, V = s.temp.shape[-2:]
    coef = np.zeros((5, L, V), dtype=np.float32)
    coef[0] = 1e-5  # K/s
    coef[1] = 2e-6
    path = tmp_path / "clim.npz"
    np.savez(path, coef=coef)
    full = CondensationField(core, scheme="ascent", rh_crit=0.3, gain=2.0)
    anom = CondensationField(core, scheme="ascent", rh_crit=0.3, gain=2.0, heat_clim=str(path))
    anom.set_day(torch.zeros(s.temp.shape[0]))  # 1 January: 1 + cos 0
    a, b = full(core, s, 5400.0), anom(core, s, 5400.0)
    assert torch.equal(a.q, b.q)
    assert torch.allclose(a.temp - b.temp, torch.full_like(a.temp, 1.2e-5 * 5400.0), atol=1e-6)
    anom.set_day(None)  # no date given: nothing is subtracted
    assert torch.equal(anom(core, s, 5400.0).temp, a.temp)


def test_residual_closure_keeps_state_dependence_and_books_moist_enthalpy(setup, tmp_path):
    """§25 residual closure: only the projection of the conditional mean on n ≤ N is given back to the relaxation;
    the scheme alone makes no moist enthalpy (c_p ΔT + L Δq = 0), the n < 6 cut destroys some."""
    from ncore.stochastic.pifield import degrees
    core, s = setup
    L, V = s.temp.shape[-2:]
    g = torch.Generator().manual_seed(5)
    coef = np.zeros((5, L, V), dtype=np.float32)
    coef[0] = 1e-5 * torch.randn(L, V, generator=g, dtype=F64).numpy()
    path = tmp_path / "clim_model.npz"
    np.savez(path, coef=coef)
    full = CondensationField(core, scheme="ascent", rh_crit=0.3)
    res = CondensationField(core, scheme="ascent", rh_crit=0.3, heat_clim=str(path), heat_clim_max_degree=5)
    res.set_day(torch.zeros(s.temp.shape[0]))
    a, b = full(core, s, 5400.0), res(core, s, 5400.0)
    assert torch.equal(a.q, b.q)
    deg = degrees(core.hm_mu, float(core.ops.mesh.radius))
    d = (a.temp - b.temp) @ core.hm_fwd  # what the closure took out, by mode
    want = torch.as_tensor(coef[0], dtype=F64) @ core.hm_fwd * 5400.0
    tol = 1e-5 * want.abs().max().item()  # the eigenbasis is held in single precision
    assert d[..., deg > 5].abs().max() < tol
    assert torch.allclose(d[..., deg <= 5], want[..., deg <= 5].expand_as(d[..., deg <= 5]), atol=tol)
    assert abs(full.ledger()["m_made_W_m2"]) < 1e-6
    cut = CondensationField(core, scheme="ascent", rh_crit=0.3, heat_min_degree=6)
    cut(core, s, 5400.0)
    assert cut.ledger()["m_made_W_m2"] < -1e-3


def test_residual_closure_follows_the_lead(setup, tmp_path):
    """§25.7: ``heat_clim_lead`` scales the closure by forecast day (lead counted by set_day, reset by the driver)."""
    core, s = setup
    L, V = s.temp.shape[-2:]
    coef = np.zeros((5, L, V), dtype=np.float32)
    coef[0] = 1e-5
    path = tmp_path / "clim_lead.npz"
    np.savez(path, coef=coef)
    full = CondensationField(core, scheme="ascent", rh_crit=0.3)
    one = CondensationField(core, scheme="ascent", rh_crit=0.3, heat_clim=str(path))
    led = CondensationField(core, scheme="ascent", rh_crit=0.3, heat_clim=str(path), heat_clim_lead=[1.0, 1.5])
    a = full(core, s, 3600.0).temp
    d0 = a - (one.set_day(torch.zeros(s.temp.shape[0])) or one(core, s, 3600.0)).temp
    for lead, f in ((1, 1.0), (2, 1.5), (3, 1.5)):  # the last factor is held
        led.set_day(torch.zeros(s.temp.shape[0]))
        assert led.lead == lead
        assert torch.allclose(a - led(core, s, 3600.0).temp, f * d0, rtol=1e-6, atol=1e-12)
    led.lead = 0  # a new forecast
    led.set_day(torch.zeros(s.temp.shape[0]))
    assert led.lead_scale() == 1.0
