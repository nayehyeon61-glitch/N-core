"""Π field (design.md §22): the creation–annihilation law is a per-degree Gaussian transition fitted by regression;
its increment has no net circulation and makes no mass, its random force has the fitted covariance and is centred
over the members of an initial state."""

import math
import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.pifield import PiField, degrees, fit_operator, fit_seasonal, season_basis

F64 = torch.float64
N_MAX = 6


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    lat, lon = torch.tensor(mesh.lat, dtype=F64), torch.tensor(mesh.lon, dtype=F64)
    oro = 9.81 * 1500 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.1)
    core = SigmaPrimitiveEquations(ops, oro)
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]

    def state(batch, seed=3):
        g = torch.Generator().manual_seed(seed)

        def smooth():
            x = ops.inverse_laplacian(ops.inverse_laplacian(torch.randn(batch, L, V, generator=g, dtype=F64)))
            return x / x.std()

        zeta = 3e-5 * torch.sin(2 * lat)[None, None] + 1e-5 * smooth()
        temp = core.t_ref[:, None] + 15 * torch.cos(lat)[None, None] + 2 * smooth()
        z = torch.zeros(batch, L, V, dtype=F64)
        return SigmaState(zeta, z, temp, z.clone(), (np.log(1e5) - oro / (R_DRY * 280.0))[None].expand(batch, V).clone())

    return mesh, ops, core, state, lat, lon


def tables(core, rotation=True, b_scale=0.05, q_scale=1.0, seed=0):
    """A random law in the layout scripts/pi_field_fit.py writes."""
    g = torch.Generator().manual_seed(seed)
    L, V = len(core.sigma), core.ops.mass.shape[0]
    P = 2 * L + 1
    R = 2 * P if rotation else P
    A = torch.randn(N_MAX + 1, P, P, generator=g, dtype=F64)
    sd = torch.cat([torch.full((L,), 1e-6), torch.full((L,), 0.5), torch.tensor([1e-3])]).to(F64)
    sx = torch.cat([torch.full((L,), 1e-5), torch.full((L,), 3.0), torch.tensor([5e-3])]).to(F64)
    if rotation:
        sx = torch.cat([sx, 2 * sx])
    return {"n_max": N_MAX, "xbar": torch.zeros(3, P, V, dtype=F64), "src": torch.zeros(3, P, V, dtype=F64),
            "B": b_scale * torch.randn(N_MAX + 1, P, R, generator=g, dtype=F64),
            "Q": q_scale * (A @ A.transpose(1, 2) / P + 0.1 * torch.eye(P, dtype=F64)), "sx": sx, "sd": sd}


def test_seasonal_fit_recovers_mean_and_first_harmonic():
    doy = torch.arange(0, 1095) % 365
    g = torch.Generator().manual_seed(0)
    coef = torch.randn(3, 4, 5, generator=g, dtype=F64)
    x = torch.einsum("ns,spv->npv", season_basis(doy), coef)
    assert torch.allclose(fit_seasonal(x, doy), coef, atol=1e-10)


def test_fit_recovers_the_operator_and_the_noise_covariance():
    """d = B_n x + y with y ~ N(0, Q_n): the regression per degree returns B_n and Q_n within sampling error."""
    g = torch.Generator().manual_seed(1)
    deg = torch.cat([torch.full((2 * n + 1,), n) for n in range(0, 5)])
    T, R, P, M = 600, 6, 3, len(deg)
    B = 0.3 * torch.randn(5, P, R, generator=g, dtype=F64)
    A = torch.randn(5, P, P, generator=g, dtype=F64)
    Q = A @ A.transpose(1, 2) + 0.2 * torch.eye(P, dtype=F64)
    xh = torch.randn(T, R, M, generator=g, dtype=F64)
    z = torch.randn(T, P, M, generator=g, dtype=F64)
    C = torch.linalg.cholesky(Q)
    dh = torch.einsum("mpr,trm->tpm", B[deg], xh) + torch.einsum("mpq,tqm->tpm", C[deg], z)
    Bf, Qf, r2 = fit_operator(xh, dh, deg, 4, ridge=1e-8)
    assert Bf[0].abs().max() == 0 and Qf[0].abs().max() == 0  # the n = 0 mode is not part of the law
    for n in range(1, 5):
        se = 4 * float(Q[n].diagonal().max().sqrt()) / np.sqrt(T * (2 * n + 1))
        assert (Bf[n] - B[n]).abs().max() < se
        assert (Qf[n] - Q[n]).abs().max() < 0.15 * Q[n].abs().max()
    assert (r2[1:] > 0).all() and (r2[1:] < 1).all()


def test_rotation_regressor_is_the_longitude_derivative(setup):
    """J(x, a² sin φ) = ∂x/∂λ: the generator of rotations about the polar axis, O(h²) on the mesh."""
    mesh, ops, core, state, lat, lon = setup
    pi = PiField(core, tables(core))
    for m, f, df in ((1, torch.cos(lat) * torch.cos(lon), -torch.cos(lat) * torch.sin(lon)),
                     (3, torch.cos(lat) ** 3 * torch.cos(3 * lon), -3 * torch.cos(lat) ** 3 * torch.sin(3 * lon))):
        err = (pi.rotate(core, f[None]) - df[None]).square().mean().sqrt() / df.square().mean().sqrt()
        assert err < 0.03 * m, (m, float(err))
    # a zonal field does not turn: exactly for sin φ itself (J(b, b) = 0), to O(h²) for another function of latitude
    assert pi.rotate(core, torch.sin(lat)[None]).abs().max() < 1e-12
    assert pi.rotate(core, torch.sin(lat)[None] ** 2).abs().max() < 0.02


def test_drift_is_the_law_applied_degree_by_degree(setup):
    """With B_n = −c 1 (and no rotation columns) the drift is −c times the part of the anomaly in degrees 1 … N,
    the mean (n = 0) is left alone; with only rotation columns it is c ∂_λ of that part."""
    mesh, ops, core, state, lat, lon = setup
    L = len(core.sigma)
    P = 2 * L + 1
    s = state(2)
    tb = tables(core, rotation=False)
    tb["B"] = -0.2 * torch.eye(P, dtype=F64).expand(N_MAX + 1, P, P).clone()
    tb["B"][0] = 0  # as fit_operator leaves it
    tb["sx"], tb["sd"] = torch.ones(P, dtype=F64), torch.ones(P, dtype=F64)
    pi = PiField(core, tb, noise=0.0)
    x = PiField.pack(s)
    low = (x @ pi.fwd) @ pi.inv  # degrees 0 … N
    mean0 = ops.mean(x)[..., None]
    d = pi.drift(core, s, torch.tensor([10, 200]))
    assert torch.allclose(d, -0.2 * (low - mean0), rtol=1e-9, atol=1e-12 * float(x.abs().max()))
    assert ops.integrate(d).abs().max() < 1e-9 * ops.integrate(d.abs()).max()
    tb2 = tables(core, rotation=True)
    tb2["B"] = torch.cat([torch.zeros(N_MAX + 1, P, P, dtype=F64),
                          0.1 * torch.eye(P, dtype=F64).expand(N_MAX + 1, P, P)], -1)
    tb2["B"][0] = 0
    tb2["sx"], tb2["sd"] = torch.ones(2 * P, dtype=F64), torch.ones(P, dtype=F64)
    pi2 = PiField(core, tb2, noise=0.0)
    rot = pi2.rotate(core, x)
    want = 0.1 * ((rot @ pi2.fwd) @ pi2.inv - ops.mean(rot)[..., None])
    got = pi2.drift(core, s, torch.tensor([10, 200]))
    assert ((got - want).abs().amax(-1) < 1e-9 * want.abs().amax(-1)).all()


def test_source_follows_the_season(setup):
    mesh, ops, core, state, lat, lon = setup
    tb = tables(core)
    tb["B"] = torch.zeros_like(tb["B"])
    g = torch.Generator().manual_seed(4)
    tb["src"] = torch.randn(tb["src"].shape, generator=g, dtype=F64)
    pi = PiField(core, tb, noise=0.0, source=0.5)
    doy = torch.tensor([0, 91])
    d = pi.drift(core, state(2), doy)
    a = 2 * np.pi * doy.double() / 365.25
    want = 0.5 * (tb["src"][0][None] + torch.cos(a)[:, None, None] * tb["src"][1] + torch.sin(a)[:, None, None] * tb["src"][2])
    assert torch.allclose(d, want, atol=1e-12)


def test_random_force_has_the_fitted_covariance_and_is_centred(setup):
    """Spontaneous creation: y ~ N(0, Q_n) on every mode of degree n (in the units of the fit); the members of one
    initial state get forces that sum to zero and keep that variance."""
    mesh, ops, core, state, lat, lon = setup
    tb = tables(core)
    pi = PiField(core, tb, members=1)
    pi.generator = torch.Generator().manual_seed(5)
    y = pi.sample(300)
    c = (y @ pi.fwd) / tb["sd"][None, :, None]  # [batch, P, M] in the units of the fit
    assert c[:, :, pi.deg == 0].abs().max() < 1e-12
    for n in (1, 3, N_MAX):
        cn = c[:, :, pi.deg == n].permute(0, 2, 1).reshape(-1, c.shape[1])
        cov = cn.T @ cn / cn.shape[0]
        assert (cov - tb["Q"][n]).abs().max() < 0.2 * tb["Q"][n].abs().max(), n
    pi4 = PiField(core, tb, members=4)
    pi4.generator = torch.Generator().manual_seed(6)
    y4 = pi4.sample(400)
    assert y4.view(100, 4, *y4.shape[1:]).sum(1).abs().max() < 1e-12 * y4.abs().max() * 1e3
    c4 = (y4 @ pi4.fwd) / tb["sd"][None, :, None]
    cn = c4[:, :, pi4.deg == 3].permute(0, 2, 1).reshape(-1, c4.shape[1])
    assert abs(float((cn.T @ cn / cn.shape[0]).trace() / tb["Q"][3].trace()) - 1) < 0.1


def test_forcing_makes_no_mass_and_no_net_circulation(setup):
    """The pressure part is ∂pₛ/∂t with zero integral and the ζ part has no n = 0 mode: one day of the forced
    structure-preserving core keeps ∫pₛ dA to round-off, and a short step moves the state by the increment."""
    mesh, ops, core, state, lat, lon = setup
    s = state(2)
    pi = PiField(core, tables(core), members=2)
    pi.generator = torch.Generator().manual_seed(7)
    doy = torch.tensor([30, 30])
    f = pi.forcing(core, s, doy, 86400.0, 48)
    t = f(s)
    assert ops.integrate(t.zeta).abs().max() < 1e-10 * ops.integrate(t.zeta.abs()).max()
    assert ops.integrate(torch.exp(s.lnps) * t.lnps).abs().max() < 1e-10 * ops.integrate((torch.exp(s.lnps) * t.lnps).abs()).max()
    assert t.div.abs().max() == 0 and t.q.abs().max() == 0
    m0 = core.total_mass(s)
    s1 = core.integrate(s, 86400.0, 48, forcing=f)
    assert torch.isfinite(s1.zeta).all()
    assert ((core.total_mass(s1) - m0) / m0).abs().max() < 1e-12
    assert {"kinetic", "energy", "kinetic_random", "energy_random"} <= set(pi.book) and pi.book["energy"].shape == (2,)
    assert pi.book["seconds"] == pytest.approx(86400.0)
    # a 60 s step: forced − free = the increment × 60/86400 (the dynamics have no time to act on it)
    free = core.integrate(s, 60.0, 1)
    forced = core.integrate(s, 60.0, 1, forcing=f)
    dz = (forced.zeta - free.zeta) * 86400.0 / 60.0
    want = t.zeta * 86400.0
    assert (dz - want).square().mean().sqrt() < 0.05 * want.square().mean().sqrt()


def test_degrees_from_the_mesh_eigenvalues(setup):
    mesh, ops, core, state, lat, lon = setup
    deg = degrees(core.hm_mu, float(mesh.radius))
    for n in range(0, 8):
        assert int((deg == n).sum()) == 2 * n + 1


def test_flow_form_acts_on_the_current_state(setup):
    """evolution="flow": the generator is applied to the state of every sub-step. With A_n = −c 1 and no random force
    the forcing after ``begin_step`` on another state is −c/T times that state's anomaly in degrees 1 … N."""
    mesh, ops, core, state, lat, lon = setup
    L = len(core.sigma)
    P = 2 * L + 1
    tb = tables(core, rotation=False)
    tb["B"] = -0.3 * torch.eye(P, dtype=F64).expand(N_MAX + 1, P, P).clone()
    tb["sx"], tb["sd"] = torch.ones(P, dtype=F64), torch.ones(P, dtype=F64)
    s_a, s_b = state(1, seed=3), state(1, seed=9)
    doy = torch.tensor([100])
    for evolution, later in (("day", s_a), ("flow", s_b)):
        pi = PiField(core, tb, noise=0.0, evolution=evolution, ledger_every=0)
        f = pi.forcing(core, s_a, doy, 86400.0, 16)
        f.begin_step(core, s_a, 5400.0)
        f.begin_step(core, s_b, 5400.0)  # the state has moved on
        x = PiField.pack(later)
        want = -0.3 * ((x @ pi.fwd) @ pi.inv - ops.mean(x)[..., None])[:, :L] / 86400.0
        assert torch.allclose(f(s_b).zeta, want, rtol=1e-9, atol=1e-25), evolution


def test_random_force_of_the_flow_form_keeps_the_day_statistics(setup):
    """The sub-step process is AR(1) with the lifetime that gives the fitted day-to-day correlation, and its
    one-day mean has the fitted covariance Q_n; with lag1 = 0 it is white in time."""
    mesh, ops, core, state, lat, lon = setup
    K = 8
    rho = torch.tensor([0.0, 0.3, 0.9], dtype=F64)
    var, corr = PiField.day_mean_statistics(rho, K)
    assert var[0] == pytest.approx(1 / K) and corr[0] == 0
    # brute force: the covariance matrix of 2K AR(1) values
    idx = torch.arange(2 * K, dtype=F64)
    for r, v, c in zip(rho[1:], var[1:], corr[1:]):
        C = r ** (idx[:, None] - idx[None, :]).abs()
        w1 = torch.cat([torch.ones(K), torch.zeros(K)]).to(F64) / K
        w2 = torch.cat([torch.zeros(K), torch.ones(K)]).to(F64) / K
        assert v == pytest.approx(float(w1 @ C @ w1), rel=1e-12)
        assert c == pytest.approx(float(w1 @ C @ w2) / float(w1 @ C @ w1), rel=1e-9)
    tb = tables(core)
    tb["lag1"] = torch.full((N_MAX + 1,), 0.3, dtype=F64)
    pi = PiField(core, tb, evolution="flow")
    pi.generator = torch.Generator().manual_seed(11)
    rho_m, amp, rho_n = pi.lifetime(K, 86400.0 / K)
    assert PiField.day_mean_statistics(rho_n, K)[1][1:] == pytest.approx(0.3, abs=1e-6)
    days = []
    for _ in range(2):
        days.append(torch.stack([pi.advance(400, K, 86400.0 / K) for _ in range(K)]).mean(0))
    c = [(d @ pi.fwd) / tb["sd"][None, :, None] for d in days]
    sel = pi.deg == 4
    c0, c1 = (x[:, :, sel].permute(0, 2, 1).reshape(-1, x.shape[1]) for x in c)
    assert abs(float((c0.T @ c0 / c0.shape[0]).trace() / tb["Q"][4].trace()) - 1) < 0.1
    lag = float((c0 * c1).sum() / ((c0**2).sum() * (c1**2).sum()).sqrt())
    assert abs(lag - 0.3) < 0.06
    white = PiField(core, tables(core), evolution="flow")  # no lag1 in the tables: white in time
    assert white.lifetime(K, 10800.0)[2].abs().max() == 0


def test_ledger_is_the_work_done_on_the_flow(setup):
    """Booked work = energy of the forced run − energy of the free run over a few short sub-steps (the dissipation
    of the two runs differs only at second order)."""
    mesh, ops, core, state, lat, lon = setup
    s = state(2)
    tb = tables(core, b_scale=0.3)
    area = float(ops.mass.sum())
    for evolution in ("day", "flow"):
        pi = PiField(core, tb, members=2, evolution=evolution, ledger_every=1)
        pi.generator = torch.Generator().manual_seed(8)
        f = pi.forcing(core, s, torch.tensor([30, 30]), 86400.0, 144)
        forced = core.integrate(s, 2400.0, 4, forcing=f)
        free = core.integrate(s, 2400.0, 4)
        for name, i in (("kinetic", 0), ("energy", 1)):
            got = pi.book[name]
            want = (pi.energies(core, forced)[i] - pi.energies(core, free)[i]) / area
            assert ((got - want).abs() < 0.1 * want.abs()).all(), (evolution, name, got, want)
        assert pi.book["seconds"] == pytest.approx(2400.0)


def test_warm_start_conditions_the_random_force_on_yesterday(setup):
    """Given yesterday's day mean m of the random force, today's day mean has expectation lag1 · m (the fitted
    day-to-day correlation); a degree without memory forgets it."""
    mesh, ops, core, state, lat, lon = setup
    K, N = 8, 600
    tb = tables(core)
    tb["lag1"] = torch.full((N_MAX + 1,), 0.4, dtype=F64)
    tb["lag1"][2] = 0.0
    pi = PiField(core, tb, evolution="flow")
    pi.generator = torch.Generator().manual_seed(12)
    m0 = pi.sample(1)  # some pattern of the law's own shape, [1, P, V]
    pi.warm_start(m0.expand(N, -1, -1))
    pi.reset()  # the forecaster resets before a run: the past is kept
    today = torch.stack([pi.advance(N, K, 86400.0 / K) for _ in range(K)]).mean(0).mean(0)  # [P, V]
    c_today, c_prev = today @ pi.fwd, m0[0] @ pi.fwd
    for n, want in ((2, 0.0), (4, 0.4), (N_MAX, 0.4)):
        sel = pi.deg == n
        slope = float((c_today[:, sel] * c_prev[:, sel]).sum() / (c_prev[:, sel] ** 2).sum())
        assert abs(slope - want) < 0.08, (n, slope)
    assert pi._warm is None


def test_core_integrates_its_pi_field(setup):
    """Core v5: with ``core.pi`` set, ``core.integrate(..., doy=)`` is the same integration as passing the Π forcing
    by hand, and without ``doy`` (or with core.pi = None) it is the plain dynamics."""
    mesh, ops, core, state, lat, lon = setup
    s = state(2)
    doy = torch.tensor([40, 40])
    tb = tables(core)
    by_hand = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0)
    want = core.integrate(s, 7200.0, 4, forcing=by_hand.forcing(core, s, doy, 7200.0, 4))
    core.pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0)
    try:
        got = core.integrate(s, 7200.0, 4, doy=doy)
        plain = core.integrate(s, 7200.0, 4)
    finally:
        core.pi = None
    assert torch.allclose(got.zeta, want.zeta, rtol=0, atol=1e-18) and torch.allclose(got.lnps, want.lnps, rtol=0, atol=1e-14)
    free = core.integrate(s, 7200.0, 4)
    assert torch.equal(plain.zeta, free.zeta)
    assert (got.zeta - free.zeta).abs().max() > 0


def tables5(core, b_scale=0.05, seed=1):
    """A random law on all five fields (ζ, δ, T, q, ln pₛ) in the layout of design.md §27."""
    g = torch.Generator().manual_seed(seed)
    L, V = len(core.sigma), core.ops.mass.shape[0]
    P = 4 * L + 1
    A = torch.randn(N_MAX + 1, P, P, generator=g, dtype=F64)
    sd = torch.cat([torch.full((L,), 1e-6), torch.full((L,), 1e-6), torch.full((L,), 0.5), torch.full((L,), 3e-4),
                    torch.tensor([1e-3])]).to(F64)
    sx = torch.cat([torch.full((L,), 1e-5), torch.full((L,), 3e-6), torch.full((L,), 3.0), torch.full((L,), 1e-3),
                    torch.tensor([5e-3])]).to(F64)
    return {"n_max": N_MAX, "fields": ["zeta", "div", "temp", "q", "lnps"], "xbar": torch.zeros(3, P, V, dtype=F64),
            "src": torch.zeros(3, P, V, dtype=F64), "B": b_scale * torch.randn(N_MAX + 1, P, 2 * P, generator=g, dtype=F64),
            "Q": A @ A.transpose(1, 2) / P + 0.1 * torch.eye(P, dtype=F64), "sx": torch.cat([sx, 2 * sx]), "sd": sd}


def test_five_field_law_writes_divergence_and_water_without_mass_or_negative_water(setup):
    """§27: the Lagrangian law reads and writes ζ, δ, T, q and ln pₛ. Its δ part has no n = 0 mode (no net
    divergence), its pressure part makes no mass, and its q tendency never dries a layer below zero within a
    sub-step; the packed layout is the law's own."""
    mesh, ops, core, state, lat, lon = setup
    s = state(2)
    s = SigmaState(s.zeta, 1e-6 * torch.sin(lat)[None, None].expand_as(s.zeta).clone(), s.temp,
                   1e-3 * torch.ones_like(s.temp), s.lnps)
    pi = PiField(core, tables5(core), noise=1.0)
    pi.generator = torch.Generator().manual_seed(3)
    L = len(core.sigma)
    assert pi.P == 4 * L + 1 and pi.rows["q"] == slice(3 * L, 4 * L)
    x = pi.pack_state(s)
    assert x.shape[1] == pi.P and torch.equal(x[:, pi.rows["div"]], s.div) and torch.equal(x[:, pi.rows["q"]], s.q)
    f = pi.forcing(core, s, torch.tensor([100, 100]), 86400.0, 24)
    t = f(s)
    assert t.div.abs().max() > 0 and t.q.abs().max() > 0
    assert ops.integrate(t.div).abs().max() < 1e-10 * ops.integrate(t.div.abs()).max()
    assert ops.integrate(torch.exp(s.lnps) * t.lnps).abs().max() < 1e-10 * ops.integrate((torch.exp(s.lnps) * t.lnps).abs()).max()
    dry = SigmaState(s.zeta, s.div, s.temp, torch.zeros_like(s.q), s.lnps)
    assert f(dry).q.min() >= 0  # no water to take: the law can only add
    m0 = core.total_mass(s)
    s1 = core.integrate(s, 86400.0, 24, forcing=f)
    assert torch.isfinite(s1.temp).all() and torch.isfinite(s1.q).all()
    assert ((core.total_mass(s1) - m0) / m0).abs().max() < 1e-12
    assert {"kinetic", "energy", "latent"} <= set(pi.book)


def test_latent_convert_moves_the_laws_water_along_constant_moist_enthalpy(setup):
    """§27.7: with latent="convert" every change of q the law makes comes with −(L/c_p) δq of temperature (after the
    water limiter), so the law's own water action leaves m = c_p T + L q unchanged; "remove" is the fitted law."""
    from ncore.dynamics.sigma import CP_DRY
    from ncore.stochastic.pifield import LATENT
    mesh, ops, core, state, lat, lon = setup
    s = state(2)
    s = SigmaState(s.zeta, s.div, s.temp, 1e-3 * (1 + torch.sin(lat))[None, None].expand_as(s.temp).clone(), s.lnps)
    out = {}
    for mode in ("remove", "convert"):
        pi = PiField(core, tables5(core), noise=0.0, latent=mode)
        out[mode] = pi.forcing(core, s, torch.tensor([100, 100]), 86400.0, 24)(s)
    assert out["remove"].q.abs().max() > 0
    assert torch.equal(out["remove"].q, out["convert"].q) and torch.equal(out["remove"].zeta, out["convert"].zeta)
    dm = CP_DRY * (out["convert"].temp - out["remove"].temp) + LATENT * out["convert"].q
    assert dm.abs().max() < 1e-9 * (LATENT * out["convert"].q).abs().max()
    with pytest.raises(ValueError):
        PiField(core, tables5(core), latent="convert", write=["zeta", "temp", "lnps"])


def test_law_parts_add_up_and_the_annihilation_part_only_removes_energy(setup):
    """§52 control: the Kähler parts of the law add up to it; the law reduced to conversion + annihilation does no
    positive work in the energy metric (its symmetric part is negative semidefinite)."""
    from ncore.stochastic.kahler import PARTS

    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=4)
    full = PiField(core, tb, noise=0.0)
    split = [PiField(core, tb, noise=0.0, law_parts=[p]) for p in PARTS]
    assert torch.allclose(sum(p.Bm for p in split), full.Bm, rtol=1e-9, atol=1e-12 * float(full.Bm.abs().max()))
    ann = PiField(core, tb, noise=0.0, law_parts=["conversion", "annihilation"])
    P = full.P
    for m in range(1, ann.Bm.shape[0]):
        h = ann.hm[:, m]
        a = h[:, None] * ann.Bm[m, :, :P] / h[None, :]
        ev = torch.linalg.eigvalsh((a + a.T) / 2)
        assert float(ev.max()) <= 1e-9 * float(ev.abs().max() + 1e-300)
    with pytest.raises(ValueError):
        PiField(core, tb, noise=0.0, law_parts=["creation"])


def test_noise_drive_splits_the_random_force_into_annihilation_and_reservoir_parts(setup):
    """§54: the random force of degree n has the variance factor α_n ((1 − κ) + κ A_n/Ā_n) + (1 − α_n) R/R̄. With
    κ = 0 and no reservoir it is √α_n times the undriven force (same draws); with the reservoir at its mean release
    it is the undriven force; the members stay centred; the annihilation power read from the state is ≥ 0."""
    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    tb["Q_residual"] = 2.0 * tb["Q"]
    share = torch.linspace(0.2, 1.0, N_MAX + 1, dtype=F64)
    split = {"share": share, "abar": torch.full((N_MAX + 1,), 1e30, dtype=F64)}
    K, s = 4, state(8, seed=7)
    doy = torch.tensor([100] * 8)

    def rand(**kw):
        pi = PiField(core, tb, evolution="flow", members=K, ledger_every=0, **kw)
        pi.generator = torch.Generator().manual_seed(3)
        f = pi.forcing(core, s, doy, 86400.0, 8)
        return pi, f.rand

    def close(a, b):
        return float((a - b).abs().max()) <= 1e-9 * float(b.abs().max())

    base_pi, base = rand()
    _, resid = rand(noise_q="residual")
    assert close(resid @ base_pi.fwd, 2**0.5 * (base @ base_pi.fwd))
    pi, r0 = rand(noise_drive={"split": split, "kappa": 0.0, "rbar": 0.5})
    want = (base @ pi.fwd) * share.sqrt()[pi.deg.long()].to(base.dtype)
    assert close(r0 @ pi.fwd, want)
    assert float((r0.view(2, K, *r0.shape[1:]).sum(1)).abs().max()) < 1e-9 * float(r0.abs().max())

    class Reservoir:
        route = "pi"
        rate = torch.full((8,), 0.5, dtype=F64)

    pi = PiField(core, tb, evolution="flow", members=K, ledger_every=0,
                 noise_drive={"split": split, "kappa": 0.0, "rbar": 0.5})
    pi.set_exchange(Reservoir())
    pi.generator = torch.Generator().manual_seed(3)
    r1 = pi.forcing(core, s, doy, 86400.0, 8).rand
    assert close(r1, base)
    # the annihilation power of a state (energy metric) is never negative
    xa = pi.pack_state(s) - pi.seasonal(pi.xbar, doy)
    cx = xa @ pi.fwd
    from ncore.stochastic.kahler import PARTS
    reg = pi.regressors(core, xa, cx)
    ann = -((pi.hm**2)[None] * cx * torch.einsum("mpr,brm->bpm", pi.Bparts[PARTS.index("annihilation")], reg)).sum(1)
    A = torch.zeros(8, N_MAX + 1, dtype=F64).index_add_(1, pi.deg.long(), ann.double())
    assert float(A.min()) >= -1e-9 * float(A.abs().max())
    with pytest.raises(ValueError):
        PiField(core, tb, evolution="day", noise_drive={"split": split})


def test_pathwise_ledger_books_the_energy_of_the_reservoir_share(setup):
    """§55: under ledger "pathwise" every refresh of the random force books ⟨x̃, W δ⟩ + ½⟨δ, W δ⟩ of its reservoir
    share (variance share (1 − α_n)ρ / sc_n per mode) with the exchange; nothing is booked with an empty reservoir."""
    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    tb["Q_residual"] = 2.0 * tb["Q"]
    share = torch.linspace(0.2, 1.0, N_MAX + 1, dtype=F64)
    split = {"share": share, "abar": torch.full((N_MAX + 1,), 1e30, dtype=F64)}
    K, s = 4, state(8, seed=7)
    doy = torch.tensor([100] * 8)

    class Reservoir:
        route, ledger = "pi", "pathwise"

        def __init__(self, rate):
            self.rate, self.paid = torch.full((8,), rate, dtype=F64), torch.zeros(8, dtype=F64)

        def debit(self, e):
            self.paid = self.paid + e

    for rate in (0.5, 0.0):
        pi = PiField(core, tb, evolution="flow", members=K, ledger_every=0,
                     noise_drive={"split": split, "kappa": 0.0, "rbar": 0.5})
        ex = Reservoir(rate)
        pi.set_exchange(ex)
        pi.generator = torch.Generator().manual_seed(3)
        f = pi.forcing(core, s, doy, 86400.0, 8)
        xa = pi.pack_state(s) - pi.seasonal(pi.xbar, doy)
        cx = xa @ pi.fwd
        dl = pi.noise * (f.rand @ pi.fwd) * (1.0 / 8)
        e_m = ((pi.hm**2)[None] * (cx * dl + 0.5 * dl**2)).sum(1).double()
        frac = ((1 - share) * (rate / 0.5) / (share + (1 - share) * rate / 0.5))[pi.deg.long()]
        want = (frac[None] * e_m).sum(-1)
        assert torch.allclose(ex.paid, want, rtol=1e-6, atol=1e-12 * float(e_m.abs().max()))
        if rate == 0.0:
            assert float(ex.paid.abs().max()) == 0.0
        else:
            assert float(ex.paid.abs().max()) > 0


def test_full_closure_gates_the_stimulated_creation_and_books_the_law(setup):
    """§55: closure "full": the law's increment is B − (1 − g) B_stimulated with g = rate / R̄ per member, and the
    energy booked with the reservoir is (h/T) gain (⟨x̃, W d_ann⟩ + g ⟨x̃, W d_stim⟩ + ⟨x̃, W d_odd⟩)."""
    from ncore.stochastic.kahler import PARTS

    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    tb["Q_residual"] = 2.0 * tb["Q"]
    split = {"share": torch.linspace(0.2, 1.0, N_MAX + 1, dtype=F64), "abar": torch.ones(N_MAX + 1, dtype=F64)}
    s = state(8, seed=7)
    doy = torch.tensor([100] * 8)
    g = torch.linspace(0.0, 2.0, 8, dtype=F64)

    class Reservoir:
        route, ledger = "pi", "pathwise"
        rate = 0.5 * g

        def __init__(self):
            self.paid = torch.zeros(8, dtype=F64)

        def debit(self, e):
            self.paid = self.paid + e

    pi = PiField(core, tb, evolution="flow", members=4, ledger_every=0, noise=0.0,
                 noise_drive={"split": split, "rbar": 0.5, "closure": "full"})
    ex = Reservoir()
    pi.set_exchange(ex)
    xa = pi.pack_state(s) - pi.seasonal(pi.xbar, doy)
    cx = xa @ pi.fwd
    reg = pi.regressors(core, xa, cx)
    det = pi.pay_law(cx, reg, 3600.0, 86400.0)
    part = lambda n: torch.einsum("mpr,brm->bpm", pi.Bparts[PARTS.index(n)], reg)  # noqa: E731
    want = pi.gain * (torch.einsum("mpr,brm->bpm", pi.Bm, reg) - (1 - g)[:, None, None] * part("stimulated"))
    assert float((det - want).abs().max()) <= 1e-12 * float(want.abs().max())
    pw = lambda d: ((pi.hm**2)[None] * cx * d).sum((1, 2)).double()  # noqa: E731
    e = pi.gain * (pw(part("annihilation")) + g * pw(part("stimulated")) + pw(part("odd"))) / 24
    assert torch.allclose(ex.paid, e, rtol=1e-9)
    assert float(pw(part("annihilation")).max()) <= 0 and float(pw(part("stimulated")).min()) >= 0
    with pytest.raises(ValueError):
        PiField(core, tb, evolution="flow", noise_drive={"split": split, "closure": "nonsense"})


def test_harmonic_degrees_give_complete_degrees(setup):
    """§56: the true degree of each eigenmode (spherical-harmonic content with the cell-area quadrature) is
    non-decreasing along the eigenvalues and gives exactly 2n + 1 modes per degree where the mesh resolves the
    harmonics; the eigenvalue formula already merges degrees there. Tables carry their degree map to the Π field."""
    from ncore.stochastic.pifield import degrees, harmonic_degrees, mode_degrees

    mesh, ops, core, state, lat, lon = setup
    h = harmonic_degrees(core)
    assert bool((h[1:] >= h[:-1]).all())
    for n in range(0, 13):
        assert int((h == n).sum()) == 2 * n + 1
    e = degrees(core.hm_mu, float(core.ops.mesh.radius))
    assert any(int((e == n).sum()) != 2 * n + 1 for n in range(8, 16))
    assert torch.equal(mode_degrees(core, "harmonic"), h)
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    assert PiField(core, tb, evolution="flow").degree_map == "eigen"
    tb["degree_map"] = "harmonic"
    pi = PiField(core, tb, evolution="flow")
    assert pi.degree_map == "harmonic" and int(pi.deg.max()) == N_MAX
    with pytest.raises(ValueError):
        mode_degrees(core, "nonsense")


def test_noise_projection_keeps_angular_momentum_and_does_no_first_order_work(setup):
    """§56.6: noise_project ("l1", "energy"): no vorticity on the l = 1 modes and ⟨x̃, W y′⟩ = 0, with y′ the closest
    point to y in the energy metric W = hm² (projecting twice changes nothing)."""
    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    pi = PiField(core, tb, evolution="flow", members=1, ledger_every=0, noise_project=["l1", "energy"])
    g = torch.Generator().manual_seed(2)
    M = pi.hm.shape[-1]
    y = torch.randn(3, pi.P, M, generator=g, dtype=F64)
    cx = torch.randn(3, pi.P, M, generator=g, dtype=F64)
    yp = pi.project_noise(cx, y)
    l1 = pi.deg == 1
    assert int(l1.sum()) == 3
    assert float(yp[:, pi.rows["zeta"]][..., l1].abs().max()) == 0.0
    W = pi.hm**2
    work = (cx * W * yp).sum((-2, -1))
    assert float(work.abs().max()) < 1e-10 * float((cx.abs() * W * yp.abs()).sum((-2, -1)).max())
    assert torch.allclose(pi.project_noise(cx, yp), yp, atol=1e-12)
    with pytest.raises(ValueError):
        PiField(core, tb, evolution="day", noise_project=["energy"])


def test_transfer_phase_moves_the_forcing_east(setup):
    """§58: transfer h_nm = e^{−imα} turns a forcing into the same forcing moved east by α (zonal group SO(2));
    h = 1 changes nothing."""
    from scipy.special import sph_harm_y

    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    nm = np.array([(n, m) for n in range(7) for m in range(n + 1)])
    alpha = 0.4
    h = torch.as_tensor(np.exp(-1j * nm[:, 1] * alpha))[:, None].repeat(1, PiField(core, tb, evolution="flow").P)
    pi = PiField(core, tb, evolution="flow", members=1, ledger_every=0, transfer={"nm": nm, "h": h})
    xyz = np.asarray(core.ops.mesh.xyz, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    th, ph = np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0])
    f = lambda p: np.real(sph_harm_y(4, 3, th, p)) + 0.3 * np.real(sph_harm_y(2, 0, th, p))  # noqa: E731
    d = torch.as_tensor(f(ph))[None, None, :].repeat(1, pi.P, 1)
    out = pi.apply_transfer(d)
    ref = torch.as_tensor(f(ph - alpha))[None, None, :]
    assert float((out - ref).abs().max()) < 0.05 * float(ref.abs().max())
    pi1 = PiField(core, tb, evolution="flow", transfer={"nm": nm, "h": torch.ones(len(nm), pi.P)})
    assert torch.allclose(pi1.apply_transfer(d), d, atol=1e-12)
    with pytest.raises(ValueError):
        PiField(core, tb, evolution="day", transfer={"nm": nm, "h": h})


def test_transfer_mu_coupling_and_noise_gain(setup):
    """§59: the μ = sin φ term with A_nm = I (rank P) adds μ·d for a field inside the transfer's harmonics; a noise gain
    of 2 on every degree doubles the random force."""
    from scipy.special import sph_harm_y

    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    nm = np.array([(n, m) for n in range(7) for m in range(n + 1)])
    P = PiField(core, tb, evolution="flow").P
    eye = torch.eye(P, dtype=torch.complex128)[None].repeat(len(nm), 1, 1)
    pi = PiField(core, tb, evolution="flow", members=1, ledger_every=0,
                 transfer={"nm": nm, "h": torch.ones(len(nm), P), "mu_u": eye, "mu_v": eye})
    xyz = np.asarray(core.ops.mesh.xyz, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    th, ph = np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0])
    f = np.real(sph_harm_y(3, 2, th, ph))
    d = torch.as_tensor(f)[None, None, :].repeat(1, P, 1)
    out = pi.apply_transfer(d)
    ref = d * (1 + torch.as_tensor(xyz[:, 2]))
    assert float((out - ref).abs().max()) < 0.05 * float(ref.abs().max())
    p1 = PiField(core, tb, evolution="flow", members=1, ledger_every=0)
    p2 = PiField(core, tb, evolution="flow", members=1, ledger_every=0, noise_gain={"gain": 2 * torch.ones(8)})
    assert torch.allclose(p2.Cm, 2 * p1.Cm)


def test_transfer_balance_term(setup):
    """§59.7: the balance term with A_nm = I adds μ/(μ² + μ₀²)·d for a field inside the transfer's harmonics."""
    from scipy.special import sph_harm_y

    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.3, seed=5)
    nm = np.array([(n, m) for n in range(7) for m in range(n + 1)])
    P = PiField(core, tb, evolution="flow").P
    eye = torch.eye(P, dtype=torch.complex128)[None].repeat(len(nm), 1, 1)
    pi = PiField(core, tb, evolution="flow", members=1, ledger_every=0,
                 transfer={"nm": nm, "h": torch.ones(len(nm), P), "finv_u": eye, "finv_v": eye})
    xyz = np.asarray(core.ops.mesh.xyz, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    th, ph = np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0])
    d = torch.as_tensor(np.real(sph_harm_y(3, 2, th, ph)))[None, None, :].repeat(1, P, 1)
    mu = torch.as_tensor(xyz[:, 2])
    ref = d * (1 + mu / (mu**2 + math.sin(math.radians(15.0)) ** 2))
    out = pi.apply_transfer(d)
    assert float((out - ref).abs().max()) < 0.05 * float(ref.abs().max())


def test_source_after_the_transfer_is_added_as_it_is(setup):
    """§65.22: ``src_after`` is a seasonal source the transfer does not touch. With a transfer that moves every forcing
    east, a pattern given as ``src`` comes out moved, the same pattern given as ``src_after`` comes out as it is."""
    from scipy.special import sph_harm_y

    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=True, b_scale=0.0, seed=5)
    P = PiField(core, tb, evolution="flow").P
    nm = np.array([(n, m) for n in range(7) for m in range(n + 1)])
    transfer = {"nm": nm, "h": torch.as_tensor(np.exp(-1j * nm[:, 1] * 0.4))[:, None].repeat(1, P)}
    xyz = np.asarray(core.ops.mesh.xyz, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    f = torch.as_tensor(np.real(sph_harm_y(4, 3, np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0]))))
    pattern = torch.zeros(3, P, f.shape[0], dtype=F64)
    pattern[0] = f  # the annual mean; no annual cycle
    s, doy = state(1), torch.tensor([100])
    det = {}
    for where in ("none", "src", "src_after"):
        t = dict(tb)
        if where != "none":
            t[where] = pattern
        pi = PiField(core, t, noise=0.0, evolution="flow", ledger_every=0, transfer=transfer)
        det[where] = pi.forcing(core, s, doy, 86400.0, 16).det
    assert torch.allclose(det["src_after"] - det["none"], f[None, None].expand_as(det["none"]), atol=1e-12)
    moved = det["src"] - det["none"]
    assert float((moved - f).abs().max()) > 0.3 * float(f.abs().max())  # the transfer turned it
    assert torch.allclose(PiField(core, tb, evolution="flow").drift(core, s, doy) + f, PiField(core, {**tb, "src_after": pattern},
                          evolution="flow").drift(core, s, doy), atol=1e-12)


def test_law_after_the_transfer_is_added_as_it_is(setup):
    """§65.30: ``after`` is a second law, in physical units per day, that the transfer does not touch: blocks on the
    anomaly, its rotation and both times μ, μ². A push is a source of every sample's own, added the same way."""
    mesh, ops, core, state, lat, lon = setup
    P = 2 * len(core.sigma) + 1
    tb = tables(core, rotation=True)
    nm = np.array([(n, m) for n in range(7) for m in range(n + 1)])
    transfer = {"nm": nm, "h": torch.as_tensor(0.5 * np.exp(-1j * nm[:, 1] * 0.4))[:, None].repeat(1, P)}
    eye = torch.eye(P, dtype=F64).expand(N_MAX + 1, P, P)
    after = {"kinds": ["x", "dx", "mx", "mmdx"], "B": torch.cat([-0.3 * eye, 0.05 * eye, 0.2 * eye, -0.1 * eye], -1)}
    kw = dict(noise=0.0, evolution="flow", ledger_every=0, transfer=transfer)
    s, doy = state(2), torch.tensor([10, 200])
    base, pi = PiField(core, tb, **kw), PiField(core, {**tb, "after": after}, **kw)
    xa = PiField.pack(s) - base.seasonal(base.xbar, doy)
    modes = lambda f: (f @ base.fwd) @ base.inv  # noqa: E731
    low = lambda f: modes(f) - ops.mean(modes(f))[..., None]  # noqa: E731
    x, dx, mu = modes(xa), modes(base.rotate(core, xa)), torch.sin(lat)
    want = -0.3 * low(x) + 0.05 * low(dx) + 0.2 * low(x * mu) - 0.1 * low(dx * mu**2)
    d0, d1 = base.forcing(core, s, doy, 86400.0, 16).det, pi.forcing(core, s, doy, 86400.0, 16).det
    assert ((d1 - d0 - want).abs().amax(-1) < 1e-8 * want.abs().amax(-1)).all()
    assert ((pi.drift(core, s, doy) - base.drift(core, s, doy) - want).abs().amax(-1) < 1e-8 * want.abs().amax(-1)).all()
    pi.push = torch.randn(2, P, ops.mass.shape[0], generator=torch.Generator().manual_seed(0), dtype=F64) * want.abs().amax(-1, keepdim=True)
    d2 = pi.forcing(core, s, doy, 86400.0, 16).det
    assert torch.allclose(d2 - d1, pi.push, atol=0, rtol=1e-6)
    with pytest.raises(ValueError):
        PiField(core, {**tb, "after": {"kinds": ["x", "v"], "B": after["B"][..., :2 * P]}}, **kw)


def test_latitude_part_reads_the_anomaly_times_sin_latitude(setup):
    """The law's latitude part (design.md §65.22 (12)): a block c 1 on "mx" adds c times the part in degrees 1 … N of
    μ × (the anomaly as the modes hold it), μ = sin φ; on "mmdx" the same of μ² × its rotation. It is added to the
    law as it is, scaled by ``latitude`` (0 = off), and acts on the current state in the flow form."""
    mesh, ops, core, state, lat, lon = setup
    L = len(core.sigma)
    P = 2 * L + 1
    s = state(2)
    doy = torch.tensor([10, 200])
    tb = tables(core, rotation=True)
    tb["sx"], tb["sd"] = torch.ones(2 * P, dtype=F64), torch.ones(P, dtype=F64)
    eye = torch.eye(P, dtype=F64).expand(N_MAX + 1, P, P)
    zero = torch.zeros(N_MAX + 1, P, P, dtype=F64)
    base = PiField(core, tb, noise=0.0)
    x = PiField.pack(s)
    low = lambda f: (f @ base.fwd) @ base.inv - ops.mean((f @ base.fwd) @ base.inv)[..., None]  # noqa: E731
    xm = (x @ base.fwd) @ base.inv
    dxm = (base.rotate(core, x) @ base.fwd) @ base.inv
    mu = torch.sin(lat)
    tb["lat"] = {"kinds": ["mx", "mmdx"], "B": torch.cat([0.2 * eye, -0.1 * eye], -1)}
    tb0 = dict(tb, B=torch.cat([zero, zero], -1))  # the latitude part alone
    want = 0.2 * low(xm * mu) - 0.1 * low(dxm * mu**2)
    got = PiField(core, tb0, noise=0.0).drift(core, s, doy)
    assert ((got - want).abs().amax(-1) < 1e-9 * want.abs().amax(-1)).all()
    half = PiField(core, tb0, noise=0.0, latitude=0.5).drift(core, s, doy)
    assert torch.allclose(half, 0.5 * got, rtol=1e-12, atol=1e-30)
    # it is added to the law as it is, and latitude = 0 leaves the law alone
    d0 = base.drift(core, s, doy)
    assert ((PiField(core, tb, noise=0.0).drift(core, s, doy) - d0 - want).abs().amax(-1) < 1e-12 * d0.abs().amax(-1)).all()
    assert torch.equal(PiField(core, tb, noise=0.0, latitude=0.0).drift(core, s, doy), d0)
    # the flow form: the forcing of the moved state
    f = PiField(core, tb0, noise=0.0, evolution="flow", ledger_every=0).forcing(core, state(1, seed=3), doy[:1], 86400.0, 16)
    s_b = state(1, seed=9)
    f.begin_step(core, s_b, 5400.0)
    f.begin_step(core, s_b, 5400.0)
    xb = PiField.pack(s_b)
    xbm, dxbm = (xb @ base.fwd) @ base.inv, (base.rotate(core, xb) @ base.fwd) @ base.inv
    wantb = (0.2 * low(xbm * mu) - 0.1 * low(dxbm * mu**2))[:, :L] / 86400.0
    assert torch.allclose(f(s_b).zeta, wantb, rtol=1e-9, atol=1e-25)
    # tables that do not fit are refused
    with pytest.raises(ValueError):
        PiField(core, dict(tb, lat={"kinds": ["mx", "y"], "B": tb["lat"]["B"]}), noise=0.0)
    with pytest.raises(ValueError):
        PiField(core, dict(tb, lat={"kinds": ["mx"], "B": tb["lat"]["B"]}), noise=0.0)
    with pytest.raises(ValueError):
        PiField(core, dict(tables(core, rotation=False), lat={"kinds": ["mdx"], "B": eye.clone()}), noise=0.0)


def test_standing_moisture_source_adds_water_beside_the_law_and_dries_no_layer_below_zero(setup):
    """Design.md §65.22 (13): ``src_q`` [3, L, V] (kg/kg per day) is a seasonal source of water vapour beside a law
    that holds no moisture. The forcing's water tendency is its value at the day of year per second, scaled by
    ``source_q`` (0 = off); the law's other tendencies stay as they are; a layer is dried only as far as the water it
    holds within a sub-step; and the ledger books the water it adds as latent energy."""
    mesh, ops, core, state, lat, lon = setup
    L, V = len(core.sigma), ops.mass.shape[0]
    tb = tables(core, rotation=True, seed=5)
    g = torch.Generator().manual_seed(1)
    src_q = torch.zeros(3, L, V, dtype=F64)
    src_q[0] = 1e-4 * torch.randn(L, V, generator=g, dtype=F64)  # the annual mean: moistens here, dries there
    src_q[1] = 5e-5 * torch.cos(lat)[None]  # and an annual cycle
    doy = torch.tensor([0, 120])
    s = state(2)
    q = 1e-3 * torch.rand(2, L, V, generator=g, dtype=F64)
    q[:, :, : V // 2] = 2e-7  # nearly dry cells: a drying source may take no more than this within a sub-step
    s = SigmaState(s.zeta, s.div, s.temp, q, s.lnps)
    kw = dict(noise=0.0, evolution="flow", ledger_every=0)
    t0 = PiField(core, tb, **kw).forcing(core, s, doy, 86400.0, 16)(s)
    assert float(t0.q.abs().max()) == 0.0
    want = torch.einsum("ns,slv->nlv", season_basis(doy).to(F64), src_q) / 86400.0
    floor = -q * (16 / 86400.0)
    for scale in (1.0, 0.5):
        t = PiField(core, {**tb, "src_q": src_q}, source_q=scale, **kw).forcing(core, s, doy, 86400.0, 16)(s)
        assert torch.allclose(t.q, torch.maximum(scale * want, floor), rtol=1e-12, atol=1e-30)
        for name in ("zeta", "div", "temp", "lnps"):
            assert torch.equal(getattr(t, name), getattr(t0, name))
    hit = want < floor
    assert bool(hit.any()) and bool((~hit).any())  # the floor is met in the dry cells and not elsewhere
    off = PiField(core, {**tb, "src_q": src_q}, source_q=0.0, **kw)
    assert off.src_q is None and float(off.forcing(core, s, doy, 86400.0, 16)(s).q.abs().max()) == 0.0
    # the ledger: the latent energy of the water added over a sub-step, per unit mass of the atmosphere
    pi = PiField(core, {**tb, "src_q": src_q}, noise=0.0, evolution="flow", ledger_every=1)
    pi.reset()
    f = pi.forcing(core, s, doy, 86400.0, 16)
    f.begin_step(core, s, 5400.0)
    f0 = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1)
    f0.reset()
    g0 = f0.forcing(core, s, doy, 86400.0, 16)
    g0.begin_step(core, s, 5400.0)
    assert float((pi.book["latent"] - f0.book["latent"]).abs().max()) > 0.0
    assert torch.allclose(pi.book["kinetic"], f0.book["kinetic"], rtol=1e-12, atol=1e-30)
    with pytest.raises(ValueError):
        PiField(core, {**tb, "src_q": src_q[:, :-1]}, **kw)
