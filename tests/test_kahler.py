"""Kähler form of the Π law and its conjugate momentum (design.md §28): the split into conversion, annihilation and
stimulated creation is exact and the conversion part does no work in the energy metric; the momentum is the leaky
integral of what the core itself changes."""

import math

import pytest
import torch

from ncore.stochastic.kahler import PARTS, amplitwist, energy_weights, generator, kahler_parts
from ncore.stochastic.pifield import PiField, day_mean_momentum, layout, past_momentum
from tests.test_pifield import F64, N_MAX, setup, tables  # noqa: F401

KINDS = ("x", "dx", "ddx", "v", "dv")


def phase_tables(core, seed=0, b_scale=0.05, tau_p=0.25):
    """A random law on the phase space (x, Π) in the layout scripts/pi_field_fit.py writes."""
    tb = tables(core, rotation=False, seed=seed)
    g = torch.Generator().manual_seed(seed + 5)
    P = tb["B"].shape[1]
    tb["B"] = b_scale * torch.randn(N_MAX + 1, P, len(KINDS) * P, generator=g, dtype=F64)
    tb["sx"] = torch.cat([tb["sx"], 2 * tb["sx"], 4 * tb["sx"], tb["sx"], 2 * tb["sx"]])
    tb["regressors"], tb["tau_p"] = list(KINDS), tau_p
    return tb


def test_parts_add_up_and_split_the_generator_into_twist_and_amplification():
    """The parts sum to the law; on every zonal wavenumber the conversion part is −iĤ with Ĥ Hermitian (no work:
    Re⟨ψ, −iĤψ⟩ = 0), annihilation only removes energy and stimulated creation only adds it."""
    g = torch.Generator().manual_seed(2)
    P = 7
    B = torch.randn(P, len(KINDS) * P, generator=g, dtype=F64)
    h = torch.rand(P, generator=g, dtype=F64) + 0.5
    parts = kahler_parts(B, KINDS, h)
    assert set(parts) == set(PARTS)
    assert torch.allclose(sum(parts.values()), B, atol=1e-13)
    for m in (0, 1, 4):
        G = generator(B, KINDS, h, m)
        H, Gam, tr = amplitwist(G)
        assert torch.allclose(H, H.conj().T, atol=1e-13) and torch.allclose(Gam, Gam.conj().T, atol=1e-13)
        assert torch.allclose(-1j * H - Gam, G, atol=1e-13)
        assert abs(tr - float(torch.diagonal(H).real.mean())) < 1e-14
        conv = generator(parts["conversion"], KINDS, h, m)
        assert torch.allclose(conv, -1j * H, atol=1e-13)
        psi = torch.randn(P, generator=g, dtype=F64) + 1j * torch.randn(P, generator=g, dtype=F64)
        work = lambda Gp: float((psi.conj() @ (Gp @ psi)).real)  # noqa: E731
        assert abs(work(conv)) < 1e-12 * float((psi.abs() ** 2).sum())
        assert work(generator(parts["annihilation"], KINDS, h, m)) <= 1e-12
        assert work(generator(parts["stimulated"], KINDS, h, m)) >= -1e-12
        rest = generator(parts["annihilation"] + parts["stimulated"] + parts["odd"], KINDS, h, m)
        assert torch.allclose(rest, -Gam, atol=1e-13)


def test_day_mean_momentum_is_the_mean_of_the_leaky_integral():
    """Π̇ = c − Π/τ from Π(0) = v0 with a constant core tendency c: its mean over the day is the closed form."""
    for tau in (0.25, 1.0):
        v0, c = torch.tensor([0.7, -0.2], dtype=F64), torch.tensor([1.3, 0.4], dtype=F64)
        n = 20000
        t = (torch.arange(n, dtype=F64) + 0.5) / n
        v = v0[:, None] * torch.exp(-t / tau) + tau * c[:, None] * (1 - torch.exp(-t / tau))
        assert torch.allclose(day_mean_momentum(v0, c, tau), v.mean(-1), rtol=1e-7)


def test_past_momentum_is_the_leaky_integral_of_the_past_tendency():
    """Constant past: no momentum. A steady trend c per day over the three days given: Π = τ(1 − a³) c."""
    g = torch.Generator().manual_seed(4)
    xbar = torch.zeros(3, 5, 11, dtype=F64)
    x = torch.randn(2, 5, 11, generator=g, dtype=F64)
    c = torch.randn(2, 5, 11, generator=g, dtype=F64)
    doy = torch.tensor([10, 200])
    assert past_momentum([x, x, x, x], xbar, doy, 0.5).abs().max() < 1e-14
    for tau in (0.25, 1.0):
        a = math.exp(-1 / tau)
        got = past_momentum([x - j * c for j in range(4)], xbar, doy, tau)
        assert torch.allclose(got, tau * (1 - a**3) * c, atol=1e-13)
        # and it continues into the day: the day mean of a momentum that starts there under the same trend is τ c
        # up to the days not given
        assert torch.allclose(day_mean_momentum(tau * c, c, tau), tau * c, atol=1e-13)


def test_momentum_integrates_what_the_core_itself_changed(setup):  # noqa: F811
    """Π ← ρΠ + τ(1 − ρ)/Δt (Δstate − Δt × the Π field's own forcing): a state change that the Π field made itself
    leaves the momentum alone, a change by the core feeds it."""
    mesh, ops, core, state, lat, lon = setup
    pi = PiField(core, phase_tables(core), noise=0.0, evolution="flow", ledger_every=0)
    n_steps = 16
    dt = 1 / n_steps
    rho = math.exp(-dt / pi.tau_p)
    gain = pi.tau_p * (1 - rho) / dt
    g = torch.Generator().manual_seed(6)
    M = pi.deg.shape[0]
    c0 = torch.randn(1, pi.P, M, generator=g, dtype=F64)
    d = torch.randn(1, pi.P, M, generator=g, dtype=F64)
    core_change = torch.randn(1, pi.P, M, generator=g, dtype=F64)
    pi.advance_momentum(c0, n_steps)
    assert pi.mom.abs().max() == 0
    pi._d_last = d
    pi.advance_momentum(c0 + dt * d, n_steps)  # only the Π field moved the state
    assert pi.mom.abs().max() < 1e-13
    pi._d_last = d
    pi.advance_momentum(c0 + 2 * dt * d + core_change, n_steps)
    assert torch.allclose(pi.mom, gain * core_change, atol=1e-12)
    pi._d_last = None
    pi.advance_momentum(c0 + 2 * dt * d + core_change, n_steps)  # no change: it decays
    assert torch.allclose(pi.mom, rho * gain * core_change, atol=1e-12)
    pi.reset()
    assert pi.mom is None


def test_momentum_start_and_momentum_part_of_the_forcing(setup):  # noqa: F811
    """With a law that has only the momentum block C = k 1, the forcing is k Π / day: Π from ``momentum_start`` at
    the first sub-step, then moved on by the change of the state."""
    mesh, ops, core, state, lat, lon = setup
    L = len(core.sigma)
    tb = phase_tables(core)
    P = tb["B"].shape[1]
    k = 0.4
    tb["B"] = torch.zeros_like(tb["B"])
    i0 = KINDS.index("v") * P
    tb["B"][:, :, i0:i0 + P] = k * torch.eye(P, dtype=F64)
    tb["sx"], tb["sd"] = torch.ones(len(KINDS) * P, dtype=F64), torch.ones(P, dtype=F64)
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0)
    s_a, s_b = state(1, seed=3), state(1, seed=9)
    doy = torch.tensor([100])
    v0 = 1e-3 * PiField.pack(state(1, seed=5))
    pi.momentum_start(v0)
    f = pi.forcing(core, s_a, doy, 86400.0, 16)
    keep = (pi.deg > 0).to(F64)  # the law has no n = 0 part
    want = k * ((v0 @ pi.fwd) * keep) @ pi.inv
    assert torch.allclose(f(s_a).zeta, want[:, :L] / 86400.0, rtol=1e-9, atol=1e-25)
    mom0 = pi.mom.clone()
    d0 = pi._d_last.clone()
    f.begin_step(core, s_a, 5400.0)  # the first sub-step: the forcing of the start stands
    f.begin_step(core, s_b, 5400.0)  # the state has moved on
    dt = 1 / 16
    rho = math.exp(-dt / pi.tau_p)
    inc = (PiField.pack(s_b) - PiField.pack(s_a)) @ pi.fwd - dt * d0
    want_mom = rho * mom0 + pi.tau_p * (1 - rho) / dt * inc
    assert (pi.mom - want_mom).abs().max() < 1e-10 * want_mom.abs().max()
    want = k * (pi.mom * keep) @ pi.inv
    assert torch.allclose(f(s_b).zeta, want[:, :L] / 86400.0, rtol=1e-9, atol=1e-25)


def test_kahler_ledger_books_no_work_for_the_conversion(setup):  # noqa: F811
    """The ledger of a law on x′ alone: the conversion part does no work on the anomaly energy, annihilation takes
    energy out, stimulated creation puts it in, and the three add up to ⟨x̃, W^½ B x′⟩."""
    mesh, ops, core, state, lat, lon = setup
    tb = tables(core, rotation=False, b_scale=0.3)
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1)
    s = state(2)
    doy = torch.tensor([40, 40])
    f = pi.forcing(core, s, doy, 86400.0, 16)
    f.begin_step(core, s, 5400.0)
    book = {k: v for k, v in pi.book.items() if k.startswith("law_")}
    tot = lambda name: sum(v for k, v in book.items() if k.startswith(f"law_{name}_"))  # noqa: E731
    ann, stim, conv = tot("annihilation"), tot("stimulated"), tot("conversion")
    assert (ann < 0).all() and (stim > 0).all()
    assert (conv.abs() < 1e-10 * (ann.abs() + stim)).all()
    # the whole law's work in the energy metric
    xa = PiField.pack(s) - pi.seasonal(pi.xbar, doy)
    c = xa @ pi.fwd
    d = torch.einsum("mpr,brm->bpm", pi.Bm, c)
    work = (c * pi.hm**2 * d).sum((-1, -2)) * 5400.0 / 86400.0 / pi.area
    assert torch.allclose(ann + stim + conv + tot("odd"), work, rtol=1e-9)
    assert all(k in pi.book for k in ("anomaly_energy_n1-5", "anomaly_energy_n6-12"))
    rows = layout(pi.fields, len(core.sigma))
    assert torch.allclose(pi.hm[:, pi.deg == 2][:, 0] ** 2, energy_weights(core, rows, 2), rtol=1e-12)


METRIC_KINDS = ("x", "dx", "c", "dc")


def metric_tables(core, k_c, seed=0):
    """A law whose only part is the metric block on the core's own change, K = ``k_c`` [P, P] (physical units)."""
    tb = tables(core, rotation=False, seed=seed)
    P = tb["B"].shape[1]
    tb["B"] = torch.zeros(N_MAX + 1, P, len(METRIC_KINDS) * P, dtype=F64)
    i0 = METRIC_KINDS.index("c") * P
    tb["B"][:, :, i0:i0 + P] = k_c
    tb["sx"], tb["sd"] = torch.ones(len(METRIC_KINDS) * P, dtype=F64), torch.ones(P, dtype=F64)
    tb["regressors"] = list(METRIC_KINDS)
    return tb


def test_metric_part_scales_the_cores_own_change_at_once(setup):  # noqa: F811
    """K = k 1: after a sub-step the resolved modes have moved by (1 + k) × (the change − what the Π field's own
    source did − the core's mean drift); the regressors of the tendency law hold nothing for c, and no mass is made."""
    mesh, ops, core, state, lat, lon = setup
    L = len(core.sigma)
    k = 0.3
    tb = metric_tables(core, k * torch.eye(2 * L + 1, dtype=F64))
    gen = torch.Generator().manual_seed(4)
    tb["drift"] = 1e-3 * torch.randn(tb["xbar"].shape, generator=gen, dtype=F64)
    tb["src"] = 1e-3 * torch.randn(tb["src"].shape, generator=gen, dtype=F64)
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1)
    assert pi.metric and not pi.momentum
    s0, s1 = state(1, seed=3), state(1, seed=9)
    doy = torch.tensor([200])
    f = pi.forcing(core, s0, doy, 86400.0, 16)
    assert float(f.reg[:, 2 * pi.P:].abs().max()) == 0.0  # c and dc are not part of the tendency law
    dt = 5400.0
    s2 = f.end_step(core, s0, s1, dt)
    keep = (pi.deg > 0).to(F64)
    c = (PiField.pack(s1) - PiField.pack(s0)) @ pi.fwd - (dt / 86400.0) * (f.drift_m + f.d_m)
    want = k * (c * keep) @ pi.inv
    assert float(f.d_m.abs().max()) > 0  # the source of the law is not counted as the core's change
    assert torch.allclose(s2.zeta - s1.zeta, want[:, :L], rtol=1e-9, atol=1e-12 * float(want[:, :L].abs().max()))
    assert torch.allclose(s2.temp - s1.temp, want[:, L:2 * L], rtol=1e-9, atol=1e-12 * float(want[:, L:2 * L].abs().max()))
    assert torch.equal(s2.div, s1.div) and torch.equal(s2.q, s1.q)
    mass = lambda s: float(ops.integrate(torch.exp(s.lnps)))  # noqa: E731
    assert abs(mass(s2) - mass(s1)) < 1e-12 * mass(s1)
    assert any(key.startswith("law_metric_") for key in pi.book)
    off = PiField(core, tb, noise=0.0, evolution="flow", metric="off")
    assert not off.metric and off.forcing(core, s0, doy, 86400.0, 16).end_step(core, s0, s1, dt) is s1


def test_hermitian_metric_part_conserves_the_deformed_energy():
    """ẋ = M L x with L a conversion (anti-Hermitian in the energy metric) and M = 1 + K: with the Hermitian part of
    K alone the deformed energy ⟨x̃, M⁻¹x̃⟩ stays; with the rest of K it does not."""
    from ncore.stochastic.kahler import metric_parts
    g = torch.Generator().manual_seed(11)
    P = 6
    h = torch.rand(P, generator=g, dtype=F64) + 0.5
    kinds = ("x", "c", "dc")
    B = torch.zeros(P, 3 * P, dtype=F64)
    B[:, P:] = 0.04 * torch.randn(P, 2 * P, generator=g, dtype=F64)
    mp = metric_parts(B, kinds, h)
    assert torch.allclose(mp["hermitian"][0] + mp["rest"][0], B[:, P:2 * P], atol=1e-14)
    assert torch.allclose(mp["hermitian"][1] + mp["rest"][1], B[:, 2 * P:], atol=1e-14)
    a = torch.randn(P, P, generator=g, dtype=F64) + 1j * torch.randn(P, P, generator=g, dtype=F64)
    Lc = (a - a.conj().T) / 2  # a conversion: anti-Hermitian in the energy metric
    m = 3
    to = lambda K, E: ((h[:, None] * K / h[None, :]) + 1j * m * (h[:, None] * E / h[None, :])).to(torch.complex128)  # noqa: E731
    eye = torch.eye(P, dtype=torch.complex128)
    x0 = torch.randn(P, generator=g, dtype=F64) + 1j * torch.randn(P, generator=g, dtype=F64)
    drift = {}
    for name in ("hermitian", "rest"):
        M = eye + to(*mp[name])
        if name == "hermitian":
            assert torch.allclose(M, M.conj().T, atol=1e-13) and float(torch.linalg.eigvalsh(M).min()) > 0
        Mh = eye + to(*mp["hermitian"])  # the deformed metric is that of the Hermitian part
        x1 = torch.linalg.matrix_exp(2.0 * M @ Lc) @ x0
        e = lambda x: float((x.conj() @ torch.linalg.solve(Mh, x)).real)  # noqa: E731
        drift[name] = abs(e(x1) - e(x0)) / e(x0)
    assert drift["hermitian"] < 1e-10 and drift["rest"] > 1e-3


def test_kahler_metric_is_positive_for_every_wavenumber_and_fields_can_be_left_out(setup):  # noqa: F811
    """metric="kahler": M(m) = 1 + sym(K̃) + i m anti(Ẽ) is a positive matrix for every degree n and every |m| ≤ n
    (eigenvalues of 1 + sym(K̃) inside the bounds, M(m) ≥ lo / 2), although the fitted K reverses some directions;
    ``metric_fields`` leaves the other fields to the core alone."""
    mesh, ops, core, state, lat, lon = setup
    L = len(core.sigma)
    P = 2 * L + 1
    gen = torch.Generator().manual_seed(21)
    tb = metric_tables(core, 0.9 * torch.randn(P, P, generator=gen, dtype=F64))
    assert METRIC_KINDS[-1] == "dc"
    tb["B"][:, :, -P:] = 0.3 * torch.randn(P, P, generator=gen, dtype=F64)
    lo, hi = 0.5, 2.0
    seen_reversed = False
    for mode in ("hermitian", "kahler"):
        pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, metric=mode, metric_bounds=(lo, hi))
        for n in range(1, pi.n_max + 1):
            i = int((pi.deg == n).nonzero()[0])
            h = pi.hm[:, i].double()
            kt = h[:, None] * pi.Km[i].double() / h[None, :]
            et = h[:, None] * pi.Em[i].double() / h[None, :]
            assert float((kt - kt.T).abs().max()) < 1e-9 * (1 + float(kt.abs().max()))
            assert float((et + et.T).abs().max()) < 1e-9 * (1 + float(et.abs().max()))
            for m in (0, n):
                M = torch.eye(P, dtype=torch.complex128) + kt.to(torch.complex128) + 1j * m * et.to(torch.complex128)
                ev = torch.linalg.eigvalsh((M + M.conj().T) / 2)
                if mode == "hermitian":
                    seen_reversed = seen_reversed or float(ev.min()) < 0
                else:
                    assert float(ev.min()) > lo / 2 - 1e-9
                    if m == 0:
                        assert float(ev.min()) > lo - 1e-9 and float(ev.max()) < hi + 1e-9
    assert seen_reversed  # the test law does reverse directions when it is only made Hermitian
    part = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, metric="kahler", metric_fields=["zeta", "lnps"])
    T = part.rows["temp"]
    assert float(part.Km[:, T, :].abs().max()) == 0 and float(part.Km[:, :, T].abs().max()) == 0
    assert float(part.Em[:, T, :].abs().max()) == 0 and float(part.Km.abs().max()) > 0
    with pytest.raises(ValueError):
        PiField(core, tb, noise=0.0, evolution="flow", metric="kahler", metric_fields=["q"])
