"""The controller of the attractor's level: the pair set by hand and the rule network that learns it
(design.md §65.23)."""
import math

import pytest
import torch

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.attractor import AttractorControl, RuleController
from ncore.stochastic.pifield import PiField

F64 = torch.float64
N_MAX = 6
BANDS = [[3, 4], [5, 6]]


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    core = SigmaPrimitiveEquations(ops, torch.zeros(ops.mass.shape[0], dtype=F64))
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]
    P = 2 * L + 1
    g = torch.Generator().manual_seed(0)
    A = torch.randn(N_MAX + 1, P, P, generator=g, dtype=F64)
    tb = {"n_max": N_MAX, "xbar": torch.zeros(3, P, V, dtype=F64), "src": torch.zeros(3, P, V, dtype=F64),
          "B": torch.zeros(N_MAX + 1, P, P, dtype=F64), "Q": A @ A.transpose(1, 2) / P + 0.1 * torch.eye(P, dtype=F64),
          "sx": torch.ones(P, dtype=F64), "sd": torch.ones(P, dtype=F64)}
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0)
    x = torch.randn(1, P, V, generator=g, dtype=F64)
    cx = x @ pi.fwd  # a state inside the law's modes
    # the level: what this state itself holds at every vertex, on every day of the year (so that its ratio is 1 in
    # every class and that of amp · state is amp² in every class)
    mask = torch.stack([(pi.deg >= lo) & (pi.deg <= hi) for lo, hi in BANDS]).to(F64)
    xb = (cx.unsqueeze(1) * mask[None, :, None, :]) @ pi.inv
    lev = torch.zeros(3, len(BANDS), P, V, dtype=F64)
    lev[0] = xb[0].square()
    table = {"level": lev, "bands": BANDS, "lat_nodes": [0, 30, 60, 90], "floor": 0.2}
    return core, tb, pi, cx, table


def control(setup, **kw):
    core, tb, pi, cx, table = setup
    kw.setdefault("reference", "level")  # without a reference model in the table: e = u
    return AttractorControl(core, pi, {"tables": table, **kw})


def test_inside_the_dead_band_nothing_is_done(setup):
    cx, P = setup[3], setup[2].P
    ac = control(setup, fold=1.0, stretch=1.0, dead=0.5)
    assert ac.ratio(ac.bands_of(cx), 100).abs().max() < 1e-10  # the state the level was made from
    for amp in (1.0, 1.25, 0.8):  # energy within e^±0.5 of the level
        assert ac.refresh(amp * cx, 100).abs().max() == 0
    assert torch.allclose(ac.ratio(ac.bands_of(3.0 * cx.expand(2, -1, -1)), [10, 200])[:, :, :-1],
                          torch.full((2, 2, P - 1, 8), 2 * math.log(3.0), dtype=F64))


def test_fold_above_and_stretch_below_only_on_the_named_rows_and_bands(setup):
    core, tb, pi, cx, table = setup
    ac = control(setup, fields=["zeta"], fold=0.4, stretch=0.3, dead=0.0, rate_max=10.0, bands=[[5, 6]])
    inb = (pi.deg >= 5) & (pi.deg <= 6)
    Z, T = pi.rows["zeta"], pi.rows["temp"]
    for amp, sign in ((3.0, -1), (1 / 3.0, +1)):
        d = ac.refresh(amp * cx, 100)
        e, r = ac.last
        assert torch.allclose(e[:, :, Z], torch.full_like(e[:, :, Z], 2 * math.log(amp)))
        assert torch.allclose(r[:, :, Z], (-0.4 * e.clamp_min(0) + 0.3 * (-e).clamp_min(0))[:, :, Z])
        assert r[:, :, T].abs().max() == 0
        assert d[:, T].abs().max() == 0 and d[:, pi.rows["lnps"]].abs().max() == 0
        work = (d[:, Z] * ac.bands_of(amp * cx)[:, 0, Z]).sum()  # d/dt of the band's energy
        assert sign * work > 0
        c = d @ pi.fwd  # r varies slowly with latitude: what it makes stays near the band
        assert c[..., inb].pow(2).sum() > 0.8 * c.pow(2).sum()


def test_rate_is_bounded(setup):
    ac = control(setup, fold=5.0, stretch=5.0, dead=0.0, rate_max=0.25)
    ac.refresh(100.0 * setup[3], 100)
    assert torch.allclose(ac.last[1][:, :, :-1], torch.full_like(ac.last[1][:, :, :-1], -0.25))
    ac.refresh(0.01 * setup[3], 100)
    assert torch.allclose(ac.last[1][:, :, :-1], torch.full_like(ac.last[1][:, :, :-1], 0.25))


@pytest.mark.parametrize("amp", [4.0, 0.25])
def test_the_pair_brings_every_class_back_to_the_level_and_cannot_run_away(setup, amp):
    core, tb, pi, cx, table = setup
    ac = control(setup, fold=1.0, stretch=1.0, dead=0.1, rate_max=2.0)
    c = amp * cx.clone()
    u0 = ac.ratio(ac.bands_of(c), 100)[:, :, :-1]
    assert torch.allclose(u0, torch.full_like(u0, 2 * math.log(amp)))
    for _ in range(400):  # 20 days in steps of 0.05 day
        c = c + 0.05 * (ac.refresh(c, 100) @ pi.fwd)
    u = ac.ratio(ac.bands_of(c), 100)[:, :, :-1]
    assert torch.isfinite(u).all()
    assert u.abs().max() < 0.25  # at the edge of the dead band, from either side
    assert (u * u0 > 0).all()  # it does not overshoot to the other side


def test_creation_gate_closes_at_rho0_and_leaves_the_other_rows(setup):
    core, tb, pi, cx, table = setup
    ac = control(setup, creation={"rho0": 2.0, "max": 1.0, "fields": ["temp"]})
    g = torch.Generator().manual_seed(3)
    y = (torch.randn(1, pi.P, pi.fwd.shape[0], generator=g, dtype=F64) @ pi.fwd) @ pi.inv
    inb = (pi.deg >= 3) & (pi.deg <= 6)
    T, Z = pi.rows["temp"], pi.rows["zeta"]
    assert torch.equal(ac.scale_noise(y), y)  # before the first refresh
    ac.refresh(0.5 * cx, 100)  # below the level: G = max = 1
    assert torch.allclose(ac.scale_noise(y), y, atol=1e-12)
    ac.refresh(3.0 * cx, 100)  # energy 9 × the level ≥ ρ₀: closed
    out = ac.scale_noise(y)
    c, c0 = out @ pi.fwd, y @ pi.fwd
    tol = 1e-12 * c0.abs().max()
    assert c[:, T][..., inb].abs().max() < tol
    assert torch.allclose(c[:, T][..., ~inb], c0[:, T][..., ~inb], atol=tol)
    assert torch.allclose(out[:, Z], y[:, Z], atol=1e-12)
    ac.refresh(math.sqrt(1.5) * cx, 100)  # halfway: the variance is halved where the class sits at 1.5 × the level
    assert torch.allclose(ac.gate(ac._dev)[:, :, :-1], torch.full_like(ac._dev[:, :, :-1], 0.5))
    out = ac.scale_noise(y)
    assert torch.allclose((out @ pi.fwd)[:, T][..., inb], math.sqrt(0.5) * c0[:, T][..., inb], atol=tol)
    kg = ac.kick_gate(3, 6)  # the vorticity rows are not gated here
    assert kg.shape == (1, len(core.sigma), pi.fwd.shape[0]) and torch.allclose(kg, torch.ones_like(kg))
    ac2 = control(setup, creation={"rho0": 2.0})
    assert ac2.kick_gate(3, 6) is None
    ac2.refresh(math.sqrt(1.5) * cx, 100)
    assert torch.allclose(ac2.kick_gate(3, 6), torch.full_like(kg, 0.5))
    assert ac2.kick_gate(7, 9) is None


def test_the_ratio_a_forecast_starts_with_is_weather_and_fades_as_in_the_reference(setup):
    core, tb, pi, cx, table = setup
    K, nb = 8, len(BANDS)
    m0, s0, a0, eps = -0.1, 0.25, 0.6, 0.4
    ref = {**table, "mean_log": torch.full((nb, pi.P, K), m0, dtype=F64), "sd_log": torch.full((nb, pi.P, K), s0, dtype=F64),
           "ar1": torch.full((nb, pi.P, K), a0, dtype=F64)}
    ac = AttractorControl(core, pi, {"tables": ref, "fold": 1.0, "stretch": 1.0, "dead": 0.0, "rate_max": 5.0, "eps": eps})
    u0 = 2 * math.log(2.0)
    assert ac.refresh(2.0 * cx, 100, 5400.0).abs().max() == 0  # the first refresh: the ratio is its own reference
    for _ in range(63):
        d = ac.refresh(2.0 * cx, 100, 5400.0)
    t = 63 * 5400.0 / 86400.0  # the state did not move; nature would have gone back towards its mean
    want = (u0 - m0) * (1 - a0**t) / (s0 * math.sqrt(1 - (1 - eps**2) * a0 ** (2 * t)))
    e, r = ac.last
    assert torch.allclose(e[:, :, :-1], torch.full_like(e[:, :, :-1], want))
    assert torch.allclose(ac._dev[:, :, :-1], torch.full_like(e[:, :, :-1], u0 - m0))
    assert (d[:, pi.rows["zeta"]] * (cx @ pi.inv)[:, pi.rows["zeta"]]).sum() < 0  # so it is folded now
    ac.reset()
    assert ac.refresh(2.0 * cx, 100, 5400.0).abs().max() == 0
    with pytest.raises(ValueError):
        AttractorControl(core, pi, {"tables": {**ref, "ar1": torch.zeros(nb, pi.P, K + 1)}})


def test_the_pi_field_applies_it_and_resets_it(setup):
    core, tb, pi, cx, table = setup
    L, V = len(core.sigma), core.ops.mass.shape[0]
    spec = {"tables": table, "reference": "level", "fold": 0.5, "stretch": 0.5, "dead": 0.0, "rate_max": 5.0}
    pi2 = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1, attractor=spec)
    x = 3.0 * (cx @ pi.inv).expand(2, -1, -1)
    z = torch.zeros(2, L, V, dtype=F64)
    s = SigmaState(x[:, pi.rows["zeta"]], z.clone(), x[:, pi.rows["temp"]], z.clone(), torch.zeros(2, V, dtype=F64))
    f = pi2.forcing(core, s, torch.tensor([10, 200]), 86400.0, 16)
    want = pi2.attractor.refresh(pi2.pack_state(s) @ pi2.fwd, torch.tensor([10, 200]))
    assert torch.allclose(f.det, want, atol=1e-12)  # the law and the source of these tables are zero
    assert (f.det[:, pi.rows["zeta"]] * x[:, pi.rows["zeta"]]).sum() < 0  # folded
    for nm, v in (("log", 2 * math.log(3.0)), ("score", 2 * math.log(3.0)), ("score2", 4 * math.log(3.0) ** 2), ("rate", -math.log(3.0))):
        assert torch.allclose(pi2.book[f"attractor_{nm}_zeta_n3-4"], torch.full((2,), 5400.0 * v, dtype=F64))
    assert pi2.attractor.last is not None
    pi2.reset()
    assert pi2.attractor.last is None
    with pytest.raises(ValueError):
        PiField(core, tb, evolution="day", attractor=spec)
    with pytest.raises(ValueError):
        AttractorControl(core, pi, {"tables": table, "bands": [[1, 2]]})


def test_the_learned_law_starts_proportional_to_the_population_error_and_pairs_creation(setup, tmp_path):
    core, tb, pi, cx, table = setup
    Z, T = pi.rows["zeta"], pi.rows["temp"]
    kw = {"kp": 0.2, "adapt": False, "pair": 5.0, "pair_range": [0.5, 2.0]}
    ac = control(setup, law="learned", fields=["temp"], rate_max=0.3, learned=kw)
    two = torch.cat([2.0 * cx, 1.0 * cx])  # two members: the scores are 2 ln 2 and 0, the population's mean ln 2
    d = ac.refresh(two, 100, 5400.0)
    e, r = ac.last
    assert torch.allclose(e[0, :, T], torch.full_like(e[0, :, T], 2 * math.log(2.0))) and e[1, :, T].abs().max() < 1e-9
    want = 0.3 * math.tanh(-0.2 * math.log(2.0) / 0.3)  # the same rate for both: the population is what is tracked
    assert torch.allclose(r[:, :, T], torch.full_like(r[:, :, T], want))
    assert r[:, :, Z].abs().max() == 0 and d[:, Z].abs().max() == 0
    g = ac.creation_factor()  # creation is cut with the fold, on the controlled rows alone
    assert torch.allclose(g[:, :, T], torch.full_like(g[:, :, T], math.exp(5.0 * want)))
    assert torch.allclose(g[:, :, Z], torch.ones_like(g[:, :, Z]))
    y = (torch.randn(2, pi.P, pi.fwd.shape[0], generator=torch.Generator().manual_seed(1), dtype=F64) @ pi.fwd) @ pi.inv
    out, inb = ac.scale_noise(y), (pi.deg >= 3) & (pi.deg <= 6)
    assert torch.allclose((out @ pi.fwd)[:, T][..., inb], math.exp(2.5 * want) * (y @ pi.fwd)[:, T][..., inb])
    assert torch.allclose(out[:, Z], y[:, Z], atol=1e-12)
    assert ac.ctrl.updates == 0
    # with adaptation: the weights move against the error, are written once a forecast day and can be read back
    path = str(tmp_path / "w.pt")
    ac = control(setup, law="learned", learned={"kp": 0.0, "eta": 0.5, "save": path})
    for _ in range(17):
        ac.refresh(two, 100, 5400.0)
    assert ac.ctrl.updates == 17 and (ac.last[1][:, :, T] < 0).all()  # too much energy: it learned to fold
    back = control(setup, law="learned", learned={"weights": path, "adapt": False})
    assert back.ctrl.updates == 16  # written when the first forecast day was full
    assert (back.ctrl.W - ac.ctrl.W).abs().max() < 0.1 * ac.ctrl.W.abs().max()
    ac.reset()
    assert ac.ctrl.updates == 17 and ac.ctrl.C is None  # a new forecast keeps what was learned
    # only some layers, and the population's history day by day
    sig = torch.as_tensor(core.sigma).double()
    hist = str(tmp_path / "h.pt")
    ac = control(setup, law="learned", sigma=[float(sig[2]) - 1e-6, 1.0], history=hist, learned={"kp": 0.2, "adapt": False})
    assert ac.ctrl.G == len(BANDS) * 2 * (len(sig) - 2)
    for _ in range(32):
        ac.refresh(two, 100, 5400.0)
    r = ac.last[1]
    assert r[:, :, Z][:, :, :2].abs().max() == 0 and r[:, :, T][:, :, :2].abs().max() == 0 and (r[:, :, T][:, :, 2:] < 0).all()
    h = torch.load(hist, weights_only=False)
    assert [d["day"] for d in h["days"]] == [1, 2] and h["days"][0]["stats"].shape == (4, len(BANDS), pi.P)
    assert torch.allclose(h["days"][1]["stats"][0][:, T], torch.full((len(BANDS), len(sig)), math.log(2.0)))
    assert torch.allclose(h["days"][1]["stats"][1][:, T], torch.full((len(BANDS), len(sig)), math.log(2.0) ** 2))


def plant(ctrl, drift, noise=1.0, days=40, B=16, S=8, kappa=0.4, gain=10.0, seed=0):
    """A population of standard scores that returns to 0 at the rate kappa, wanders with unit variance (times
    noise²), is pushed by ``drift`` [G] and answers a rate U with gain · U; → (mean, variance, |U|) of the last
    quarter [G], per group."""
    g = torch.Generator().manual_seed(seed)
    G, dt = len(drift), 1 / 16
    d = torch.tensor(drift, dtype=F64)[None, :, None]
    e = noise * torch.randn(B, G, S, generator=g, dtype=F64)
    stats = []
    for k in range(int(days / dt)):
        U = ctrl.step(e, dt) if ctrl is not None else torch.zeros_like(e)
        e = e + dt * (-kappa * e + d + gain * U) + noise * math.sqrt(2 * kappa * dt) * torch.randn(e.shape, generator=g, dtype=F64)
        if k >= int(0.75 * days / dt):
            stats.append(torch.stack([e.mean((0, 2)), e.var((0, 2)), U.abs().mean((0, 2))]))
    return torch.stack(stats).mean(0)


def test_the_learned_law_removes_a_drift_of_the_population_and_leaves_its_weather():
    free = plant(None, [0.4, -0.2])
    assert abs(free[0, 0] - 1.0) < 0.2 and abs(free[0, 1] + 0.5) < 0.2  # without control: drift / kappa
    ctrl = RuleController(2)
    held = plant(ctrl, [0.4, -0.2])
    assert held[0].abs().max() < 0.15  # the population is back on the reference
    assert (held[1] > 0.8).all() and (held[1] < 1.2).all()  # and wanders as before
    e0 = torch.zeros(1, 2, 1, dtype=F64)
    ctrl.adapt = False
    ctrl.reset()
    U0 = ctrl.step(e0, 0.0).reshape(-1)  # what it learned: the rate that cancels the drift, −drift / gain
    assert torch.allclose(U0, torch.tensor([-0.04, 0.02], dtype=F64), atol=0.012)


def test_the_learned_law_leaves_a_population_on_the_attractor_alone():
    ctrl = RuleController(1)
    held = plant(ctrl, [0.0])
    assert held[2, 0] < 0.02 and abs(held[1, 0] - 1.0) < 0.2  # |U| per day; nothing is flattened


def test_the_learned_law_folds_classes_that_wander_too_far():
    free = plant(None, [0.0], noise=1.6)
    ctrl = RuleController(1, var_weight=1.0)
    held = plant(ctrl, [0.0], noise=1.6)
    assert free[1, 0] > 2.2 and held[1, 0] < 0.8 * free[1, 0]  # the variance comes down towards 1
    assert held[1, 0] > 0.9  # but not below nature's
    e = torch.tensor([-3.0, 3.0], dtype=F64).reshape(1, 1, 2)
    ctrl.adapt = False
    ctrl.reset()
    U = ctrl.step(e, 0.0).reshape(-1)
    assert U[0] > 0 and U[1] < 0  # stretch below the tube, fold above it


def test_rules_grow_where_no_rule_fires_and_the_weights_can_be_reloaded():
    ctrl = RuleController(2, grow={"threshold": 0.2, "share": 0.02, "max_rules": 4})
    g = torch.Generator().manual_seed(0)
    e = torch.randn(8, 2, 16, generator=g, dtype=F64)
    ctrl.step(e, 1 / 16)
    assert len(ctrl.c) == 3
    e[:, :, :2] = 6.0 + 0.1 * torch.randn(8, 2, 2, generator=g, dtype=F64)  # an eighth of the classes far above the tube
    U = ctrl.step(e, 1 / 16)
    assert len(ctrl.c) == 4 and abs(float(ctrl.c[-1]) - 6.0) < 0.2 and ctrl.W.shape == (2, 4, 7)
    assert torch.isfinite(U).all() and U.abs().max() <= ctrl.rate_max
    for _ in range(5):
        ctrl.step(e, 1 / 16)
    assert len(ctrl.c) == 4  # the tail has its rule now (and the bound holds)
    other = RuleController(2, adapt=False)
    other.load(ctrl.export())
    ctrl.adapt = False
    ctrl.reset()
    assert torch.allclose(other.step(e, 0.0), ctrl.step(e, 0.0))
    with pytest.raises(ValueError):
        RuleController(3).load(ctrl.export())
    with pytest.raises(ValueError):
        RuleController(1, eta=2.5)
