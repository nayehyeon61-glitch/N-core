"""The state tie of the small scales (design.md §65.26): the annihilation of the member's own structure that the
regression of the residual on the forecast asks for, and the innovation's share of the random force."""
import math
import os
import sys

import numpy as np
import pytest
import torch

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.pifield import PiField

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "topo"))

F64 = torch.float64
N_MAX = 6
N_MIN = 3


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    lat = torch.tensor(mesh.lat, dtype=F64)
    oro = torch.zeros(ops.mass.shape[0], dtype=F64)
    core = SigmaPrimitiveEquations(ops, oro)
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]
    P = 2 * L + 1

    def state(batch, seed=3):
        g = torch.Generator().manual_seed(seed)

        def smooth():
            x = ops.inverse_laplacian(torch.randn(batch, L, V, generator=g, dtype=F64))
            return x / x.std()

        zeta = 3e-5 * torch.sin(2 * lat)[None, None] + 1e-5 * smooth()
        temp = core.t_ref[:, None] + 15 * torch.cos(lat)[None, None] + 2 * smooth()
        z = torch.zeros(batch, L, V, dtype=F64)
        return SigmaState(zeta, z, temp, z.clone(), torch.full((batch, V), math.log(1e5), dtype=F64))

    g = torch.Generator().manual_seed(0)
    A = torch.randn(N_MAX + 1, P, P, generator=g, dtype=F64)
    tb = {"n_max": N_MAX, "xbar": torch.zeros(3, P, V, dtype=F64), "src": torch.zeros(3, P, V, dtype=F64),
          "B": torch.zeros(N_MAX + 1, P, P, dtype=F64), "Q": A @ A.transpose(1, 2) / P + 0.1 * torch.eye(P, dtype=F64),
          "sx": torch.ones(P, dtype=F64), "sd": torch.ones(P, dtype=F64)}
    rate = torch.zeros(P, N_MAX + 1, dtype=F64)
    rate[:L] = torch.linspace(0.1, 0.7, N_MAX + 1, dtype=F64)  # vorticity: stronger at the small scales
    rate[L:2 * L] = 0.2
    left = torch.ones(P, N_MAX + 1, dtype=F64)
    left[:L] = 0.5
    tie = {"rate": rate, "left": left, "n_min": N_MIN}
    return core, state, tb, tie, L, P


def test_tables_become_a_rate_and_a_share_per_mode(setup):
    core, state, tb, tie, L, P = setup
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={**tie, "strength": 2.0})
    on = pi.deg >= N_MIN
    assert pi.tie_rate.shape == (P, pi.deg.shape[0]) and pi.tie_left.shape == pi.tie_rate.shape
    assert pi.tie_rate[:, ~on].abs().max() == 0 and (pi.tie_left[:, ~on] == 1).all()
    assert torch.allclose(pi.tie_rate[:, on], 2.0 * tie["rate"][:, pi.deg[on]])
    assert torch.allclose(pi.tie_left[:L][:, on], torch.full_like(pi.tie_left[:L][:, on], 0.5))
    assert (pi.tie_left[L:] == 1).all() and pi.tie_rate[-1].abs().max() == 0  # the pressure row has no tie
    top = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={**tie, "n_max": 4})
    assert top.tie_rate[:, pi.deg > 4].abs().max() == 0 and top.tie_rate[:L][:, pi.deg == 4].min() > 0
    assert PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={**tie, "noise": False}).tie_left is None
    pi.set_tie(None)
    assert pi.tie_rate is None and pi.tie_left is None


def test_tables_are_checked(setup):
    core, state, tb, tie, L, P = setup
    kw = dict(noise=0.0, evolution="flow", ledger_every=0)
    with pytest.raises(ValueError, match="rate and left"):
        PiField(core, tb, tie={"rate": tie["rate"][:, :-1], "left": tie["left"][:, :-1]}, **kw)
    with pytest.raises(ValueError, match="rate must be"):
        PiField(core, tb, tie={"rate": -tie["rate"], "left": tie["left"]}, **kw)
    with pytest.raises(ValueError, match="rate must be"):
        PiField(core, tb, tie={"rate": tie["rate"], "left": 2 * tie["left"]}, **kw)
    with pytest.raises(ValueError, match="flow"):
        PiField(core, tb, noise=0.0, evolution="day", ledger_every=0, tie=tie)


def test_tie_takes_back_the_members_own_structure_of_a_scale(setup):
    """With no law and no random force the forcing is −κ(row, degree) times the anomaly the state holds now, in the
    degrees the tie acts on and nowhere else; the one-day drift is the same field."""
    core, state, tb, tie, L, P = setup
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie=tie)
    s_a, s_b = state(2, seed=3), state(2, seed=9)
    doy = torch.tensor([100, 200])
    f = pi.forcing(core, s_a, doy, 86400.0, 16)
    f.begin_step(core, s_a, 5400.0)
    f.begin_step(core, s_b, 5400.0)  # the state has moved on: the tie reads the new one
    cx = PiField.pack(s_b) @ pi.fwd
    want = -(pi.tie_rate * cx) @ pi.inv
    out = f(s_b)
    assert torch.allclose(out.zeta, want[:, :L] / 86400.0, rtol=1e-9, atol=1e-25)
    assert torch.allclose(out.temp, want[:, L:2 * L] / 86400.0, rtol=1e-9, atol=1e-18)
    assert torch.allclose(pi.drift(core, s_b, doy), want, rtol=1e-9, atol=1e-25)
    got = (out.zeta * 86400.0) @ pi.fwd  # nothing below the first degree of the tie
    assert got[..., pi.deg < N_MIN].abs().max() < 1e-12 * got.abs().max()


def test_tie_only_removes_energy_and_the_ledger_books_it(setup):
    core, state, tb, tie, L, P = setup
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1, tie=tie)
    s = state(2, seed=5)
    f = pi.forcing(core, s, torch.tensor([30, 30]), 86400.0, 16)
    f.begin_step(core, s, 5400.0)
    keys = [k for k in pi.book if k.startswith("law_tie_")]
    assert keys and all(bool((pi.book[k] <= 0).all()) for k in keys)
    assert sum(float(pi.book[k].sum()) for k in keys) < 0
    cx = PiField.pack(s) @ pi.fwd
    want = -((cx * pi.hm) ** 2 * pi.tie_rate).sum((-2, -1)) * 5400.0 / 86400.0 / pi.area
    assert torch.allclose(sum(pi.book[k] for k in keys), want.double(), rtol=1e-9)


def test_random_force_keeps_the_innovations_share(setup):
    """The same draw with and without the tie: the vorticity rows keep ``left`` of their amplitude in the degrees of
    the tie, everything else is the same."""
    core, state, tb, tie, L, P = setup
    s = state(4, seed=7)
    doy = torch.tensor([100, 100, 100, 100])
    rand = {}
    for name, spec in (("free", None), ("tied", tie)):
        pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, tie=spec, members=4)
        pi.generator = torch.Generator().manual_seed(11)
        rand[name] = pi.forcing(core, s, doy, 86400.0, 16).rand @ pi.fwd
    on = pi.deg >= N_MIN
    tol = 1e-12 * float(rand["free"].abs().max())
    assert tol > 0
    assert torch.allclose(rand["tied"][:, :L][..., on], 0.5 * rand["free"][:, :L][..., on], rtol=1e-9, atol=tol)
    assert torch.allclose(rand["tied"][:, :L][..., ~on], rand["free"][:, :L][..., ~on], rtol=1e-9, atol=tol)
    assert torch.allclose(rand["tied"][:, L:], rand["free"][:, L:], rtol=1e-9, atol=tol)


def test_fit_gives_the_pair_that_keeps_the_truths_variance():
    """A forecast that holds a of a scale's amplitude at correlation ρ with the truth: β = 1 − ρ/a, and the tied
    forecast plus the innovation has the truth's variance, which the untied sum has not."""
    from state_tie import tie_of

    g = np.random.default_rng(0)
    n = 400000
    for a, rho in ((0.86, 0.60), (1.75, 0.50), (0.62, 0.62), (0.6, 0.9)):
        t = g.standard_normal(n)
        f = a * (rho * t + math.sqrt(1 - rho**2) * g.standard_normal(n))
        d = t - f
        T = lambda x: torch.tensor(float(x), dtype=F64)  # noqa: E731
        beta, corr, rate, left = (float(x) for x in tie_of(T((f * d).mean()), T((f * f).mean()), T((d * d).mean())))
        assert beta == pytest.approx(max(1 - rho / a, 0.0), abs=0.01)
        assert rate == pytest.approx(-math.log(1 - beta))
        tied = (1 - beta) ** 2 * (f * f).mean() + left**2 * (d * d).mean()
        if beta > 0:
            assert tied == pytest.approx(1.0, abs=0.01)
            assert (f * f).mean() + (d * d).mean() > 1.0 + 2 * beta * (f * f).mean() - 0.01  # the untied sum
        else:  # a forecast smoother than its skill: nothing is taken back, the random force stays whole
            assert left == 1.0 and rate == 0.0


def test_tie_about_the_members_takes_back_only_what_they_do_not_share(setup):
    """``about`` "members": the forcing is −κ (x′ − ⟨x′⟩) over the members of an initial state. The members' mean
    gets none, members that hold the same state get none, and neither does a single member."""
    core, state, tb, tie, L, P = setup
    spec = {**tie, "about": "members"}
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1, tie=spec, members=2)
    assert pi.tie_about == "members"
    s = state(4, seed=3)  # two initial states × two members
    doy = torch.tensor([100, 100, 200, 200])
    f = pi.forcing(core, s, doy, 86400.0, 16)
    f.begin_step(core, s, 5400.0)
    cx = PiField.pack(s) @ pi.fwd
    pairs = cx.view(2, 2, *cx.shape[1:])
    dev = (pairs - pairs.mean(1, keepdim=True)).reshape(cx.shape)
    want = -(pi.tie_rate * dev) @ pi.inv
    out = f(s)
    assert torch.allclose(out.zeta, want[:, :L] / 86400.0, rtol=1e-9, atol=1e-25)
    assert torch.allclose(out.temp, want[:, L:2 * L] / 86400.0, rtol=1e-9, atol=1e-18)
    assert out.zeta.abs().max() > 0
    assert out.zeta.view(2, 2, L, -1).sum(1).abs().max() < 1e-12 * out.zeta.abs().max()  # nothing for their mean
    assert torch.allclose(pi.drift(core, s, doy), want, rtol=1e-9, atol=1e-25)
    # the ledger: a member's entry has either sign, the members' sum is what their deviations lose
    keys = [k for k in pi.book if k.startswith("law_tie_")]
    got = sum(pi.book[k] for k in keys).view(2, 2).sum(1)
    lost = -((dev * pi.hm) ** 2 * pi.tie_rate).sum((-2, -1)).view(2, 2).sum(1) * 5400.0 / 86400.0 / pi.area
    assert bool((got < 0).all()) and torch.allclose(got, lost.double(), rtol=1e-9)
    # members that hold the same state: nothing to take back
    for x in (s.zeta, s.temp, s.lnps):
        x[1], x[3] = x[0], x[2]
    f.begin_step(core, s, 5400.0)
    assert f(s).zeta.abs().max() == 0 and f(s).temp.abs().max() == 0
    # one member has no deviation; the anomaly form is the default and is restored when the tie is removed
    one = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie=spec, members=1)
    assert one.tied(cx).abs().max() == 0
    assert PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie=tie).tie_about == "anomaly"
    pi.set_tie(None)
    assert pi.tie_about == "anomaly"
    with pytest.raises(ValueError, match="about"):
        PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={**tie, "about": "mean"})


def test_gate_opens_by_the_members_excess_over_the_atmospheres_level(setup):
    """The gate reads the members of an initial state together, per row and band, against the level and its annual
    cycle, less the path from the level the forecast started at. The tie acts by its opening; where the members hold
    less than the level the random force grows; rows that are not read keep both as they are."""
    core, state, tb, tie, L, P = setup
    g = torch.Generator().manual_seed(4)
    level = torch.zeros(3, P, N_MAX + 1, dtype=F64)
    level[0] = 0.5 + torch.rand(P, N_MAX + 1, generator=g, dtype=F64)
    level[1] = 0.3 * level[0]  # an annual cycle
    bands = [[3, 4], [5, 6]]
    gate = {"level": {"level": level, "rows": list(range(2 * L))}, "bands": bands, "open": 0.1, "width": 0.5,
            "return_days": 2.0, "creation": 2.0, "creation_max": 2.0}
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={**tie, "about": "members", "gate": gate},
                 members=2)
    M = pi.deg.shape[0]
    in_band = [(pi.deg >= lo) & (pi.deg <= hi) for lo, hi in bands]
    cx0 = torch.randn(2, P, M, generator=g, dtype=F64).repeat_interleave(2, 0)  # two initial states × two members
    doy = torch.tensor([100, 100, 200, 200])
    assert pi.tied(cx0).abs().max() == 0  # closed before the first reading

    def reading(cx):
        ang = 2 * math.pi * doy[::2].double() / 365.25
        out = []
        for j, (lo, hi) in enumerate(bands):
            lev = level[0][:, lo:hi + 1].sum(-1) * (1 + 0.3 * torch.cos(ang))[:, None]  # [G, P]
            out.append(torch.log((cx[..., in_band[j]] ** 2).sum(-1).view(2, 2, P).mean(1) / lev))
        return torch.stack(out, -1)  # [G, P, bands]

    st = pi.gate_refresh(cx0, doy)
    assert torch.allclose(st["u0"], reading(cx0)) and st["e"].abs().max() == 0
    assert st["a"][:, :2 * L].abs().max() == 0 and (st["a"][:, 2 * L:] == 1).all()  # the pressure row is not read
    # the first initial state gains energy in the first band, the second loses it in the second; the members part
    cx1 = cx0.clone()
    cx1[:2][..., in_band[0]] *= math.exp(0.2)
    cx1[2:][..., in_band[1]] *= math.exp(-0.4)
    d = 0.3 * torch.randn(2, P, M, generator=g, dtype=F64)
    cx1[0::2] += d
    cx1[1::2] -= d
    st = pi.gate_refresh(cx1, doy, dt_days=1.0)
    e = reading(cx1) - reading(cx0)
    e[:, 2 * L:] = 0
    a = ((e - 0.1) / 0.5).clamp(0, 1)
    a[:, 2 * L:] = 1
    assert torch.allclose(st["e"], e) and torch.allclose(st["a"], a)
    assert 0 < float(a[0, :2 * L, 0].min()) and float(a[0, :2 * L, 0].max()) < 1  # partly open where the excess is
    dev = (cx1.view(2, 2, P, M) - cx1.view(2, 2, P, M).mean(1, keepdim=True)).reshape(4, P, M)
    got = pi.tied(cx1)
    for j in range(2):
        want = dev[..., in_band[j]] * a[:, :, j].repeat_interleave(2, 0)[..., None]
        assert torch.allclose(got[..., in_band[j]], want, rtol=1e-12, atol=1e-14)
    rest = ~(in_band[0] | in_band[1])
    assert torch.equal(got[..., rest], dev[..., rest])  # outside the bands the tie is as it was
    # creation where the members hold less: variance × exp(creation (−e − open)), at most creation_max
    c = torch.exp(0.5 * 2.0 * (-e - 0.1).clamp_min(0)).clamp_max(math.sqrt(2.0))
    create = pi.gate_creation(4)
    for j in range(2):
        assert torch.allclose(create[..., in_band[j]], c[:, :, j].repeat_interleave(2, 0)[..., None].expand(4, P, -1))
    assert (create[..., rest] == 1).all() and (create[:, 2 * L:] == 1).all()
    assert float(create[2:, :2 * L][..., in_band[1]].max()) == pytest.approx(math.sqrt(2.0))  # e ≈ −0.8: at the cap
    assert pi.gate_creation(3) is None
    # the level a forecast starts from is forgotten with the return time: a day has passed
    st = pi.gate_refresh(cx1, doy)
    e2 = reading(cx1) - reading(cx0) * math.exp(-1.0 / 2.0)
    assert torch.allclose(st["e"][:, :2 * L], e2[:, :2 * L])
    pi.reset()
    assert pi._gate_state is None and pi.tied(cx1).abs().max() == 0
    with pytest.raises(ValueError, match="overlap"):
        PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0,
                tie={**tie, "gate": {**gate, "bands": [[3, 5], [5, 6]]}})
    with pytest.raises(ValueError, match="level must be"):
        PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={**tie, "gate": {"level": level[:, :, :-1]}})
    pi.set_tie(None)
    assert pi.tie_gate is None


def test_gate_in_the_forcing_and_the_random_force(setup):
    """Through the forcing: the first sub-step reads the level the forecast starts from (members alike, gate closed);
    later the tie is the gate's opening times the deviation, the ledger books the reading, and the random force of a
    row and band that lost energy grows."""
    core, state, tb, tie, L, P = setup
    level = torch.ones(1, P, N_MAX + 1, dtype=F64)
    gate = {"level": level, "bands": [[3, 6]], "rows": list(range(2 * L)), "open": 0.0, "width": 0.1, "creation": 1.0}
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=1, tie={**tie, "about": "members", "gate": gate,
                                                                              "noise": False}, members=2)
    pi.generator = torch.Generator().manual_seed(5)
    s = state(2, seed=3)
    for x in (s.zeta, s.temp, s.lnps):
        x[1] = x[0]
    doy = torch.tensor([100, 100])
    f = pi.forcing(core, s, doy, 86400.0, 16)
    assert pi._gate_state["e"].abs().max() == 0 and pi._gate_state["days"] == pytest.approx(1 / 16)
    assert pi.gate_creation(2) is not None and (pi.gate_creation(2) == 1).all()
    # the members part and the vorticity gains energy; the temperature loses it
    s2 = state(2, seed=3)
    g = torch.Generator().manual_seed(8)
    bump = 2e-5 * torch.randn(L, s.zeta.shape[-1], generator=g, dtype=F64)
    s2.zeta[1] = s2.zeta[0] - bump
    s2.zeta[0] = s2.zeta[0] + bump
    s2.temp[1] = s2.temp[0] = s.temp[0].mean(-1, keepdim=True) + 0.5 * (s.temp[0] - s.temp[0].mean(-1, keepdim=True))
    s2.lnps[1] = s2.lnps[0]
    f.begin_step(core, s, 5400.0)  # the first sub-step was read when the forcing was made
    f.begin_step(core, s2, 5400.0)
    st = pi._gate_state
    on = pi.deg >= N_MIN
    assert float(st["e"][0, :L, 0].min()) > 0.1 and (st["a"][0, :L, 0] == 1).all()  # vorticity: gate fully open
    assert float(st["e"][0, L:2 * L, 0].max()) < 0 and (st["a"][0, L:2 * L, 0] == 0).all()  # temperature: closed
    cx = PiField.pack(s2) @ pi.fwd
    dev = cx - cx.mean(0, keepdim=True)
    want = -(pi.tie_rate * dev * st["gate"]) @ pi.inv
    # no law and no source in the test's tables: the deterministic part is the tie, and the temperature rows get none
    assert torch.allclose(f.det, want, rtol=1e-9, atol=1e-25) and f.det[:, :L].abs().max() > 0
    assert f.det[:, L:2 * L].abs().max() == 0
    create = pi.gate_creation(2)
    assert (create[:, :L] == 1).all() and float(create[:, L:2 * L][..., on].min()) > 1  # more temperature creation
    assert torch.allclose(f.rand, pi.noise * ((pi.ar * create) @ pi.inv), rtol=1e-10, atol=1e-30)
    keys = sorted(k for k in pi.book if k.startswith("gate_"))  # per field, third of the layers and band
    assert keys == sorted(f"gate_{nm}_{f}_{part}_n3-6" for nm in ("excess", "open") for f in ("zeta", "temp")
                          for part in ("top", "mid", "low"))
    for part in ("top", "mid", "low"):
        assert float(pi.book[f"gate_open_zeta_{part}_n3-6"].min()) > 0
        assert float(pi.book[f"gate_open_temp_{part}_n3-6"].abs().max()) == 0
        assert float(pi.book[f"gate_excess_temp_{part}_n3-6"].max()) < 0


def test_precision_gate_reads_the_members_width_against_the_leads_error(setup):
    """The gate of the measure's width (§65.28): at the end of a forecast day the differences among the members of an
    initial state are read per row and band against the width the lead should hold. Too close: the random force of
    the next day grows; too wide: it shrinks and the tie takes the excess back. Closed during the first day."""
    core, state, tb, tie, L, P = setup
    g = torch.Generator().manual_seed(11)
    width = 0.5 + torch.rand(2, P, N_MAX + 1, generator=g, dtype=F64)  # leads of 1 and 2 days
    bands = [[3, 4], [5, 6]]
    gate = {"precision": {"width": width, "rows": list(range(2 * L))}, "bands": bands, "open": 0.1, "creation": 1.0,
            "creation_max": 4.0, "relax_days": 2.0}
    pi = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={"gate": gate}, members=2)
    assert pi.tie_about == "members" and pi.tie_left is None
    assert torch.allclose(pi.tie_rate, torch.full_like(pi.tie_rate, 0.25))  # 1 / (2 relax_days) per day and unit of e
    M = pi.deg.shape[0]
    in_band = [(pi.deg >= lo) & (pi.deg <= hi) for lo, hi in bands]
    rest = ~(in_band[0] | in_band[1])
    doy = torch.tensor([100, 100, 200, 200])

    def members(scale):  # two initial states × two members that differ by ±d, d of another size per state and band
        mean = torch.randn(2, P, M, generator=g, dtype=F64).repeat_interleave(2, 0)
        d = torch.randn(2, P, M, generator=g, dtype=F64)
        for i in range(2):
            for j in range(2):
                d[i][:, in_band[j]] *= scale[i][j]
        d = d.repeat_interleave(2, 0)
        d[1::2] *= -1
        return mean + d

    def reading(cx, lead):
        dev = cx.view(2, 2, P, M) - cx.view(2, 2, P, M).mean(1, keepdim=True)
        u = torch.stack([torch.log((dev[..., in_band[j]] ** 2).sum(-1).mean(1) / width[lead - 1][:, lo:hi + 1].sum(-1))
                         for j, (lo, hi) in enumerate(bands)], -1)  # [G, P, bands]
        u[:, 2 * L:] = 0  # the pressure row is not read
        return u, torch.sign(u) * (u.abs() - 0.1).clamp_min(0)

    cx = members([[3.0, 0.05], [0.02, 1.0]])  # a band of 16–24 modes against a width of 1–3
    st = pi.gate_refresh(cx, doy, dt_days=1 / 16)
    assert st["e"].abs().max() == 0 and pi.tied(cx).abs().max() == 0 and pi.gate_creation(4) is None  # the first day
    for _ in range(15):
        st = pi.gate_refresh(cx, doy, dt_days=1 / 16)
    assert st["days"] == 1.0 and st["day"] == 0 and pi.tied(cx).abs().max() == 0
    st = pi.gate_refresh(cx, doy, dt_days=1 / 16)  # the first sub-step of the second day reads the end of the first
    u, e = reading(cx, 1)
    assert st["day"] == 1 and torch.allclose(st["u"], u) and torch.allclose(st["e"], e)
    assert float(e[0, :2 * L, 0].min()) > 0 and float(e[0, :2 * L, 1].max()) < 0  # too wide, too close
    dev = (cx.view(2, 2, P, M) - cx.view(2, 2, P, M).mean(1, keepdim=True)).reshape(4, P, M)
    got = pi.tied(cx)
    for j in range(2):
        want = dev[..., in_band[j]] * e[:, :, j].clamp_min(0).repeat_interleave(2, 0)[..., None]
        assert torch.allclose(got[..., in_band[j]], want, rtol=1e-12, atol=1e-14)
    assert got[..., rest].abs().max() == 0 and got[:, 2 * L:].abs().max() == 0  # only where the gate reads
    assert got[:2][:, :2 * L][..., in_band[0]].abs().max() > 0 and got[:2][..., in_band[1]].abs().max() == 0
    create = pi.gate_creation(4)
    c = torch.exp(-0.5 * e).clamp(0.5, 2.0)  # amplitude: within [1/√4, √4]
    for j in range(2):
        assert torch.allclose(create[..., in_band[j]], c[:, :, j].repeat_interleave(2, 0)[..., None].expand(4, P, -1))
    assert (create[..., rest] == 1).all() and (create[:, 2 * L:] == 1).all()
    assert float(create[:2, :2 * L][..., in_band[0]].max()) < 1 < float(create[:2, :2 * L][..., in_band[1]].min())
    assert float(create[2:, :2 * L][..., in_band[0]].max()) == pytest.approx(2.0)  # far too close: at the cap
    # the reading holds through the day, whatever the members do meanwhile
    cx2 = members([[0.5, 0.5], [2.0, 2.0]])
    for _ in range(15):
        st = pi.gate_refresh(cx2, doy, dt_days=1 / 16)
    assert st["day"] == 1 and torch.allclose(st["e"], e)
    st = pi.gate_refresh(cx2, doy, dt_days=1 / 16)  # the end of the second day, against the width of that lead
    assert st["day"] == 2 and torch.allclose(st["e"], reading(cx2, 2)[1])
    for _ in range(15):
        pi.gate_refresh(cx2, doy, dt_days=1 / 16)
    st = pi.gate_refresh(cx2, doy, dt_days=1 / 16)  # past the table: its last lead
    assert st["day"] == 3 and torch.allclose(st["e"], reading(cx2, 2)[1])
    # another batch starts anew; a single member has no width to read
    st = pi.gate_refresh(cx[:2], doy[:2], dt_days=1.0)
    assert st["shape"] == (1, 2) and st["days"] == 1.0 and st["e"].abs().max() == 0
    one = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={"gate": gate}, members=1)
    one.gate_refresh(cx[:1], doy[:1], dt_days=1.0)
    st = one.gate_refresh(cx[:1], doy[:1], dt_days=1.0)
    assert st["e"].abs().max() == 0 and one.tied(cx[:1]).abs().max() == 0
    pi.reset()
    assert pi._gate_state is None
    with pytest.raises(ValueError, match="width must be"):
        PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={"gate": {"precision": width[:, :, :-1]}})
    with pytest.raises(ValueError, match="overlap"):
        PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0,
                tie={"gate": {**gate, "bands": [[3, 5], [5, 6]]}})
    with pytest.raises(ValueError, match="differences among the members"):
        PiField(core, tb, noise=0.0, evolution="flow", ledger_every=0, tie={"about": "anomaly", "gate": gate})


def test_precision_gate_in_the_forcing_widens_only_what_the_members_do_not_share(setup):
    """Through the forcing: the first day runs as without a gate; the first sub-step of the second day reads the
    members, the tie is the excess times their differences, and the random force changes only in what the members
    do not share (their common part is the force's past: a forecast)."""
    core, state, tb, tie, L, P = setup
    width = torch.ones(3, P, N_MAX + 1, dtype=F64)
    gate = {"precision": width, "bands": [[3, 6]], "rows": list(range(2 * L)), "open": 0.0, "creation": 1.0,
            "relax_days": 1.0}
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, tie={"gate": gate}, members=2,
                 tau_h=24.0)  # a random force with a memory: its past can be shared
    pi.generator = torch.Generator().manual_seed(5)
    s = state(2, seed=3)
    for x in (s.zeta, s.temp, s.lnps):
        x[1] = x[0]
    doy = torch.tensor([100, 100])
    f = pi.forcing(core, s, doy, 86400.0, 16)
    assert pi._gate_state["day"] == 0 and pi.gate_creation(2) is None and f.det.abs().max() == 0
    # by the end of the day the members have parted: far in the vorticity, hardly in the temperature
    s2 = state(2, seed=3)
    g = torch.Generator().manual_seed(8)
    bump = 2e-5 * torch.randn(L, s.zeta.shape[-1], generator=g, dtype=F64)
    s2.zeta[1] = s2.zeta[0] - bump
    s2.zeta[0] = s2.zeta[0] + bump
    tb2 = 1e-9 * torch.randn(L, s.zeta.shape[-1], generator=g, dtype=F64)
    s2.temp[1] = s2.temp[0] - tb2
    s2.temp[0] = s2.temp[0] + tb2
    s2.lnps[1] = s2.lnps[0]
    for _ in range(16):  # the first sub-step was read when the forcing was made
        f.begin_step(core, s, 5400.0)
    assert pi._gate_state["days"] == 1.0 and pi._gate_state["day"] == 0
    pi.ar = pi.ar + torch.randn(1, P, pi.deg.shape[0], generator=g, dtype=F64)  # a past the members share
    f2 = pi.forcing(core, s2, doy, 86400.0, 16)  # the second day
    st = pi._gate_state
    assert st["day"] == 1
    cx = PiField.pack(s2) @ pi.fwd
    dev = cx - cx.mean(0, keepdim=True)
    on = (pi.deg >= 3) & (pi.deg <= 6)
    S = (dev[..., on] ** 2).sum(-1).mean(0)
    u = torch.log(S / width[0][:, 3:7].sum(-1))
    u[2 * L:] = 0
    assert torch.allclose(st["e"][0, :, 0], u)
    assert float(u[:L].min()) > 0 and float(u[L:2 * L].max()) < 0  # vorticity too wide, temperature too close
    want = -(pi.tie_rate * dev * st["gate"]) @ pi.inv  # no law and no source in the test's tables
    assert torch.allclose(f2.det, want, rtol=1e-9, atol=1e-25) and f2.det[:, :L].abs().max() > 0
    assert f2.det[:, L:].abs().max() == 0
    create = pi.gate_creation(2)
    assert float(create[:, :L][..., on].max()) < 1 < float(create[:, L:2 * L][..., on].min())
    y = pi.ar
    common = y.mean(0, keepdim=True)
    assert float(common.abs().max()) > 1e-3
    assert torch.allclose(f2.rand, pi.noise * ((common + create * (y - common)) @ pi.inv), rtol=1e-10, atol=1e-30)
    got = f2.rand @ pi.fwd
    assert torch.allclose(got.mean(0), pi.noise * common[0], rtol=1e-8, atol=1e-12)  # the shared part as it was
    assert not torch.allclose(got, pi.noise * y, rtol=1e-3, atol=1e-12)  # the rest is rescaled
