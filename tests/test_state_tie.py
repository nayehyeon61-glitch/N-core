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
