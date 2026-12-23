"""The flow-matching operator of the small scales' innovation inside the core (design.md §65.27): what it draws at
the end of a forecast day, how the increment enters, and what it switches off."""
import math

import numpy as np
import pytest
import torch

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.combination import tables
from ncore.stochastic.flow_operator import FlowNet, FlowOperator
from ncore.stochastic.pifield import PiField, season_basis

F64 = torch.float64
N_MAX, CUT, TOP = 6, 3, 5


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    lat = torch.tensor(mesh.lat, dtype=F64)
    core = SigmaPrimitiveEquations(ops, torch.zeros(ops.mass.shape[0], dtype=F64))
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]
    P, R = 2 * L + 1, 2 * L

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
    plain = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2)
    xyz = ops.unit_xyz.double()
    geo = {"xyz": xyz.numpy(), "edges": np.asarray(mesh.edges), "faces": np.asarray(mesh.faces)}
    torch.manual_seed(1)
    net = FlowNet(R, 2 * R + 5, tables(geo), V, d=8, blocks=1)  # its last layer is zero: the flow is the identity
    beta = torch.zeros(R, N_MAX + 1, dtype=F64)
    beta[:, CUT:TOP + 1] = torch.rand(R, TOP + 1 - CUT, generator=g, dtype=F64) * 0.5
    chol = torch.zeros(N_MAX + 1, R, R, dtype=F64)
    for n in range(N_MAX + 1):  # the base's factor: the rows' block of the random force's own
        chol[n] = plain.Cm[(plain.deg == n).nonzero()[0, 0], :R, :R]
    file = {"state": net.state_dict(), "width": 8, "blocks": 1, "cut": CUT, "top": TOP, "big": 2, "beta": beta,
            "chol": chol, "s_e": torch.full((R,), 2.0), "s_s": torch.full((R,), 3.0), "s_l": torch.full((R,), 5.0),
            "stand": 1e-6 * torch.randn(3, R, V, generator=g, dtype=F64), "rows": list(range(R)), "xyz": xyz,
            "edges": geo["edges"], "faces": geo["faces"], "steps": 2}
    return core, state, tb, file, L, P, R


def test_identity_flow_draws_the_random_forces_own_gaussian_and_its_pressure(setup):
    core, state, tb, file, L, P, R = setup
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2,
                 flow_op={"file": file, "tie": 0.0})
    op = pi.flow_op
    part = (pi.deg >= CUT) & (pi.deg <= TOP)
    assert op.sel.tolist() == part.nonzero()[:, 0].tolist() and op.keep.shape == (P, pi.deg.shape[0])
    assert (op.keep[:, ~part] == 1).all() and (op.keep[:, part] == 0).all()  # ζ, T and ln pₛ of its degrees
    cx = (pi.pack_state(state(4)) - pi.seasonal(pi.xbar, [10.0])) @ pi.fwd
    z = torch.randn(4, P, pi.deg.shape[0], generator=torch.Generator().manual_seed(5), dtype=F64)
    inc = op.draw(pi, cx, [10.0], z=z)
    want = torch.einsum("mpq,bqm->bpm", pi.Cm, z) * part  # with a zero tie and velocity: the Π field's own draw
    scale = want.abs().max()
    assert float((inc - want).abs().max() / scale) < 1e-4  # the network works in single precision
    assert inc[..., ~part].abs().max() == 0
    assert float((op.last["innovation"] - op.last["base"]).abs().max() / scale) < 1e-4


def test_tie_takes_back_the_share_of_the_forecasts_own_small_scales(setup):
    core, state, tb, file, L, P, R = setup
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2,
                 flow_op={"file": file, "strength": 0.0, "tie": 2.0})
    op = pi.flow_op
    doy = [40.0, 40.0, 200.0, 200.0]
    cx = (pi.pack_state(state(4)) - pi.seasonal(pi.xbar, doy)) @ pi.fwd
    inc = op.draw(pi, cx, doy)
    stand = torch.einsum("ns,srv->nrv", season_basis(doy), file["stand"]) @ pi.fwd
    f = cx[:, :R] - stand  # the forecast as the operator's data held it: without the residual's standing part
    part = ((pi.deg >= CUT) & (pi.deg <= TOP)).to(F64)
    assert torch.allclose(inc[:, :R], -2.0 * file["beta"][:, pi.deg] * part * f, rtol=1e-10, atol=1e-30)
    assert inc[:, R].abs().max() == 0  # no innovation: no pressure either
    # what the network sees: the small and the large scales of that forecast in its units, the place, the season
    f2, c = op.condition(pi, cx, doy)
    assert torch.allclose(f2, f)
    op.standing = 0.25  # a world whose source realises a quarter of the standing part
    f3, _ = op.condition(pi, cx, doy)
    assert torch.allclose(f3, 0.25 * f + 0.75 * cx[:, :R]) and not torch.allclose(f3, f)
    op.standing = 1.0
    small, large = (f * part) @ pi.inv, (f * (pi.deg <= 2)) @ pi.inv
    assert torch.allclose(c[..., :R], (small / 3.0).transpose(1, 2).float(), atol=1e-6)
    assert torch.allclose(c[..., R:2 * R], (large / 5.0).transpose(1, 2).float(), atol=1e-6)
    lat = torch.asin(core.ops.unit_xyz[:, 2]).float()
    assert torch.allclose(c[0, :, 2 * R:2 * R + 3], torch.stack([lat.sin(), lat.cos(), lat.sin() ** 2], -1), atol=1e-6)
    ang = torch.tensor(2 * math.pi * 200.0 / 365.25)
    assert torch.allclose(c[2, :, 2 * R + 3:], torch.stack([ang.cos(), ang.sin()]).float().expand(c.shape[1], 2), atol=1e-6)


def test_increment_enters_over_the_days_last_sub_steps_and_the_random_force_is_off_there(setup):
    core, state, tb, file, L, P, R = setup
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=1, members=2,
                 flow_op={"file": file, "window": 2})
    op = pi.flow_op
    part = (pi.deg >= CUT) & (pi.deg <= TOP)
    s, n, dt = state(4), 8, 10800.0
    pi.reset()
    f = pi.forcing(core, s, [10.0], 86400.0, n_steps=n)
    seen = []
    for k in range(n):
        f.begin_step(core, s, dt)
        rand = f.rand @ pi.fwd
        assert float(rand[..., part].abs().max()) < 1e-12 * float(rand.abs().max())  # its degrees are the operator's
        assert float(rand[..., ~part].abs().max()) > 0
        if k < n - 2:
            assert f.op is None
        else:
            seen.append(f.op)
            base = f._rates(core, s, f.det + f.rand)
            assert torch.allclose(f.f["zeta"] - base["zeta"], f.op[:, :L] / 86400.0, rtol=1e-9, atol=1e-30)
            assert torch.allclose(f.f["temp"] - base["temp"], f.op[:, L:2 * L] / 86400.0, rtol=1e-9, atol=1e-30)
    assert seen[0] is seen[1]  # one draw, held over the window
    total = (seen[0] * (2 * dt / 86400.0)) @ pi.fwd  # what the two sub-steps add
    want = op.last["tie"] + op.last["innovation"]
    size = want.abs().amax((0, 2))  # per row: ζ and T have different units
    assert ((total[:, :R] - want).abs().amax((0, 2)) < 1e-8 * size).all() and (size > 0).all()
    assert float(total[:, R][:, part].abs().max()) > 0
    assert (total[:, :R][..., ~part].abs().amax((0, 2)) < 1e-8 * size).all()
    # the ledger: the tie takes energy from the anomaly's small scales (β < 1), the innovation is booked beside it
    assert (pi.book["op_tie_n13+"] < 0).all() and pi.book["op_new_n13+"].shape == (4,)
    with pytest.raises(ValueError, match="one day"):
        pi.forcing(core, s, [10.0], 21600.0, n_steps=4)


def test_other_mesh_or_rows_are_refused(setup):
    core, state, tb, file, L, P, R = setup
    turned = dict(file, xyz=file["xyz"].flip(0))
    with pytest.raises(ValueError, match="another mesh"):
        PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, flow_op={"file": turned})
    with pytest.raises(ValueError, match="evolution='flow'"):
        PiField(core, tb, noise=1.0, evolution="day", ledger_every=0, flow_op={"file": file})
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, flow_op={"file": file, "lnps": False})
    assert pi.flow_op.lrow is None and (pi.flow_op.keep[R] == 1).all()  # ln pₛ keeps the Π field's own force
    assert isinstance(pi.flow_op, FlowOperator)
    pi.set_flow_op(core, None)
    assert pi.flow_op is None


def test_split_into_what_the_state_fixes_and_a_centred_random_part(setup):
    core, state, tb, file, L, P, R = setup
    V = file["xyz"].shape[0]
    geo = {"xyz": file["xyz"].numpy(), "edges": file["edges"], "faces": file["faces"]}
    torch.manual_seed(2)
    net = FlowNet(R, 2 * R + 5, tables(geo), V, d=8, blocks=1)
    torch.nn.init.normal_(net.out.weight, std=0.3)  # a flow that moves the base draw, differently for z and −z
    torch.nn.init.normal_(net.out.bias, std=0.3)
    moving = dict(file, state=net.state_dict())

    def field(**kw):
        return PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2,
                       flow_op={"file": moving, "tie": 0.0, "lnps": False, **kw})

    doy = [10.0]
    plain = field()
    cx = (plain.pack_state(state(4)) - plain.seasonal(plain.xbar, doy)) @ plain.fwd
    z = torch.randn(4, P, plain.deg.shape[0], generator=torch.Generator().manual_seed(7), dtype=F64)
    one = plain.flow_op.draw(plain, cx, doy, z=z)[:, :R]
    assert plain.flow_op.last["mean"] is None
    assert float((one - plain.flow_op.last["base"]).abs().max()) > 1e-3 * float(one.abs().max())  # the flow moved it
    size = one.abs().amax((0, 2))

    # the mirrored pair without centring: mean + odd half is the member's first draw again
    pi = field(mean_draws=2, antithetic=True, centre=False)
    both = pi.flow_op.draw(pi, cx, doy, z=z)[:, :R]
    last = pi.flow_op.last
    assert ((both - one).abs().amax((0, 2)) < 1e-5 * size).all()
    assert torch.allclose(last["mean"] + last["random"], last["innovation"])
    assert float(last["mean"].abs().max()) > 0  # what is even in the base draw: the state's part and the rest

    # centred: the random parts of the members of an initial state sum to zero, so their mean is the fixed parts'
    for kw in ({"mean_draws": 2, "antithetic": True}, {"mean_draws": 3}):
        pi = field(**kw)
        assert pi.flow_op.centre
        inc = pi.flow_op.draw(pi, cx, doy, z=z)[:, :R]
        last = pi.flow_op.last
        pairs = last["random"].view(2, 2, R, -1)
        assert (pairs.sum(1).abs().amax((0, 2)) < 1e-9 * size).all()
        assert ((inc.view(2, 2, R, -1).mean(1) - last["mean"].view(2, 2, R, -1).mean(1)).abs().amax((0, 2)) < 1e-9 * size).all()
    with pytest.raises(ValueError, match="mean_draws"):
        field(mean_draws=3, antithetic=True)
    # the members' differences alone: the draws of an initial state's members sum to zero, each is its whole draw
    # less their mean
    pi = field(common=False)
    inc = pi.flow_op.draw(pi, cx, doy, z=z)[:, :R]
    assert (inc.view(2, 2, R, -1).sum(1).abs().amax((0, 2)) < 1e-9 * size).all()
    assert ((inc - (one - one.view(2, 2, R, -1).mean(1, keepdim=True).expand(-1, 2, -1, -1).reshape(one.shape))).abs().amax((0, 2))
            < 1e-5 * size).all()


def test_memory_keeps_what_the_members_share_of_the_random_force(setup):
    core, state, tb, file, L, P, R = setup
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2, tau_h=48.0,  # a force with a past
                 flow_op={"file": file, "memory": True})
    part = (pi.deg >= CUT) & (pi.deg <= TOP)
    s = state(4)
    past = torch.randn(2, P, pi.inv.shape[1], generator=torch.Generator().manual_seed(3), dtype=F64)
    for memory in (True, False):
        pi.flow_op.memory = memory
        pi.reset()
        pi.generator = torch.Generator().manual_seed(5)
        pi.warm_start(past.repeat_interleave(2, 0))  # yesterday's residual: the same for the members of a state
        f = pi.forcing(core, s, [10.0], 86400.0, n_steps=8)
        f.begin_step(core, s, 10800.0)
        rand, ar = f.rand @ pi.fwd, pi.ar
        shared = ar.view(2, 2, P, -1).mean(1, keepdim=True).expand(-1, 2, -1, -1).reshape(ar.shape)
        size = ar.abs().amax((0, 2), keepdim=True)
        assert float(((rand - ar)[..., ~part].abs() / size).max()) < 1e-9  # elsewhere the random force as it is
        own = rand[:, :R][..., part]
        if memory:  # in the operator's degrees: the members' mean, their deviations gone
            assert float(((own - shared[:, :R][..., part]).abs() / size[:, :R]).max()) < 1e-9
            assert float((own.abs() / size[:, :R]).max()) > 1e-3
        else:
            assert float((own.abs() / size[:, :R]).max()) < 1e-9
    # a share of the members' deviations left through the day: the shared past whole, the deviations at that amplitude
    pi.flow_op.memory, pi.flow_op.own = True, 0.5
    pi.reset()
    pi.generator = torch.Generator().manual_seed(5)
    pi.warm_start(past.repeat_interleave(2, 0))
    f = pi.forcing(core, s, [10.0], 86400.0, n_steps=8)
    f.begin_step(core, s, 10800.0)
    rand, ar = f.rand @ pi.fwd, pi.ar
    shared = ar.view(2, 2, P, -1).mean(1, keepdim=True).expand(-1, 2, -1, -1).reshape(ar.shape)
    want = (shared + 0.5 * (ar - shared))[:, :R][..., part]
    assert float(((rand[:, :R][..., part] - want).abs() / size[:, :R]).max()) < 1e-9


def test_lnps_can_follow_the_rows_whole_increment(setup):
    core, state, tb, file, L, P, R = setup
    doy = [10.0]
    out = {}
    for mode in (True, "increment"):
        pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, flow_op={"file": file, "lnps": mode})
        op = pi.flow_op
        cx = (pi.pack_state(state(2)) - pi.seasonal(pi.xbar, doy)) @ pi.fwd
        z = torch.randn(2, P, pi.deg.shape[0], generator=torch.Generator().manual_seed(7), dtype=F64)
        out[mode] = op.draw(pi, cx, doy, z=z)
    assert torch.allclose(out[True][:, :R], out["increment"][:, :R])
    tie = op.last["tie"][..., op.sel]  # [B, R, m]: ln pₛ of the tie by the random force's own regression, per mode
    want = torch.einsum("mr,mrb->bm", op.c_lr, torch.linalg.solve_triangular(op.c_rr, tie.permute(2, 1, 0), upper=False))
    got = (out["increment"] - out[True])[:, R][:, op.sel]
    assert float(want.abs().max()) > 0 and torch.allclose(got, want, rtol=1e-8, atol=1e-12 * float(want.abs().max()))
    with pytest.raises(ValueError, match="lnps"):
        PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, flow_op={"file": file, "lnps": "all"})


def test_silent_operator_is_the_tie_alone_and_draws_no_random_number(setup):
    core, state, tb, file, L, P, R = setup
    doy = [10.0]
    for mode in (True, "increment"):
        pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2,
                     flow_op={"file": file, "lnps": mode})
        op = pi.flow_op
        cx = (pi.pack_state(state(4)) - pi.seasonal(pi.xbar, doy)) @ pi.fwd
        pi.generator = torch.Generator().manual_seed(11)
        pi.reset()
        full = op.draw(pi, cx, doy)
        assert float(op.last["innovation"].abs().max()) > 0
        pi.reset()
        op.silent = True
        out = op.draw(pi, cx, doy)
        op.silent = False
        tie = op.last["tie"]
        assert torch.equal(out[:, :R], tie) and float(tie.abs().max()) > 0 and not torch.allclose(out, full)
        assert float(op.last["innovation"].abs().max()) == 0
        if mode is True:  # ln pₛ goes with the innovation: none
            assert float(out[:, R].abs().max()) == 0
        else:  # ln pₛ of the tie by the random force's own regression
            zr = torch.linalg.solve_triangular(op.c_rr, tie[..., op.sel].permute(2, 1, 0), upper=False)
            assert torch.allclose(out[:, R][:, op.sel], torch.einsum("mr,mrb->bm", op.c_lr, zr), rtol=1e-10, atol=0)
        # no stream moved: the field's next numbers are its seed's first, and the operator's next draw is its first
        fresh = torch.randn(3, generator=torch.Generator().manual_seed(11), dtype=F64)
        assert torch.equal(torch.randn(3, generator=pi.generator, dtype=F64), fresh)
        assert torch.equal(op.draw(pi, cx, doy), full)


def test_operator_draws_from_its_own_stream(setup):
    """Its draws leave the random force's numbers as they are without the operator (a world with it stays paired
    with the same world without), and a forecast repeats: the stream is seeded from the field's and starts again
    with every reset."""
    core, state, tb, file, L, P, R = setup
    doy = [10.0]
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2, flow_op={"file": file})
    op = pi.flow_op
    cx = (pi.pack_state(state(4)) - pi.seasonal(pi.xbar, doy)) @ pi.fwd
    pi.generator = torch.Generator().manual_seed(11)
    untouched = pi._z(4)
    pi.generator = torch.Generator().manual_seed(11)
    pi.reset()
    first = op.draw(pi, cx, doy)
    assert torch.equal(pi._z(4), untouched)  # the field's stream did not move
    second = op.draw(pi, cx, doy)
    assert not torch.allclose(first, second)  # the operator's own stream goes on …
    pi.reset()
    assert torch.equal(op.draw(pi, cx, doy), first)  # … and starts again with a new forecast
    pi.generator = torch.Generator().manual_seed(12)  # another seed of the field: another stream of the operator
    pi.reset()
    assert not torch.allclose(op.draw(pi, cx, doy), first)
    pi.generator = None  # no generator: the global stream
    pi.reset()
    torch.manual_seed(3)
    a = op.draw(pi, cx, doy)
    torch.manual_seed(3)
    assert torch.equal(op.draw(pi, cx, doy), a) and op.stream(pi) is None


def test_warm_start_makes_yesterdays_forecast_with_the_operator_silent(setup):
    """The warm start is what yesterday's DETERMINISTIC forecast left of the analysis. With the operator's draw in
    it the residual holds a random innovation, which every member of the date then shares through the day."""
    from ncore.forecast import Forecaster
    core, state, tb, file, L, P, R = setup
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2, flow_op={"file": file})
    seen = {}

    class World:
        exchange = None

        def __init__(self):
            self.pi, self._last = pi, None

        def encode(self, x):
            return x

        def __call__(self, x, f):
            seen.update(silent=pi.flow_op.silent, noise=pi.noise)
            return x

    fc = Forecaster.__new__(Forecaster)
    fc.models, fc.cosz = {"w": World()}, None
    today, yesterday = state(2, seed=3), state(2, seed=4)
    fc._packed_past = lambda m, t0, b: (pi.pack_state(yesterday), [True, True], yesterday, t0 - 86400.0)
    assert fc.pi_warm_start(today, torch.zeros(2), members=2) == ["w"]
    assert seen == {"silent": True, "noise": 0.0}
    assert pi.flow_op.silent is False and pi.noise == 1.0
    want = (pi.pack_state(today) - pi.pack_state(yesterday)).repeat_interleave(2, 0) @ pi.fwd
    assert torch.allclose(pi._warm, want * (pi.deg > 0))

    class Failing(World):
        def __call__(self, x, f):
            raise RuntimeError("blown up")

    fc.models = {"w": Failing()}
    with pytest.raises(RuntimeError, match="blown up"):
        fc.pi_warm_start(today, torch.zeros(2), members=2)
    assert pi.flow_op.silent is False and pi.noise == 1.0  # restored whatever happens


def test_operator_can_work_on_the_first_days_only(setup):
    """``days``: until then the world is the one whose operator works every day, afterwards the random force is the
    one of the world without an operator; the warm start's silent forecast does not count as a day, and a reset
    starts the count again."""
    core, state, tb, file, L, P, R = setup
    s, n, dt = state(4), 4, 21600.0

    def forecast(flow_op, days=3, silent_first=False):
        pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2, flow_op=flow_op)
        pi.generator = torch.Generator().manual_seed(11)
        pi.reset()
        if silent_first:
            pi.flow_op.silent = True
            pi.flow_op.draw(pi, (pi.pack_state(s) - pi.seasonal(pi.xbar, [10.0])) @ pi.fwd, [10.0])
            pi.flow_op.silent = False
        out = []
        for d in range(days):
            f = pi.forcing(core, s, [10.0 + d], 86400.0, n_steps=n)
            for _ in range(n):
                f.begin_step(core, s, dt)
                out.append((f.rand.clone(), None if f.op is None else f.op.clone()))
        return pi, out

    every = forecast({"file": file, "window": 1})[1]
    none = forecast(None)[1]
    for silent_first in (False, True):
        pi, first = forecast({"file": file, "window": 1, "days": 2}, silent_first=silent_first)
        for k in range(2 * n):  # days 1 and 2
            assert torch.equal(first[k][0], every[k][0]) and (first[k][1] is None) == (every[k][1] is None)
        assert torch.equal(first[2 * n - 1][1], every[2 * n - 1][1])
        for k in range(2 * n, 3 * n):  # day 3
            assert torch.equal(first[k][0], none[k][0]) and first[k][1] is None
        assert not torch.equal(first[0][0], none[0][0])
        assert not pi.flow_op.active
        pi.reset()
        assert pi.flow_op.active
    with pytest.raises(ValueError, match="days"):
        PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2, flow_op={"file": file, "days": 0})
