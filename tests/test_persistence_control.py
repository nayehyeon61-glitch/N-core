"""The controller of the persistence diagrams: a rate for every pair (design.md §65.24)."""
import math

import pytest
import torch

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.attractor import AttractorControl
from ncore.stochastic.persistence_control import PersistenceControl, hats_at
from ncore.stochastic.pifield import PiField

F64 = torch.float64
N_MAX = 10
C = 3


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
    f = cx @ pi.inv
    scale = f[0].std(-1, keepdim=True).expand(P, V).clone()
    # a first table (level 1 everywhere) to read the state's own pairs, then the table in which the state itself is
    # the level: its ratio is 1 in every group, row and class
    table = {"kind": "persistence", "signs": ["low", "high"], "classes": C, "lat_nodes": [0, 30, 60, 90], "floor": 0.2,
             "level": torch.ones(3, 2 * C, P, V, dtype=F64), "scale": scale, "count": torch.ones(2 * C, P, dtype=F64),
             "nodes": torch.tensor([-1.5, -0.5, 0.3], dtype=F64).expand(P, C).clone()}
    first = PersistenceControl(core, pi, {"measure": "persistence", "tables": table, "reference": "level"})
    num, _ = first.measure(cx)
    gram = torch.einsum("kv,jv->kj", first.Wm, first.W)  # Σ_v area w_k w_j
    coef = torch.linalg.solve(gram, num[0].reshape(-1, num.shape[-1]).T).T.reshape(num.shape[1:])  # [G, P, K]
    level = torch.zeros(3, 2 * C, P, V, dtype=F64)
    level[0] = torch.einsum("gpk,kv->gpv", coef, first.W)
    level[0, :, -1] = 1.0  # ln pₛ: not measured
    table = dict(table, level=level, count=first._count.clone().clamp_min(1e-6))
    # a class of the cover that holds no pair of a group sits at the floor of its level: the reference mean takes it
    second = PersistenceControl(core, pi, {"measure": "persistence", "tables": table, "reference": "level"})
    table = dict(table, mean_log=second.log_ratio(num, 100)[0].clone())
    return core, tb, pi, cx, table


def control(setup, **kw):
    core, tb, pi, cx, table = setup
    kw.setdefault("reference", "level")
    return PersistenceControl(core, pi, {"measure": "persistence", "tables": table, **kw})


def pair_rates(pc, t, rates):
    p = pc.row_idx[t.field]
    q = hats_at(torch.log((t.pers / pc.scale[p, t.vertex]).clamp_min(1e-30)), pc.nodes[p])
    return (q * rates).sum(-1)


def test_hats_are_a_partition_of_unity_along_the_depth():
    nodes = torch.tensor([[-1.0, 0.0, 2.0], [0.5, 0.6, 0.7]], dtype=F64).repeat(50, 1)
    x = torch.linspace(-3, 3, 100, dtype=F64)
    w = hats_at(x, nodes)
    assert torch.allclose(w.sum(-1), torch.ones(100, dtype=F64)) and (w >= 0).all()
    same = torch.tensor([-1.0, 0.0, 2.0], dtype=F64).expand(4, 3)  # below, at the middle node, between, beyond
    assert torch.allclose(hats_at(torch.tensor([-5.0, 0.0, 1.0, 5.0], dtype=F64), same),
                          torch.tensor([[1.0, 0, 0], [0, 1.0, 0], [0, 0.5, 0.5], [0, 0, 1.0]], dtype=F64))


def test_the_state_the_level_was_made_from_sits_on_it(setup):
    core, tb, pi, cx, table = setup
    pc = control(setup, fold=1.0, stretch=1.0, dead=0.1)
    num, parts = pc.measure(cx)
    u = pc.log_ratio(num, 100)
    assert u[:, :, :-1][num[:, :, :-1] > 0].abs().max() < 1e-9 and pc.score(u).abs().max() < 1e-12
    assert pc.refresh(cx, 100).abs().max() == 0  # inside the dead band nothing is done
    assert torch.allclose(pc._count[:, :-1], torch.ones_like(pc._count[:, :-1]))
    assert len(parts) == 2 and pc.group_names == ["low0", "low1", "low2", "high0", "high1", "high2"]
    with pytest.raises(ValueError):
        control(setup, bands=[[3, 4]])
    with pytest.raises(ValueError):
        AttractorControl(core, pi, {"tables": table})  # the table of the pairs is not a table of bands


@pytest.mark.parametrize("sign", [0, 1])
def test_every_pair_changes_at_the_rate_of_its_depth_classes(setup, sign):
    core, tb, pi, cx, table = setup
    pc = control(setup)
    num, parts = pc.measure(cx)
    G, K = len(pc.group_names), pc.W.shape[0]
    rates = torch.tensor([-0.4, 0.1, 0.0], dtype=F64) if sign == 0 else torch.tensor([0.3, -0.2, 0.05], dtype=F64)
    r = torch.zeros(1, G, pi.P, K, dtype=F64)
    r[:, sign * C:(sign + 1) * C] = rates[None, :, None, None]
    tend = pc.act(r * pc.acts[None, None, :, None], parts)
    assert tend[:, -1].abs().max() == 0  # ln pₛ is not controlled
    eps, s = 1e-6, (1.0, -1.0)[sign]
    f0 = (cx @ pi.inv)[0, pc.row_idx]
    a, b = pc.forest.lows(s * f0), pc.forest.lows(s * (f0 + eps * tend[0, pc.row_idx]))
    assert torch.equal(a._mins, b._mins)
    want, got = pair_rates(pc, a, rates) * a.pers, (b.pers - a.pers) / eps
    assert (got - want)[~a.alive].abs().max() < 1e-6 * a.pers.max()
    deep = (a.pers / pc.scale[pc.row_idx[a.field], a.vertex]) >= math.exp(float(pc.nodes[0, -1]))
    assert deep.any() and (got[deep] - rates[-1] * a.pers[deep]).abs().max() < 1e-6 * a.pers.max()


def test_annihilating_the_shallow_class_keeps_every_deep_pair(setup):
    """Two days at −1 per day on the shallowest lows and highs (on the vertices themselves, without the truncation
    to the law's few modes of this small setup): much of their persistence is gone although the pairs of the middle
    class sink into it, every pair that began beyond the middle node is exactly as deep as before, and little of the
    field's variance is lost."""
    core, tb, pi, cx, table = setup
    pc = control(setup)
    V = pc.W.shape[1]
    pc.inv = torch.eye(V, dtype=F64)  # the coefficients are the vertex values
    G, K = len(pc.group_names), pc.W.shape[0]
    r = torch.zeros(1, G, pi.P, K, dtype=F64)
    r[:, [0, C]] = -1.0
    r = r * pc.acts[None, None, :, None]
    f = cx @ pi.inv
    x0 = f.clone()
    rows = pc.row_idx
    start = [pc.forest.lows(s * f[0, rows]) for s in (1.0, -1.0)]
    num0, _ = pc.measure(f)
    for _ in range(40):
        _, parts = pc.measure(f)
        f = f + 0.05 * pc.act(r, parts)
    num1, _ = pc.measure(f)
    left = num1[0, [0, C]][:, rows].sum() / num0[0, [0, C]][:, rows].sum()
    print("shallow persistence left", float(left), "variance lost", float((f - x0)[0, rows].square().sum() / x0[0, rows].square().sum()))
    assert left < 0.6
    for s, t0 in zip((1.0, -1.0), start):
        t1 = pc.forest.lows(s * f[0, rows])
        mid = (t0.pers / pc.scale[rows[t0.field], t0.vertex]) >= math.exp(float(pc.nodes[0, 1]))
        keep = t0.at_births(mid.to(F64) * t0.pers)  # the persistence of the deeper pairs at their vertices
        now = t1.at_births(t1.pers)
        where = keep > 0
        assert where.sum() > 20 and torch.allclose(now[where], keep[where], rtol=1e-6)
    assert (f - x0)[0, rows].square().sum() < 0.1 * x0[0, rows].square().sum()


@pytest.mark.parametrize("sign", [0, 1])
def test_a_pair_that_is_being_annihilated_is_removed_once_it_is_shallow_enough(setup, sign):
    core, tb, pi, cx, table = setup
    kill = math.exp(float(table["nodes"][0, 0]))  # the first node: about half of the shallow pairs
    pc = control(setup, kill=kill)
    G, K = len(pc.group_names), pc.W.shape[0]
    r = torch.zeros(1, G, pi.P, K, dtype=F64)
    r[:, sign * C:(sign + 1) * C] = -0.2  # the lows alone or the highs alone (a pair also scales what it owns)
    f = cx @ pi.inv
    rows = pc.row_idx
    _, parts = pc.measure(cx)
    pc._hold_days = 0.25
    g = f + 0.25 * pc.act(r * pc.acts[None, None, :, None], parts)
    s = (1.0, -1.0)[sign]
    a, b = pc.forest.lows(s * f[0, rows]), pc.forest.lows(s * g[0, rows])
    da = a.pers / pc.scale[rows[a.field], a.vertex]
    db = b.pers / pc.scale[rows[b.field], b.vertex]
    small = (da < kill) & ~a.alive & (da > 0)
    rest = ~small & ~a.alive & (da > 0)
    assert small.sum() > 10
    assert int(((db > 1e-9) & ~b.alive).sum()) == int(rest.sum())  # exactly the shallow ones are gone
    assert torch.allclose(b.at_births(b.pers)[a.at_births(rest.to(F64)) > 0], a.pers[rest] * (1 - 0.25 * 0.2), rtol=1e-9)
    pc._hold_days = 0.0  # without a time to hold there is nothing to end
    assert torch.allclose(pc.act(r * pc.acts[None, None, :, None], parts), control(setup).act(r * pc.acts[None, None, :, None], parts))


def test_the_diagrams_are_found_every_few_refreshes_and_the_tendency_is_held(setup, tmp_path):
    core, tb, pi, cx, table = setup
    hist = str(tmp_path / "h.pt")
    pc = control(setup, every=4, fold=0.5, stretch=0.5, dead=0.0, history=hist)
    calls = []
    lows = pc.forest.lows
    pc.forest.lows = lambda f: calls.append(1) or lows(f)
    two = torch.cat([1.3 * cx, 0.8 * cx])
    out = [pc.refresh(two, 100, 5400.0) for _ in range(16)]
    assert len(calls) == 4 * 2  # four measurements of lows and highs in sixteen refreshes
    assert all(out[i] is out[0] for i in range(4)) and out[4] is not out[0]
    assert abs(pc._age - 1.0) < 1e-12
    h = torch.load(hist, weights_only=False)
    assert h["groups"] == pc.group_names and h["names"][-1] == "count_ratio"
    assert h["days"][0]["stats"].shape == (5, 2 * C, pi.P)
    pc.reset()
    assert pc._tend is None and pc.last is None


def test_the_learned_law_owns_a_weight_field_over_the_cover_and_ties_the_births_to_it(setup):
    core, tb, pi, cx, table = setup
    Z, T = pi.rows["zeta"], pi.rows["temp"]
    kw = {"kp": 0.2, "adapt": False, "pair": 4.0, "pair_range": [0.5, 2.0], "per_class": True}
    pc = control(setup, law="learned", fields=["zeta"], rate_max=0.3, noise_from=6, learned=kw)
    K = pc.W.shape[0]
    assert pc.ctrl.G == 2 * C * (Z.stop - Z.start) * K  # every class of the cover owns its weights
    two = torch.cat([1.5 * cx, cx])
    d = pc.refresh(two, 100, 5400.0)
    e, r = pc.last
    want = 0.3 * torch.tanh(-0.2 * e.mean(0, keepdim=True) / 0.3).expand_as(e)  # the members are the population
    assert torch.allclose(r[:, :, Z], want[:, :, Z]) and r[:, :, T].abs().max() == 0 and d[:, T].abs().max() == 0
    assert e[0, :, Z].abs().max() > 0.05 and e[1, :, Z].abs().max() < 1e-9
    g = pc.seed_factor()  # [B, P, K]
    r0 = r[:, [0, C]].mean(1)
    assert torch.allclose(g, torch.exp(4.0 * r0).clamp(0.5, 2.0)) and torch.allclose(g[:, T], torch.ones_like(g[:, T]))
    y = (torch.randn(2, pi.P, pi.fwd.shape[0], generator=torch.Generator().manual_seed(1), dtype=F64) @ pi.fwd) @ pi.inv
    out = pc.scale_noise(y)
    big = pi.deg < 6
    assert torch.allclose(out[:, T], y[:, T], atol=1e-12)
    fac = torch.einsum("npk,kv->npv", torch.sqrt(g), pc.W)
    small = ((y @ pi.fwd) * (~big).to(F64)) @ pi.inv
    assert torch.allclose(out, y + (fac - 1) * small)
    gate = pc.kick_gate(6, 24)
    assert gate.shape == (2, Z.stop - Z.start, pc.W.shape[1]) and torch.allclose(gate, torch.einsum("nlk,kv->nlv", g[:, Z], pc.W))
    assert control(setup).kick_gate(6, 24) is None  # the pair set by hand has no births tied to it


def test_the_pi_field_builds_it_from_the_measure_and_books_its_groups(setup):
    core, tb, pi, cx, table = setup
    L, V = len(core.sigma), core.ops.mass.shape[0]
    spec = {"measure": "persistence", "tables": table, "reference": "level", "fold": 0.5, "stretch": 0.5, "dead": 0.0,
            "rate_max": 5.0}
    pi2 = PiField(core, tb, noise=0.0, evolution="flow", ledger_every=1, attractor=spec)
    assert isinstance(pi2.attractor, PersistenceControl)
    x = 1.4 * (cx @ pi.inv).expand(2, -1, -1)
    z = torch.zeros(2, L, V, dtype=F64)
    s = SigmaState(x[:, pi.rows["zeta"]], z.clone(), x[:, pi.rows["temp"]], z.clone(), torch.zeros(2, V, dtype=F64))
    f = pi2.forcing(core, s, torch.tensor([10, 200]), 86400.0, 16)
    assert torch.allclose(f.det, pi2.attractor._tend, atol=1e-12) and f.det.abs().max() > 0
    for g in pi2.attractor.group_names:
        assert f"attractor_rate_zeta_{g}" in pi2.book and f"attractor_score_temp_{g}" in pi2.book
    with pytest.raises(ValueError):
        PiField(core, tb, evolution="flow", attractor=dict(spec, measure="depth"))
