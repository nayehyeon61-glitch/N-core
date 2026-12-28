"""The layers of the + version, their learning and their scores (design.md §65.75)."""

import itertools
import os

import numpy as np
import pytest
import torch
from conftest import smooth
from torch import nn

from ncore.plus.closure import DAY, Closure, Coefficients, Seeds
from ncore.plus.learn import learn, rate
from ncore.plus.panels import First, Frame, Operator, Panel
from ncore.plus.store import C, H, W, Climate, Store, Units, at
from ncore.plus.world import calibrate, crps


@pytest.fixture(scope="module")
def frame(plus_root, plus_sphere):
    d, ks, _ = plus_root
    st, u = Store(d), Units(d)
    Closure(u, Climate(st.path("climate.pt")), Coefficients(plus_sphere)).fit(st, u, [2015], st.path("closure.pt"), every_days=1, batch=5, doubt=0.02, log=lambda s: None)
    return Frame(d)


@pytest.fixture(scope="module")
def lesson(frame, plus_root):
    d, ks, _ = plus_root
    k = ks[DAY:DAY + 2]
    return frame.lesson(torch.as_tensor(k), [torch.from_numpy(Store(d).read(n, k + o)) for n, o in frame.PARTS])


def test_a_lesson_adds_up(frame, lesson, plus_root):
    d, ks, x = plus_root
    truth = frame.units.state(torch.from_numpy(Store(d).read("state", ks[2 * DAY:2 * DAY + 2])))
    assert torch.allclose(lesson.a + lesson.y * frame.unit, truth, atol=2e-3)
    told = frame.told(lesson.k, lesson.x, lesson.a, lesson.before)
    assert told.shape == (2, frame.TOLD, H, W) and told.isfinite().all() and frame.numbers(lesson.k).shape == (2, frame.NUMBERS)
    assert torch.allclose(told[:, 2 * C + at("t500")] * frame.closure.change[at("t500")], (lesson.a - lesson.x)[:, at("t500")])
    one = torch.ones(1, C, H, W)
    assert float(frame.mean(one)) == pytest.approx(1, abs=1e-5) and float((frame.area * one).mean()) == pytest.approx(1, abs=1e-5)


def test_the_first_panel_holds_its_size_to_the_truth(frame, lesson):
    """Two bases that say ± something, on days whose rest is twice as wide as they think."""

    class Says(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, maps, numbers):
            return torch.full((len(maps), C, H, W), self.m), torch.zeros(len(maps), C, H, W)

    one = First([Says(0.5), Says(-0.5)])
    m, v = one(torch.zeros(2, 1, H, W), None)
    assert m.abs().max() == 0 and torch.allclose(v.exp(), torch.tensor(1.25))
    g = torch.Generator().manual_seed(0)
    left = one.gauge(frame, [lesson._replace(y=2 * torch.randn(2, C, H, W, generator=g)) for _ in range(2)])
    assert torch.allclose(left, torch.ones(C)) and torch.allclose((v[0, 0, 0, 0] + one.temper).exp(), torch.tensor(4.0), rtol=0.1)


def test_a_panel_learns(frame, lesson, tmp_path):
    """What is left goes the way of the day: that is learnt within a few steps; a run that was cut off goes on."""
    torch.manual_seed(0)
    way = frame.told(lesson.k, lesson.x, lesson.a, lesson.before)[:, 2 * C:3 * C]
    lesson = lesson._replace(y=way / way.std())
    net, said = Panel("tiny"), []
    args = dict(lr=3e-3, warm=5, mean=0.9, log_every=5, log=said.append, about={"size": "tiny"})

    class Cut(Exception):
        pass

    def lessons(start, stop=99):
        for s in itertools.count(start):
            if s == stop:
                raise Cut
            yield lesson

    f = str(tmp_path / "p.pt")
    with pytest.raises(Cut):
        learn(net, lambda net, d: net.loss(frame, d), lambda s: lessons(s, 12), 24, f, save_minutes=0, **args)
    assert os.path.exists(f + ".part") and not os.path.exists(f)
    got = learn(Panel("tiny"), lambda net, d: net.loss(frame, d), lessons, 24, f, save_minutes=0, probe=lambda net: ("looked", 1.0), **args)
    assert any("goes on after step 12" in s for s in said) and any("looked" in s for s in said) and got["steps"] == 24 and not os.path.exists(f + ".part")
    left = [float(s.split("left ")[1].split()[0]) for s in said if "left " in s]
    assert left[0] > 0.97 and left[-1] < 0.8 * left[0]
    again = Panel("tiny")
    again.load_state_dict(torch.load(f, weights_only=True)["state"])
    assert learn(net, None, None, 24, f, log=said.append)["about"]["size"] == "tiny"


def test_what_did_best_on_unseen_days_is_kept(tmp_path):
    """From the tenth step on the network gets worse on the days that are only looked at."""
    net, f, said, seen = nn.Linear(1, 1, bias=False), str(tmp_path / "x.pt"), [], {}

    def probe(net):
        step = 5 * (len(seen) + 1)
        seen[step] = net.weight.detach().clone()
        return "looked", abs(step - 10)

    out = learn(net, lambda net, b: ((net(torch.ones(1, 1)) - 3).square().mean(), {}), lambda s: itertools.count(s), 20, f, lr=0.1, mean=0.5, probe=probe, probe_every=5, log=said.append)
    assert list(seen) == [5, 10, 15, 20] and out["best"] == 10 and torch.equal(out["state"]["weight"], seen[10]) and not torch.equal(seen[10], seen[20])
    assert any("the weights of step 10 did best" in s for s in said) and os.listdir(tmp_path) == ["x.pt"]


def test_steps_that_are_not_finite_are_left_out(tmp_path):
    net = nn.Linear(2, 1)
    bad = {3, 4}
    out = learn(net, lambda net, b: (net(torch.ones(1, 2)).square().mean() * (float("nan") if b in bad else 1.0), {}), lambda s: itertools.count(s), 10, str(tmp_path / "x.pt"), log=lambda s: None)
    assert all(v.isfinite().all() for v in out["state"].values())
    with pytest.raises(FloatingPointError):
        learn(net, lambda net, b: (net(torch.ones(1, 2)).mean() * float("nan"), {}), lambda s: itertools.count(s), 40, str(tmp_path / "y.pt"), log=lambda s: None)
    assert rate(0, 100, 10) == pytest.approx(0.1) and rate(10, 100, 10) == 1 and rate(99, 100, 10) < 0.02


def test_the_flow_leads_the_seeds_to_the_rest(frame, plus_sphere):
    """With the velocity that is right for a rest of twice the seeds' size plus something known, the midpoint rule makes just that."""
    law = Seeds(Coefficients(plus_sphere))
    law.L.copy_(torch.diag_embed(torch.full((H, C), 0.3)) / torch.arange(1, H + 1)[:, None, None])
    z = law.draw(2, torch.Generator().manual_seed(1))
    known = smooth(plus_sphere, 2, torch.Generator().manual_seed(2))
    op = Operator("tiny")
    op.forward = lambda z, t, maps, numbers: (z - t.view(-1, 1, 1, 1) * maps) / (1 + t.view(-1, 1, 1, 1)) + maps  # z_t = (1 + t) z₀ + t · known
    r = op.draw(z, known, None, steps=8)
    assert torch.allclose(r, 2 * z + known, atol=3e-3 * float(r.abs().max()))


def test_an_operator_that_has_learnt_nothing_gives_back_the_law(frame, lesson):
    """Its draws are the seeds, and what it misses is π / 2 for seeds and rest of size 1: the least that is possible without being told more."""
    op, g = Operator("tiny"), torch.Generator().manual_seed(0)
    second = frame.second(lesson.k, lesson.x, lesson.a, lesson.before, torch.zeros_like(lesson.y), torch.zeros_like(lesson.y))
    given = op.given(second, frame.numbers(lesson.k), torch.zeros(2, 2, 36, 32, 64), torch.zeros(2))
    z, r = torch.randn(lesson.y.shape, generator=g), torch.randn(lesson.y.shape, generator=g)
    assert torch.allclose(op.draw(z, *given, steps=8), z, rtol=1e-3, atol=1e-5)
    times = (torch.arange(8) + 0.5) / 8
    missed = [float(op.loss(frame, r, z, *given, t=times[i:i + 2])[0].detach()) for i in range(0, 8, 2)]
    assert np.mean(missed) == pytest.approx(np.pi / 2, rel=0.01)


def test_the_operator_learns_and_sees_the_board(frame, lesson):
    torch.manual_seed(0)
    way = frame.told(lesson.k, lesson.x, lesson.a, lesson.before)[:, 2 * C:3 * C]
    lesson = lesson._replace(y=way / way.std())
    op = Operator("tiny")
    second = frame.second(lesson.k, lesson.x, lesson.a, lesson.before, torch.zeros_like(lesson.y), torch.zeros_like(lesson.y))
    boards = torch.zeros(2, 2, 36, 32, 64)
    boards[:, 1, 3, 20, 10] = 1.0
    maps, numbers = op.given(second, frame.numbers(lesson.k), boards, torch.tensor([True, False]))
    assert maps[0, -13:-1].sum() == 1 and maps[1, -13:-1].sum() == 0 and maps[:, -1].mean((1, 2)).tolist() == [1, 0]
    seeds, opt, seen = torch.randn_like(lesson.y), torch.optim.Adam(op.parameters(), 3e-3), []
    for _ in range(13):  # always at the same times of the flow, so that its misses can be compared
        loss, _ = op.loss(frame, lesson.y, seeds, maps, numbers, t=torch.tensor([0.3, 0.7]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen.append(float(loss.detach()))
    assert seen[-1] < 0.95 * seen[0]


def test_fair_crps():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(5, 7, generator=g), torch.randn(7, generator=g)
    pairs = (x[:, None] - x[None]).abs().sum((0, 1)) / (2 * 5 * 4)
    assert torch.allclose(crps(x, y), (x - y).abs().mean(0) - pairs, atol=1e-6)
    many = torch.randn(200, 4000, generator=g)
    assert float(crps(many[:4], many[5]).mean()) == pytest.approx(float(crps(many, torch.randn(4000, generator=g)).mean()), rel=0.05)


def test_calibrate_takes_what_is_sure():
    rng = np.random.default_rng(0)
    b = rng.normal(size=(24, 3, C, H)).astype(np.float32)
    b[:, :, 0] += np.array([2.0, 3.0, 3.0])[None, :, None]
    d = calibrate({"bias": b})
    assert d.shape == (3, C, H, 1)
    assert torch.allclose(d[:, 0].mean((1, 2)), torch.tensor([2.0, 1.0, 0.0]), atol=0.15) and d[:, 1:].abs().mean() < 0.05
