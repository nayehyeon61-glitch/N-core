"""Ensembles of the + version and their scores, around a core that does next to nothing (design.md §65.75)."""

import os

import numpy as np
import pytest
import torch
from conftest import smooth
from torch import nn

import ncore.plus.net as net
from ncore.devcheck import DeviceCheck
from ncore.dynamics.sigma_dual import BlowUp
from ncore.plus.board import ASSET, HOURS, Classes, Pairs, Word
from ncore.plus.closure import DAY, Closure, Coefficients, Seeds
from ncore.plus.panels import First, Frame, Operator, Panel
from ncore.plus.store import C, H, W, Climate, Store, Units, at, group
from ncore.plus.world import SCORED, WAYS, World, judge, table


def air(x):
    """Without the moisture: the made-up states have some below 0, which a world does not let pass."""
    return torch.cat([x[:, : group("q").start], x[:, group("q").stop:]], 1)


class Still(nn.Module):
    """The air stays where it is; from the time ``until`` on nothing holds."""

    until = None

    def forward(self, x, normal_t, on_the_way=0):
        if self.until is not None and self.until <= 0:
            raise BlowUp("over")
        if self.until is not None:
            self.until -= 1
        return [x.clone() for _ in range(on_the_way)]


@pytest.fixture(scope="module")
def there(plus_root, plus_sphere, tmp_path_factory):
    """(store's directory, run's directory): everything that a world is made of, the networks as they begin but for a little noise."""
    d, ks, _ = plus_root
    run, st, u = str(tmp_path_factory.mktemp("run")), Store(d), Units(d)
    F0 = Climate(st.path("climate.pt"))
    Closure(u, F0, Coefficients(plus_sphere)).fit(st, u, [2015], st.path("closure.pt"), every_days=1, batch=5, doubt=0.02, log=lambda s: None)
    P, z = Pairs(plus_sphere, F0), np.load(ASSET)
    unit = P.measure([(torch.as_tensor(ks[:8]), u.state(torch.from_numpy(st.read("state", ks[:8]))))])
    np.savez(st.path("pairs.npz"), unit=unit, depths=z["depths"], ranks=z["ranks"], width=Classes(z["depths"], z["ranks"]).width.numpy())
    F = Frame(d)
    torch.manual_seed(0)
    made = {"panel_a": Panel("tiny"), "panel_b": Panel("tiny"), "operator": Operator("tiny"),
            "word": Word(F.TOLD + 2 * C, F.NUMBERS, "tiny", torch.as_tensor(np.load(st.path("pairs.npz"))["width"]))}
    for name, m in made.items():
        for p in m.parameters():
            p.data += 0.003 * torch.randn_like(p)
        torch.save({"state": m.state_dict(), "about": {"size": "tiny"}, "steps": 0}, os.path.join(run, name + ".pt"))
    torch.save(First([made["panel_a"]]).temper, os.path.join(run, "temper.pt"))
    law = Seeds(F.coefficients)
    law.begin()
    law.add(smooth(plus_sphere, 12, torch.Generator().manual_seed(3)))
    law.end(os.path.join(run, "seeds.pt"))
    return d, run


@pytest.mark.parametrize("way", WAYS)
def test_a_day_of_every_way(there, plus_root, way):
    d, run = there
    w, st, start = World(d, run, way, core=Still(), flow_steps=1).eval(), Store(d), plus_root[1][DAY]
    m = w.begin(st, [start], 3)
    after, states, on = w.day(m, torch.Generator().manual_seed(1))
    assert torch.equal(after.k, m.k + DAY) and len(states) == HOURS and torch.equal(states[-1], after.x) and after.lead == 1
    assert torch.allclose(after.before, after.x - m.x, atol=1e-3)  # the still core lacks all of the change
    assert float(after.x[:, group("q")].min()) >= 0
    alike = torch.equal(after.x[0], after.x[1])
    assert alike == (way in ("core", "closure", "mean")) and ("boards" in on) == (way == "full")
    if way == "core":
        assert torch.equal(air(after.x), air(m.x))
    else:
        known = w.frame.closure.known(m.k, m.x, m.x, m.before)
        assert (float((air(after.x) - air(m.x + known)).abs().max()) < 1e-5) == (way == "closure")
    if way == "full":
        assert on["boards"].shape == (3, HOURS, 36, 32, 64) and torch.equal(after.board, on["boards"][:, -1])
        again = w.day(m, torch.Generator().manual_seed(1))[0]
        assert torch.equal(again.x, after.x)
        assert not torch.equal(w.day(m, torch.Generator().manual_seed(2))[0].x, after.x)


def test_the_scores(there, plus_root):
    """One forecast that stands still: its scores are those of persistence; one that does not hold is told and left out."""
    d, run = there
    st, ks, u = Store(d), plus_root[1], Units(d)
    w = World(d, run, "core", core=Still()).eval()
    out, said = judge(w, st, ks[DAY:DAY + 2], members=2, days=2, batch=2, log=(told := []).append), told
    area, j = w.frame.area / H, SCORED.index("u250")
    x = u.state(torch.from_numpy(st.read("state", ks)))[:, at("u250")]
    for s in range(2):
        for day in range(2):
            e = x[DAY + s] - x[DAY + s + DAY * (day + 1)]
            assert out["rmse2"][s, day, j] == pytest.approx(float((e.square() * area).sum() / W), rel=1e-4)
            assert out["crps"][s, day, j] == pytest.approx(float((e.abs() * area).sum() / W), rel=1e-4)
    assert np.allclose(out["spread2"], 0) and np.allclose(out["daily_spread2"], 0) and len(said) == 2 and "NOT ALL" not in table(out)
    made = {**out, **{n: np.full_like(out[n], 25.0) for n in ("rmse2", "daily2")}, **{n: np.full_like(out[n], 32.0) for n in ("spread2", "daily_spread2")}}
    rows = [r.split() for r in table(made).splitlines() if "∞" in r]
    assert len(rows) == len(SCORED) + 1 and all(r[-2:] == ["3", "3"] for r in rows)  # two members' chance taken off: 25 − 32 / 2
    w.core.until = 1
    out = judge(w, st, ks[DAY:DAY + 2], members=2, days=2, batch=2, log=said.append)
    assert np.isfinite(out["rmse2"][0, 0]).all() and np.isnan(out["rmse2"][0, 1]).all() and np.isnan(out["rmse2"][1]).all()
    assert "NOT ALL HOLD: 2 of 2 forecasts end before day 2" in table(out) and any("over" in s for s in said)


def test_the_topology_of_the_members(there, plus_root):
    """Members that are nature itself have nature's pairs, all of them and no more."""
    d, run = there
    w, st, ks = World(d, run, "noboard", core=Still(), flow_steps=1).eval(), Store(d), plus_root[1][DAY:DAY + 1]
    out = judge(w, st, ks, members=2, days=1, batch=2, log=lambda s: None)
    assert out["pairs"][0, 0] > 0 and np.isfinite(out["deep"]).all() and np.isnan(out["shown"]).all()
    assert "deep ones over nature's" in table(out) and "of the drawn" not in table(out)
    after = Units(d).state(torch.from_numpy(st.read("state", ks + DAY))).repeat(2, 1, 1, 1)
    w.day = lambda m, generator: (m._replace(k=m.k + DAY, x=after), [after] * 4, {})
    out = judge(w, st, ks, members=2, days=1, batch=2, log=lambda s: None)
    assert out["rmse2"].max() < 1e-6 and out["pairs"][0, 0] == 0 and np.isin(out["deep"], (0, 1)).all() and out["deep"].max() == 1


def test_nothing_is_left_behind_on_the_way_to_a_gpu(there, plus_root):
    """Every tensor of a forecast day and of its scores is where the world is; and half precision stays within the networks."""
    d, run = there
    w = World(d, run, "full", core=Still(), flow_steps=1).eval()
    with DeviceCheck(models=[w], root=os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))) as c:
        out = judge(w, Store(d), plus_root[1][DAY:DAY + 1], members=2, days=1, batch=2, log=lambda s: None)
    assert not c.sites and not c.host, c.report()
    assert all(np.isfinite(out[n]).all() for n in ("deep", "shown", "own", "chance")) and "by another member" in table(out)


def test_half_precision(there, plus_root, monkeypatch):
    d, run = there
    w, st, start = World(d, run, "full", core=Still(), flow_steps=1).eval(), Store(d), plus_root[1][DAY]
    m = w.begin(st, [start], 2)
    whole = w.day(m, torch.Generator().manual_seed(1))[0].x
    monkeypatch.setattr(net, "precision", lambda device: torch.autocast("cpu", torch.bfloat16))
    half = w.day(m, torch.Generator().manual_seed(1))[0].x
    assert half.dtype == torch.float32
    off = (half - whole).square().mean((0, 2, 3)).sqrt() / (whole - m.x).square().mean((0, 2, 3)).sqrt()
    assert 0 < float(off.max()) < 0.05
