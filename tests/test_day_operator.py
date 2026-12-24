"""The operator of the day: flow matching of the day's force and the refined field's board (design.md §65.32)."""
import datetime as dt
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ncore.stochastic.day_operator import DayFlow, DayOperator, carry, path
from ncore.stochastic.fine import harmonics as sphere
from ncore.stochastic.panel import FULL, season

H, W, P, K, N = 8, 16, 3, 4, 3
LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)


def harmonics():
    """Orthonormal functions on the grid, 'degrees' 0 … 3, and their inverse there."""
    rng = np.random.default_rng(0)
    deg = np.concatenate([np.full(2 * n + 1, n) for n in range(N + 1)])
    q, _ = np.linalg.qr(rng.normal(size=(H * W, len(deg))))
    return deg, q.T, q


def checkpoint(tmp_path, sets, seed=0):
    deg, to_grid, to_modes = harmonics()
    n_c = {"start": 66 + 20, "pairs": K, "pairs-24": K, "force": P, "evening": 18}
    c = sum(n_c[s.strip()] for s in sets.split("+")) + 6
    rms = np.array([1e-5, 1.0, 1e-3])
    torch.manual_seed(seed)
    flow = DayFlow(to_grid, to_modes, deg, rms, K, c, (H, W), 8)
    keep = {"start": {v: {"clim": np.zeros((3, 1 if v == "sp" else 13, H, W), np.float32), "sd": np.ones(1 if v == "sp" else 13),
                          "full_mean": np.zeros(5), "full_sd": np.ones(5)} for v in ("u", "v", "t", "q", "z", "sp")}}
    for s in ("pairs", "pairs-24"):
        keep[s] = {"mean": np.zeros(K), "sd": np.ones(K)}
    S = np.stack([np.diag(rms**2) * 0.5 ** n for n in range(N + 1)])
    ck = {"state": flow.state_dict(), "sets": sets, "width": 8, "blocks": 1, "n_c": c, "K": K, "P": P, "row_rms": rms, "S": S, "zsd": np.ones(K),
          "zclim": np.stack([np.full((K, H, W), 1.0)] + [np.zeros((K, H, W))] * 2), "keep": keep, "lat": np.linspace(-78.75, 78.75, H), "lon": np.arange(W) * 22.5,
          "inv": to_grid, "deg": deg, "to_grid": to_grid, "to_modes": to_modes, "land": np.zeros((H, W)), "height": np.zeros((H, W)), "steps": 4}
    torch.save(ck, tmp_path / "op.pt")
    return str(tmp_path / "op.pt"), ck


def field(members, seed=0):
    """What the operator asks of the Π field."""
    return SimpleNamespace(members=members, generator=torch.Generator().manual_seed(seed), P=P, inv=torch.zeros(1, dtype=torch.float32))


def state(B):
    x = {v: torch.randn(B, 13, H, W) for v in ("u", "v", "t", "q", "z")}
    return {**x, "sp": torch.randn(B, H, W)}


def test_path_ends_at_the_data():
    x0, x1 = torch.randn(3, 2, 5), torch.randn(3, 2, 5)
    a, _ = path(x0, x1, torch.zeros(3))
    b, _ = path(x0, x1, torch.ones(3))
    assert torch.allclose(a, x0) and torch.allclose(b, x1, atol=1e-6)
    t = torch.full((3,), 0.3, dtype=torch.float64)
    lo, hi, v = path(x0.double(), x1.double(), t - 1e-6)[0], path(x0.double(), x1.double(), t + 1e-6)[0], path(x0.double(), x1.double(), t)[1]
    assert torch.allclose((hi - lo) / 2e-6, v, atol=1e-6)


def test_an_untrained_flow_is_the_gaussian_force(tmp_path):
    f, ck = checkpoint(tmp_path, "start + pairs + force")
    op = DayOperator(field(4), f, LEVELS)
    op.begin(None, None)
    op.reset()
    days = [op(state(400), torch.full((400,), 10)) for _ in range(4)]
    assert all(b is None for _, b in days)  # an operator of the force alone
    out = torch.cat([g for g, _ in days])
    assert out.shape == (1600, P, H * W)
    c = out.numpy() @ ck["to_modes"]
    for n in range(1, N + 1):
        v = (c[..., ck["deg"] == n] ** 2).mean((0, 2)) / np.diag(ck["S"][n])
        assert np.allclose(v, 1.0, atol=0.12)  # the covariance of the force, after the members are centred
    assert float(out.view(400, 4, P, -1).mean(1).abs().max() / out.abs().max()) < 1e-4
    # and the board stays about the season's mean, 1 here, with the unit it was fitted in
    assert abs(float(op.z.mean()) - 1.08) < 0.03  # E max(0, 1 + N(0, 1))


def test_the_past_is_read_and_the_board_moves_on(tmp_path):
    f, ck = checkpoint(tmp_path, "start + pairs + pairs-24 + force")
    ck["state"]["net.last.weight"] = torch.randn_like(ck["state"]["net.last.weight"]) * 0.2
    torch.save(ck, f)
    pi = field(2)
    op = DayOperator(pi, f, LEVELS)
    x, doy = state(2), torch.tensor([100, 100])
    x = {k: v[:1].repeat_interleave(2, 0) for k, v in x.items()}
    board, force = torch.rand(1, K, H, W), torch.tensor(np.random.default_rng(1).normal(size=(2, P, H * W)) * ck["row_rms"][None, :, None])
    got = []
    for z, g, before in ((board, force, None), (board + 1, force, None), (board, 2 * force, None), (board, force, None), (board, force, board + 1)):
        pi.generator.manual_seed(5)
        op.begin(z, g, before)
        op.reset()
        assert torch.equal(op.z, z.repeat_interleave(2, 0))
        got.append((op(x, doy)[0], op.z.clone(), op.z_before.clone()))
    assert torch.equal(got[0][0], got[3][0]) and torch.equal(got[0][1], got[3][1])
    assert not torch.allclose(got[0][0], got[1][0]) and not torch.allclose(got[0][0], got[2][0])
    assert not torch.allclose(got[0][0], got[4][0])  # the board of the day before the start says how the pairs were moving
    assert torch.equal(got[1][2], (board + 1).repeat_interleave(2, 0))
    op.record = []
    second, _ = op(x, doy)  # the next day reads the force and the board the first one gave
    assert len(op.record) == 1 and np.array_equal(op.record[0], op.z.half().numpy())
    assert torch.isfinite(second).all() and not torch.allclose(second, got[4][0])
    assert (op.z >= 0).all()


def test_the_evenings_pairs_are_the_same_in_the_fit_and_in_the_core(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "topo"))
    import day_operator as script
    f, ck = checkpoint(tmp_path, "start + evening")
    fine = {"lat": np.linspace(-90, 90, 25), "lon": np.arange(48) * 7.5}
    np.savez(tmp_path / "static.npz", **fine)
    np.savez(tmp_path / "reference.npz", sd=np.ones((6, 25), np.float32) * np.linspace(1, 2, 6)[:, None].astype(np.float32))
    a = SimpleNamespace(board=str(tmp_path), fine=str(tmp_path), force=str(tmp_path / "force.npy"))
    arrival = np.random.default_rng(3).normal(size=(5, P, len(ck["deg"]))) * ck["row_rms"][None, :, None]
    size = np.float32([2e-5, 1.5, 2e-3])
    x = ((arrival @ ck["to_grid"]) / size[None, :, None]).reshape(5, P, H, W).astype(np.float32)
    basis = {"rows": '{"zeta": [0, 3], "temp": [0, 3]}', "levels": np.array([250, 500, 850])}
    days, train = [dt.date(2016, 5, d + 1) for d in range(5)], np.arange(5) < 4
    y, k = script.evening(a, x, size, basis, days, train, {"lat": ck["lat"], "lon": ck["lon"]})
    again, _ = script.evening(a, 0 * x, size, basis, days, train, {"lat": ck["lat"], "lon": ck["lon"]})  # from the file of the first time
    assert y.shape == (5, 18, H, W) and np.array_equal(y, again) and k["rows"] == [0, 1, 2, 0, 1, 2]
    assert np.allclose(y[train].astype(float).std((0, 2, 3)).mean(), 1, atol=0.1) and k["sd"][0] == k["sd"][1] and k["mean"][2] == 0  # a high of vorticity is a low in the mirrored world
    ck["keep"]["evening"], ck["when"] = k, "end"
    torch.save(ck, f)
    op = DayOperator(field(1), f, LEVELS)
    c = op._conditions(state(5), season(np.arange(5)), None, None, {"arrival": torch.tensor(arrival @ ck["inv"])})
    d = np.abs(c[:, 86:104].numpy() - y)  # the file is in half precision
    assert c.shape[1] == 86 + 18 + 6 and d.max() < 0.05 and d.mean() < 1e-3


def test_without_a_network_it_is_a_force_and_an_offset_with_memory(tmp_path):
    deg, to_grid, to_modes = harmonics()
    sd = np.array([1e-5, 1.0, 1e-3, 5e-6, 2.0, 1e-3])
    C = np.diag(sd**2)
    C[1, 4] = C[4, 1] = 0.8 * sd[1] * sd[4]  # the force on the second row and its offset go together
    torch.save({"S": np.stack([C] * (N + 1)), "lag1": np.stack([np.full(N + 1, 0.6), np.full(N + 1, 0.2)]), "inv": to_grid, "deg": deg}, tmp_path / "gauss.pt")
    op = DayOperator(field(4), str(tmp_path / "gauss.pt"), LEVELS)
    op.reset()
    x, doy = state(800), torch.full((800,), 10)
    days = [torch.cat(op(x, doy), 1).numpy() @ to_modes for _ in range(6)]
    a, b = days[4][..., deg > 0] / sd[None, :, None], days[5][..., deg > 0] / sd[None, :, None]
    assert np.allclose((b**2).mean((0, 2)), 1.0, atol=0.08)
    assert np.allclose((a * b).mean((0, 2)), [0.6] * 3 + [0.2] * 3, atol=0.05)
    assert abs((b[:, 1] * b[:, 4]).mean() - 0.8 * (0.12 + (0.64 * 0.96) ** 0.5) / 1.0) < 0.12  # what two memories leave of it
    op.begin(None, torch.tensor((3 * sd[None, :, None] * np.ones((4, 6, len(deg)))) @ to_grid))
    op.reset()
    g, _ = op(state(4), doy[:4])
    assert abs(float((g.numpy() @ to_modes)[:, 1, 1:].mean()) - 0.6 * 3) < 1e-3  # yesterday's, less what is forgotten


def test_unknown_conditions_are_refused(tmp_path):
    f, ck = checkpoint(tmp_path, "start + force")
    ck["sets"] = "start + moments + force"
    torch.save(ck, f)
    with pytest.raises(ValueError, match="moments"):
        DayOperator(field(1), f, LEVELS)


def test_the_flow_learns_a_conditional_mean_and_variance():
    """One mode's force is known from the condition, another one's size: a small flow gets both."""
    deg, to_grid, to_modes = harmonics()
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    flow = DayFlow(to_grid, to_modes, deg, np.ones(1) * (len(deg) - 1) ** 0.5 / (H * W) ** 0.5, 1, 7, (H, W), 24)
    g2 = torch.tensor(to_grid, dtype=torch.float32)
    opt = torch.optim.Adam(flow.net.parameters(), 3e-3)

    def batch(B):
        a = torch.randn(B, 1, len(deg), generator=gen) * torch.tensor(deg > 0)
        c = (a @ g2).view(B, 1, H, W) * 4
        g = 0.9 * a + math.sqrt(1 - 0.81) * torch.randn(B, 1, len(deg), generator=gen) * torch.tensor(deg > 0)
        return g, torch.randn(B, 1, H, W, generator=gen), torch.cat([c, torch.zeros(B, 6, H, W)], 1), a

    for _ in range(250):
        g1, z1, c, _ = batch(32)
        g0, z0 = torch.randn(g1.shape, generator=gen) * torch.tensor(deg > 0), torch.randn(z1.shape, generator=gen)
        t = torch.rand(32, generator=gen)
        gt, vg = path(g0, g1, t)
        zt, vz = path(z0, z1, t)
        pg, pz = flow(gt, zt, t, c)
        loss = (pg - vg).square().mean() + 0.1 * (pz - vz).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    g1, z1, c, a = batch(256)
    on = torch.tensor(deg > 0)
    with torch.no_grad():
        x, _ = carry(flow, torch.randn(g1.shape, generator=gen) * on, z1, c, 8, together=True)
    r = torch.corrcoef(torch.stack([x[..., on].flatten(), a[..., on].flatten()]))[0, 1]
    assert r > 0.75 and 0.75 < float(x[..., on].std()) < 1.2


def test_a_creation_that_has_lived_in_the_members(tmp_path):
    f, ck = checkpoint(tmp_path, "start")
    to_modes, to_grid, deg = sphere(ck["lat"], ck["lon"], N)
    ck.update(state=None, tie=None, to_grid=to_grid.T, to_modes=to_modes.T, inv=to_grid.T, deg=deg)  # the creation without a flow
    torch.save(ck, f)
    B, rms = 4 * 500, torch.tensor([1e-5, 1.0, 1e-3])
    pi = field(4, 3)
    op = DayOperator(pi, f, LEVELS, lived=0.6)
    to_grid = torch.as_tensor(ck["to_grid"]).float()
    c = torch.randn(B, P, 16, generator=torch.Generator().manual_seed(5)) * 0.5 ** (torch.as_tensor(ck["deg"]) / 2)
    c[:, 2] = c[:, 0]  # two rows that belong together in what lives in the members
    grown = op.departures((c * rms[:, None]) @ to_grid)
    assert float(grown.view(-1, 4, P, H * W).sum(1).abs().max()) < 1e-5
    g = op._base(B, grown)
    assert float((g / rms[:, None]).view(-1, 4, P, 16).sum(1).abs().max()) < 1e-5  # the members' draws sum to zero
    fresh = op._base(B)
    for n in range(1, N + 1):
        m = torch.as_tensor(ck["deg"] == n)
        want = torch.tensor(np.diag(ck["S"][n])).float()
        assert torch.allclose(g[..., m].square().mean((0, 2)) / want, torch.ones(P), atol=0.15)  # size and scales are the creation's
        tie = lambda y: float(torch.corrcoef(torch.stack([y[:, 0][:, m].ravel(), y[:, 2][:, m].ravel()]))[0, 1])  # noqa: E731, B023
        assert abs(tie(g) - 0.6) < 0.08 and abs(tie(fresh)) < 0.05  # what belongs together stays together, as far as its share goes
    assert float(g[..., 0].abs().max()) == 0  # nothing is created in the global mean
    few = DayOperator(pi, f, LEVELS, lived=[[1, 0.8], [3, 0.0]])  # a share by degree
    assert np.allclose(few.lived, [0.8, 0.8, 0.4, 0.0])
    h = few._base(B, grown)[..., torch.as_tensor(ck["deg"] == 3)]
    assert abs(float(torch.corrcoef(torch.stack([h[:, 0].ravel(), h[:, 2].ravel()]))[0, 1])) < 0.05
    own = grown @ torch.as_tensor(ck["to_modes"]).float()
    with_own = lambda y: float((y * own / rms[:, None] ** 2).sum() / ((y / rms[:, None]).square().sum() * (own / rms[:, None]).square().sum()).sqrt())  # noqa: E731
    assert abs(with_own(g)) < 0.03  # the mixture says nothing about the member's own departure …
    assert 0.2 < with_own(DayOperator(pi, f, LEVELS, lived=1.0, along=0.3)._base(B, grown)) < 0.35  # … unless it is asked to
    pi.generator.manual_seed(9)
    a = op._base(8, torch.zeros(8, P, H * W))  # members that are still one leave the fresh draw
    pi.generator.manual_seed(9)
    assert torch.equal(a, op._base(8))


def test_a_creation_that_the_day_has_carried_keeps_its_size(tmp_path):
    f, ck = checkpoint(tmp_path, "start")
    to_modes, to_grid, deg = sphere(ck["lat"], ck["lon"], N)
    ck.update(state=None, tie=None, to_grid=to_grid.T, to_modes=to_modes.T, inv=to_grid.T, deg=deg)
    torch.save(ck, f)
    op = DayOperator(field(4, 3), f, LEVELS, inside={"after": 0.5, "share": [[1, 1.0], [3, 0.2]]})
    assert op.inside == 0.5 and np.allclose(op.share, [1, 1, 0.6, 0.2])
    back, gen = torch.as_tensor(to_modes.T).float(), torch.Generator().manual_seed(2)
    w, d = (torch.randn(2000, P, 16, generator=gen) * torch.tensor(c)[:, None] for c in ([1e-5, 1.0, 1e-3], [3e-5, 0.2, 1e-3]))
    w[..., 0] = 0  # nothing is created in the mean of the sphere, whatever the flow makes of it
    r = op.grown_inside(w @ op.inv.float(), d @ op.inv.float()) @ back
    size = lambda c: torch.stack([c[..., torch.as_tensor(deg == n)].square().mean((0, 2)) for n in range(1, N + 1)])  # noqa: E731
    assert torch.allclose(size(r), size(w), rtol=0.1) and float(r[..., 0].abs().max()) < 1e-6 * float(r.abs().max())
    for n, share in ((1, 1.0), (2, 0.6), (3, 0.2)):
        m = torch.as_tensor(deg == n)
        for q in range(P):
            c = torch.corrcoef(torch.stack([v[:, q][:, m].ravel() for v in (r, d, w)]))[0, 1:]
            assert torch.allclose(c.square(), torch.tensor([share, 1 - share]), atol=0.05)


def test_season_and_levels():
    assert set(FULL) <= set(LEVELS) and season([0]).shape == (1, 3)


def test_the_second_part_is_drawn_for_the_first_one():
    """The board of the data is the map of the day's force and a little more: drawn one after the other it goes with the
    force that was drawn, and with nothing else."""
    deg, to_grid, to_modes = harmonics()
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    on, g2 = torch.tensor(deg > 0), torch.tensor(to_grid, dtype=torch.float32)
    flow = DayFlow(to_grid, to_modes, deg, np.ones(1) * (len(deg) - 1) ** 0.5 / (H * W) ** 0.5, 1, 1, (H, W), 24)
    unit = float((torch.randn(200, 1, len(deg), generator=gen) * on @ g2).std())
    opt = torch.optim.Adam(flow.net.parameters(), 4e-3)
    noise = lambda B: torch.randn(B, 1, len(deg), generator=gen) * on  # noqa: E731
    c = torch.zeros(1, 1, H, W)
    for _ in range(300):
        g1 = noise(32)
        z1 = 0.9 * (g1 @ g2).view(32, 1, H, W) / unit + math.sqrt(1 - 0.81) * torch.randn(32, 1, H, W, generator=gen)
        t = (1.5 * torch.rand(32, flow.parts, generator=gen) - 0.25).clamp(0, 1)
        tg, tz = flow.spread(t)
        gt, vg = path(noise(32), g1, tg)
        zt, vz = path(torch.randn(z1.shape, generator=gen), z1, tz)
        pg, pz = flow(gt, zt, t, c.expand(32, -1, -1, -1))
        loss = ((pg - vg).square().mean((1, 2)) * (t[:, 0] < 1)).mean() + ((pz - vz).square().mean((1, 2, 3)) * (t[:, -1] < 1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    g, z = carry(flow, noise(256), torch.randn(256, 1, H, W, generator=gen), c.expand(256, -1, -1, -1), 6)
    m = (g @ g2).view(256, 1, H, W) / unit
    r = torch.corrcoef(torch.stack([m.flatten(), z.flatten()]))[0, 1]
    assert r > 0.7 and 0.8 < float(z.std()) < 1.2 and 0.8 < float(g[..., on].std()) < 1.2
    # the first part left to the Gaussian: it stays what it was, and the board is drawn for it all the same
    g0 = noise(256)
    g, z = carry(flow, g0, torch.randn(256, 1, H, W, generator=gen), c.expand(256, -1, -1, -1), 6, order=(flow.parts - 1,))
    r = torch.corrcoef(torch.stack([(g0 @ g2).flatten(), z.flatten()]))[0, 1]
    assert torch.equal(g, g0) and r > 0.7 and 0.8 < float(z.std()) < 1.2
    with pytest.raises(ValueError):
        carry(flow, g0, z, c, 6, order=(0, 0))


def test_the_times_of_the_parts():
    deg = np.repeat(np.arange(16), 2 * np.arange(16) + 1)
    flow = DayFlow(np.zeros((len(deg), 8)), np.zeros((8, len(deg))), deg, np.ones(2), 3, 1, (2, 4), 8)
    m, z = flow.spread(torch.tensor([[0.2, 0.5, 0.9]]))
    assert torch.allclose(m[0, 0, deg == 12], torch.tensor(0.2)) and torch.allclose(m[0, 0, deg == 13], torch.tensor(0.5))
    assert float(z) == pytest.approx(0.9) and float(m[0, 0, 0]) == 0.0


def test_a_part_left_to_the_gaussian_remembers_the_day_before(tmp_path):
    f, ck = checkpoint(tmp_path, "start + pairs")
    torch.save({**ck, "lag1": np.full((1, N + 1), 0.6)}, f)
    for order, lag in (((2,), 0.6), ((0, 2, 1), 0.0)):  # only the board from the flow; all of it
        op = DayOperator(field(4), f, LEVELS, order=order)
        op.begin(None, None)
        op.reset()
        a, b = (op(state(400), torch.full((400,), 10))[0] for _ in range(2))
        assert abs(float((a * b).sum() / (a**2).sum()) - lag) < 0.03
        assert abs(float((b**2).sum() / (a**2).sum()) - 1) < 0.05


def test_a_flow_is_followed_as_far_as_it_is_trusted(tmp_path):
    f, ck = checkpoint(tmp_path, "start + pairs")
    ck["state"]["net.last.weight"] = torch.randn_like(ck["state"]["net.last.weight"]) * 0.2
    got = {}
    first = np.ones((P, N + 1)) * np.array([1.0, 0.0, 0.0])[:, None]
    for name, trust in (("bare", None), ("all", (np.ones((P, N + 1)), np.ones(K))), ("none", (np.zeros((P, N + 1)), np.zeros(K))), ("first row", (first, np.zeros(K)))):
        torch.save(ck if trust is None else {**ck, "trust": dict(zip(("force", "board"), trust))}, f)
        op = DayOperator(field(4, 7), f, LEVELS)
        op.begin(None, None)
        op.reset()
        base = op._base
        op._base = lambda B, grown, base=base, name=name: got.setdefault(name + " draw", base(B, grown))
        x = {k: v.clone() for k, v in got.setdefault("state", state(4)).items()}
        got[name] = op(x, torch.full((4,), 10))[0], op.z.clone(), op.inv
    draw = (got["none draw"].double() @ got["none"][2]).float()
    assert torch.equal(got["bare"][0], got["all"][0]) and torch.equal(got["bare"][1], got["all"][1])
    assert torch.equal(got["none"][0], draw) and not torch.allclose(got["bare"][0], draw)
    assert torch.equal(got["first row"][0][:, 1:], draw[:, 1:]) and not torch.allclose(got["first row"][0][:, 0], draw[:, 0])
    assert torch.equal(got["first row"][1], got["none"][1]) and not torch.allclose(got["bare"][1], got["none"][1])
    # what the board draws leaves the force's draws alone: day after day those of the world without a network
    worlds = []
    for state_ in (None, ck["state"]):
        torch.save({**ck, "state": state_, "lag1": np.zeros((1, N + 1)), "trust": {"force": np.zeros((P, N + 1)), "board": np.ones(K)}}, f)
        op = DayOperator(field(4, 7), f, LEVELS)
        op.begin(None, None)
        op.reset()
        worlds.append([(op(state(4), torch.full((4,), 10))[0], op.z) for _ in range(3)])
    assert all(torch.allclose(a, b, atol=1e-6 * float(a.abs().max())) for (a, _), (b, _) in zip(*worlds))
    assert not torch.allclose(worlds[1][0][1], worlds[1][1][1])  # the board's own noise is new every day


def test_the_flow_sets_out_from_what_has_lived(tmp_path):
    """The Gaussian draw first lives in the day; what is handed back is what the flow has moved it by from there."""
    f, ck = checkpoint(tmp_path, "start + pairs")
    to_modes, to_grid, deg = sphere(ck["lat"], ck["lon"], N)  # a turn of these leaves every degree its variance
    ck.update(to_grid=to_grid.T, to_modes=to_modes.T, inv=to_grid.T, deg=deg)
    turned = lambda u: 3 * u.view(-1, P, H, W).roll(5, -1).reshape(-1, P, H * W)  # noqa: E731
    x, doy = state(400), torch.full((400,), 10)
    for kind in ("flow", "untrained flow", "gaussian"):
        c = {**ck, "state": dict(ck["state"]), "lag1": np.full((1, N + 1), 0.6)}
        if kind == "flow":
            c["state"]["net.last.weight"] = torch.randn_like(c["state"]["net.last.weight"]) * 0.2
        if kind == "gaussian":
            c["state"] = None
        torch.save(c, f)
        op = DayOperator(field(4, 7), f, LEVELS, inside={"after": 0.5, "share": 1.0})
        op.begin(None, None)
        op.reset()
        fed, drawn = [], []
        base, carried = op._base, op._power
        op._base = lambda B, grown, base=base, drawn=drawn: drawn.append(base(B, grown)) or drawn[-1]
        moved = op(x, doy, live=lambda u, fed=fed: fed.append(u) or turned(u))[0]
        assert torch.allclose(fed[0], op._on_mesh(drawn[0]))
        if kind == "flow":  # yesterday's is what was made in the end: a draw that has lived and been moved
            lived = (turned(fed[0]).double() @ op.fwd).float()
            lived = lived * (carried(drawn[0]) / carried(lived)).sqrt()[:, op.deg] * torch.as_tensor(op.deg > 0)
            assert float(moved.abs().max()) > 0 and torch.allclose(op._on_mesh(op.g), op._on_mesh(lived) + moved, atol=1e-4 * float(moved.abs().max()))
            assert torch.allclose(carried(lived), carried(drawn[0]), rtol=1e-3)
        else:
            assert float(moved.abs().max()) == 0
        if kind == "gaussian":  # its memory is that of the draws, not of what the day has made of them
            assert torch.equal(op.g, drawn[0])
            op(x, doy, live=lambda u, fed=fed: fed.append(u) or turned(u))
            assert abs(float((fed[0] * fed[1]).sum() / (fed[0] ** 2).sum()) - 0.6) < 0.03


def test_how_far_a_fitted_flow_is_trusted(capsys):
    """Velocities that are right, twice too large, only noise, and of the wrong sign on days the fit has not seen."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "topo"))
    import day_operator as script
    deg = np.repeat(np.arange(31), 2 * np.arange(31) + 1)
    T, rows, on = 200, {"zeta": [0, 1], "temp": [1, 2], "lnps": [2, 3]}, torch.tensor(deg > 0)
    D = {"dates": range(T), "train": np.arange(T) < 192, "test": np.arange(T) >= 192, "deg": deg, "rows": rows, "g": np.zeros((T, 6, len(deg)), np.float32),
         "z": np.zeros((T, 2, H, W), np.float32), "C": np.zeros((T, 1, H, W), np.float16), "fixed": torch.zeros(1, 4, H, W), "ang": np.zeros((T, 2), np.float32),
         "before": None, "w": torch.ones(H, W), "creation": lambda x: x * on, "row_rms": np.ones(6)}
    flow = DayFlow(np.zeros((len(deg), H * W)), np.zeros((H * W, len(deg))), deg, np.ones(6), 2, 7, (H, W), 8)
    gen = torch.Generator().manual_seed(0)

    def velocity(g, z, t, c):
        """The data are zero: on the way there the velocity is known from the place, −π/2 tan(πt/2) x."""
        tg, tz = flow.spread(t)
        assert c.shape == (len(g), 7, H, W)
        way = lambda x, t: -math.pi / 2 * torch.tan(math.pi / 2 * t.clamp(max=0.9999)) * x  # noqa: E731
        vg, vz = way(g, tg), way(z, tz.view(-1, 1, 1, 1))
        vg = vg * torch.tensor([1.0, 2.0, 0.0, -1.0, 1.25, 1.0])[:, None]
        vg[:, 2] = torch.randn(vg[:, 2].shape, generator=gen)
        return vg, vz * torch.tensor([1.0, 4.0])[:, None, None]

    made = SimpleNamespace(trust=1, eval=lambda: None, spread=flow.spread, at=flow.at, parts=flow.parts)
    call = type("Made", (), {"__call__": lambda self, *a: velocity(*a), "__getattr__": lambda self, k: getattr(made, k)})()
    held = script.held_out(D)
    assert held.sum() == 24 and held[84:96].all() and held[180:192].all()
    t = script.trust(call, D, draws=1)
    assert t["force"].shape == (6, 31) and np.all(t["force"][:, 0] == 0)
    want = np.array([1.0, 0.5, 0.0, 0.0, 0.8, 1.0])
    assert np.allclose(t["force"][:, 1:].mean(1), want, atol=0.02) and np.allclose(t["force"][[0, 1, 3, 4, 5], 1:], want[[0, 1, 3, 4, 5], None], atol=0.02)
    assert np.allclose(t["board"], [1.0, 0.25], atol=0.02)
    said = capsys.readouterr().out
    assert "unseen year" in said and "zeta" in said


def test_a_fit_from_the_days_to_the_core(tmp_path, monkeypatch, capsys):
    """Made-up days whose evening board follows from the one of the start, and whose force nobody can know: the fit finds the
    first, its losses and factors say so, and its file runs in the core's operator."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "topo"))
    import day_operator as script
    rng, h, w, n_max, kinds, rows = np.random.default_rng(0), 16, 32, 14, 12, {"zeta": [0, 13], "lnps": [13, 14]}
    lat, lon = -90 + 180 * (np.arange(h) + 0.5) / h, np.arange(w) * 360 / w
    to_modes, to_grid, deg = (np.asarray(v).T if np.ndim(v) == 2 else v for v in sphere(lat, lon, n_max))
    T, P2, on = 216, 28, deg > 0
    train, c = np.arange(T) < 192, rng.normal(size=(T, kinds, h, w)).astype(np.float32)
    z = 0.9 * c + math.sqrt(1 - 0.81) * rng.normal(size=c.shape).astype(np.float32)
    # the days the fit does not see are rougher ones: nothing is known of their force either
    g = (rng.normal(size=(T, P2, len(deg))) * on * np.where(script.held_out({"dates": range(T)}), 1.3, 1.0)[:, None, None]).astype(np.float32)
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    area = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, w))
    size = np.stack([(g[:, :, (deg >= lo) & (deg <= hi)] ** 2).sum(-1).mean(0) for lo, hi in script.STAGES])
    D = {"dates": range(T), "train": train, "test": ~train, "deg": deg, "rows": rows, "g": g, "z": z, "C": c.astype(np.float16), "fixed": torch.zeros(1, 4, h, w),
         "ang": np.zeros((T, 2), np.float32), "before": None, "w": t(area / area.mean()), "creation": lambda x: x * torch.tensor(on), "size": t(size),
         "row_rms": np.full(P2, ((on.sum()) / (4 * math.pi)) ** 0.5), "to_grid": t(to_grid), "to_modes": t(to_modes), "turn": t(script.turned_modes(to_grid, to_modes, deg, h)),
         "at": {"pairs": slice(0, kinds)}, "cond sets": "pairs", "f": {"lag1": np.zeros((2, n_max + 1))}, "S": np.stack([np.eye(P2)] * (n_max + 1)), "zsd": np.ones(kinds),
         "zclim": np.stack([np.full((kinds, h, w), 3.0)] + [np.zeros((kinds, h, w))] * 2), "keep": {"pairs": {"mean": np.full(kinds, 3.0), "sd": np.ones(kinds)}},
         "lat": lat, "lon": lon, "inv": to_grid, "land": np.zeros((h, w)), "height": np.zeros((h, w))}
    monkeypatch.setattr(script, "prepare", lambda a: D)
    script.fit(SimpleNamespace(out_dir=str(tmp_path), sets="pairs", force="made_up.npy", name="t", train=[2016], year=2017, width=8, blocks=1, drop=0.0, lr=6e-3,
                               decay=0.02, batch=16, epochs=14, say=7, ema=0.9, forget=0.1, mirror=True, board_weight=0.5, steps=4, seed=0))
    said, result = capsys.readouterr().out, json.load(open(tmp_path / "t.json"))
    ck = torch.load(tmp_path / "t.pt", weights_only=False)
    large, small, board = result["test loss"]
    assert board < 0.75 and 0.97 < large < 1.1 and 0.97 < small < 1.1, said  # √(1 − 0.81) = 0.44 is all there is to know
    assert result["without"]["pairs"][2] > 0.95 and ck["trust"]["board"].min() > 0.6 and ck["trust"]["force"].mean() < 0.4
    held = [float(x) for x in said.split("one after the other:")[-1].split("(")[0].split() if x[0].isdigit()]
    assert held[0] < 1.1 and held[1] < 1.1  # in units of the same days, not of the quieter ones that were fitted
    op = DayOperator(SimpleNamespace(members=4, generator=torch.Generator().manual_seed(0), P=14, inv=torch.zeros(1)), str(tmp_path / "t.pt"), LEVELS)
    start = torch.tensor(rng.normal(size=(1, kinds, h, w))).float() + 3
    op.begin(start, None)
    op.reset()
    a, b = op({}, torch.full((4,), 10))
    assert a.shape == b.shape == (4, 14, h * w) and torch.isfinite(a).all()
    assert float(torch.corrcoef(torch.stack([op.z.mean(0).ravel(), start.ravel()]))[0, 1]) > 0.6
