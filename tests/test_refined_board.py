"""What the board of the refined field shows of its persistent pairs (scripts/topo/refined_board.py, design.md §65.31)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
import refined_board as rb  # noqa: E402

LAT, LON = np.linspace(-90, 90, 121), np.arange(240) * 1.5
CLAT, CLON = -90 + 5.625 * (np.arange(32) + 0.5), 5.625 * np.arange(64)


def bump(lat, lon, height, width=6.0):
    """A round high (or low, below 0) on the sphere."""
    a, b, c, d = (np.deg2rad(v) for v in (LAT[:, None], LON[None], lat, lon))
    cos = np.sin(a) * np.sin(c) + np.cos(a) * np.cos(c) * np.cos(b - d)
    return height * np.exp(-0.5 * (np.degrees(np.arccos(np.clip(cos, -1, 1))) / width) ** 2)


def cell(lat, lon):
    return int(np.abs(CLAT - lat).argmin()), int(np.abs((CLON - lon + 180) % 360 - 180).argmin())


def test_every_pair_shows_its_depth_in_the_cell_of_its_centre():
    highs, lows = {(30.0, 60.0): 5.0, (42.0, 150.0): 3.0, (-30.0, 240.0): 2.0}, {(-40.5, 90.0): -6.0, (10.5, 300.0): -4.0}
    f = sum(bump(*at, h) for at, h in {**highs, **lows}.items())
    x = np.zeros((2, 6, len(LAT), len(LON)), np.float32)
    x[0, 0], x[1, 3] = f, 2 * f
    sd = np.ones((6, len(LAT)))
    sd[3] = 4.0
    y = rb.Board(LAT, LON, CLAT, CLON, sd)(x).numpy()
    assert y.shape == (2, 6, len(rb.KEPT), 32, 64)
    high, low, owner = y[0, 0, :3]
    # depth: from the centre to the saddle where the basin meets an older one, here the flat land between them; the oldest has none
    for at, h in highs.items():
        assert abs(high[cell(*at)] - (0 if h == 5.0 else h)) < 0.05
    for at, h in lows.items():
        assert abs(low[cell(*at)] - (0 if h == -6.0 else -h)) < 0.05
    # a point lies in the basin of a high and in that of a low: the deeper of the two owns it
    assert owner[cell(10.5, 300.0)] < -3.5 and owner.max() < 3.01
    # in units of the row's own rms, and only where something is
    assert np.allclose(y[1, 3, 0], 0.5 * high, atol=1e-2) and not y[0, 1:].any() and not y[1, 0].any()


def test_the_place_of_a_pair_in_its_cell(tmp_path, monkeypatch, capsys):
    """Seen from the cell's centre, to the north and to the east; what ``board`` keeps of it in files is what a forecast starts with."""
    from types import SimpleNamespace

    import datetime as dt
    import torch
    from ncore.forecast import Forecaster

    highs, low = {(30.0, 60.0): 5.0, (42.0, 150.0): 3.0, (-30.0, 240.0): 2.0}, (-40.5, 90.0)
    x = np.zeros((3, 6, len(LAT), len(LON)), np.float32)
    x[1, 4] = sum(bump(*at, h) for at, h in highs.items()) + bump(*low, -4.0) + bump(10.5, 300.0, -6.0)
    B = rb.Board(LAT, LON, CLAT, CLON, np.ones((6, len(LAT))))
    y, at = B(x, places=True)
    assert np.array_equal(y.numpy(), B(x).numpy()) and at.shape == (3, 6, 2, 2, 32, 64) and at.abs().max() <= 0.5
    for kind, (lat, lon) in ((0, (42.0, 150.0)), (0, (-30.0, 240.0)), (1, low)):
        i, j = cell(lat, lon)
        assert np.allclose(at[1, 4, kind, :, i, j], [(lat - CLAT[i]) / 5.625, (lon - CLON[j]) / 5.625], atol=1e-5)
    assert not at[0].any() and not at[1, 4, 0][:, y[1, 4, 0] == 0].any()
    # in two parts, as files
    (tmp_path / "fine" / "2015").mkdir(parents=True)
    np.savez(tmp_path / "fine" / "static.npz", lat=LAT, lon=LON)
    np.savez(tmp_path / "static.npz", lat=CLAT, lon=CLON)
    np.save(tmp_path / "fine" / "2015" / "vo.npy", np.zeros((8, 1)))  # January 1 and 2, the fields at 18 UTC of the second day
    monkeypatch.setattr(rb, "reference", lambda a: (None, np.ones((6, len(LAT)))))
    monkeypatch.setattr(rb, "anomaly", lambda a, year, i, clim: x[(np.arange(i.start, i.stop) == 7).astype(int)])
    for part in ("0/2", "1/2"):
        rb.board(SimpleNamespace(out=str(tmp_path / "board"), fine=str(tmp_path / "fine"), coarse=str(tmp_path), years=[2015], part=part, batch=4, season=False))
    op = SimpleNamespace(board_dir=str(tmp_path / "board"), refined=SimpleNamespace(placed=True))
    start = Forecaster._board(op, torch.tensor([dt.datetime(2015, 1, 2, 18, tzinfo=dt.timezone.utc).timestamp()]))
    assert start.shape == (1, 36, 32, 64) and "2015 whole" in capsys.readouterr().out
    assert np.allclose(start[0, :12], np.log1p(y[1, :, :2].numpy().reshape(12, 32, 64)), atol=1e-3)
    assert np.allclose(start[0, 12:], at[1].numpy().reshape(24, 32, 64), atol=0.003)


def test_the_moments_are_those_about_the_cell_s_mean():
    east = np.sin(np.deg2rad(LON))[None] * np.ones((len(LAT), 1))
    north = np.sin(np.deg2rad(LAT))[:, None] * np.ones((1, len(LON)))
    x = np.zeros((1, 6, len(LAT), len(LON)), np.float32)
    x[0, 0], x[0, 1], x[0, 2] = east, north, 7.0
    y = rb.Board(LAT, LON, CLAT, CLON, np.ones((6, len(LAT))))(x).numpy()[0]
    i, j = cell(2.8, 0.0)
    assert y[0, 3, i, j] > 0.005 and abs(y[0, 4, i, j]) < 1e-6 and y[0, 3, i, cell(2.8, 180.0)[1]] < -0.005
    assert y[1, 4, i, j] > 0.005 and abs(y[1, 3, i, j]) < 1e-6
    assert (y[0, 5] >= 0).all() and np.abs(y[2, 3:]).max() < 1e-5


def test_every_point_belongs_to_the_nearest_cell():
    from ncore.stochastic.refined import cells

    c, dx, dy, w = cells(LAT, LON, CLAT, CLON)
    assert np.abs(dx).max() <= 1 + 1e-9 and (np.abs(dy).reshape(121, 240)[1:-1] <= 1 + 1e-9).all()
    k = 60 * 240 + 100  # the equator, 150° E
    assert divmod(int(c[k]), 64)[1] == cell(0.0, 150.0)[1] and abs(CLAT[c[k] // 64]) < 2.82 and (w > 0).all()
    assert len(np.unique(c)) == 32 * 64


def test_score_of_members_drawn_with_zero_sum():
    # truth and members of one distribution: the score is E|x − x′| / 2 = 1 / √π, for independent members and for centred ones
    from board_dynamics import fair_crps

    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((4, 200000)), rng.standard_normal(200000)
    c = (x - x.mean(0)) * (4 / 3) ** 0.5
    assert abs(fair_crps(x, y).mean() * np.pi**0.5 - 1) < 0.01
    assert abs(fair_crps(c, y, centred=True).mean() * np.pi**0.5 - 1) < 0.01
    assert fair_crps(c, y).mean() * np.pi**0.5 < 0.86  # what the fair rule would give them


def test_vorticity_of_winds_on_a_grid_with_poles():
    """A solid rotation, and a wave whose streamfunction is a spherical harmonic, ζ = −n(n + 1) ψ / a²."""
    from board_baseline import RADIUS, vorticity
    lat, lon = np.linspace(-90, 90, 121), np.arange(240) * 1.5
    p, q = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None]
    c, s = np.cos(p), np.sin(p)
    z = vorticity(30 * c * np.ones_like(q), np.zeros((121, 240)), lat)
    want = 2 * 30 / RADIUS * s * np.ones_like(q)
    assert np.allclose(z[1:-1], want[1:-1], atol=1e-16) and np.allclose(z, want, rtol=1e-3)  # a pole takes the mean of the circle beside it
    # ψ = c³ s cos 3λ (n = 4, m = 3):  u = −∂ψ/a∂φ, v = ∂ψ/(a c ∂λ)
    u, v = -(c**4 - 3 * c**2 * s**2) * np.cos(3 * q) / RADIUS, -3 * c**2 * s * np.sin(3 * q) / RADIUS
    z = vorticity(np.stack([u, 2 * u]), np.stack([v, 2 * v]), lat)
    want = -20 * c**3 * s * np.cos(3 * q) / RADIUS**2
    assert z.shape == (2, 121, 240) and np.allclose(z[0], want, atol=1e-3 * np.abs(want).max(), rtol=0) and np.allclose(z[0, 1:-1], want[1:-1], atol=1e-9 * np.abs(want).max(), rtol=0) and np.allclose(z[1], 2 * z[0])


def test_scores_of_a_board_and_of_what_stands_beside_it(tmp_path, monkeypatch, capsys):
    """Members around the truth, the truth itself, and a forecast in which the pairs stay where they were."""
    import datetime as dt
    import json
    from types import SimpleNamespace

    import board_dynamics as bd
    rng = np.random.default_rng(0)
    for y, T in ((2016, 1464), (2017, 1460)):
        np.save(tmp_path / f"{y}.npy", np.exp(rng.normal(size=(T, 6, 6, 4, 8))).astype(np.float16))
    dates = [dt.date(2017, m, 5) for m in range(1, 13)]
    true = np.stack([bd.dn.board_channels(SimpleNamespace(board=str(tmp_path)), [d + dt.timedelta(days=k) for d in dates], 0, ("high", "low")) for k in range(4)], 1)
    os.makedirs(tmp_path / "run")
    json.dump({"meta": {"dates": [d.isoformat() for d in dates]}}, open(tmp_path / "run" / "result.json", "w"))
    e = rng.normal(size=(12, 4, 3, 12, 4, 8))
    np.save(tmp_path / "run" / "w.board.npy", (true[:, None, 1:] + 0.2 * (e - e.mean(1, keepdims=True))).astype(np.float16))
    np.save(tmp_path / "truth_2017.board.npy", true[:, None, 1:].astype(np.float16))
    np.save(tmp_path / "stays_2017.board.npy", np.repeat(true[:, None, :1], 3, 2)[:, :, :2].astype(np.float16))  # two days of three
    monkeypatch.setattr(sys, "argv", ["board_dynamics.py", f"{tmp_path / 'run'}:w", "--board", str(tmp_path), "--train", "2016", "--beside",
                                      str(tmp_path / "truth_2017.board.npy"), str(tmp_path / "stays_2017.board.npy")])
    bd.main()
    out = json.load(open(tmp_path / "run" / "w_board.json"))
    a = lambda *k: np.asarray(out[k[0]] if len(k) == 1 else out["beside"][k[0]][k[1]] if len(k) == 2 else out["beside"][k[0]][k[1]][k[2]])  # noqa: E731
    assert a("placed").shape == (3, 12) and a("placed").min() > 0.99 and 0.9 < a("placed by one member").min() < 0.99 and a("crps").max() < 0.3
    assert np.allclose(a("truth_2017", "placed"), 1, atol=1e-5) and a("truth_2017", "crps").max() < 1e-3
    assert np.allclose(a("truth_2017", "turnover", "born"), np.asarray(out["nature"]["born"]), atol=0.02) and 0.6 < np.mean(out["nature"]["gone"]) < 0.95
    assert a("stays_2017", "placed").shape == (2, 12) and np.allclose(a("stays_2017", "placed"), np.asarray(out["stayed"])[:2], atol=1e-3)
    assert a("stays_2017", "turnover", "born").max() == 0 and np.abs(np.asarray(out["stayed"])).max() < 0.35 and a("stays_2017", "crps").min() > 1.1
    assert "   -" in capsys.readouterr().out  # what a forecast does not reach is left empty


def test_a_coarse_field_read_as_a_smooth_one():
    import torch
    from ncore.stochastic.refined import CoarsePairs, Finer

    def f(lat, lon):  # spherical harmonics, one of them different on the two sides of a pole
        a, b = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None]
        return np.cos(a) ** 5 * np.cos(5 * b) + np.sin(a) * np.cos(a) * np.sin(b) + np.sin(a) ** 3

    y = Finer(CLAT, CLON, LAT, LON)(torch.tensor(f(CLAT, CLON)))
    assert np.abs(y.numpy() - f(LAT, LON)).max() < 1e-5
    # the pairs of the smooth field are those that the field itself has on the fine grid, though the coarse one has a 14th of the points
    rng = np.random.default_rng(0)
    parts = [(np.degrees(np.arcsin(rng.uniform(-1, 1))), rng.uniform(0, 360), rng.normal()) for _ in range(200)]  # no flat places: there a rounding decides whose basin it is
    points = lambda lat, lon: sum(h * np.exp((np.sin(np.deg2rad(lat))[:, None] * np.sin(np.deg2rad(p)) + np.cos(np.deg2rad(lat))[:, None] * np.cos(np.deg2rad(p))  # noqa: E731
                                                * np.cos(np.deg2rad(lon[None] - q)) - 1) / np.deg2rad(12.0) ** 2) for p, q, h in parts)
    one = np.ones((6, len(LAT)))
    z = CoarsePairs(CLAT, CLON, LAT, LON, one)(torch.tensor(np.stack([np.stack([points(CLAT, CLON)] * 6)]))).numpy()
    want = rb.Board(LAT, LON, CLAT, CLON, one)(np.stack([np.stack([points(LAT, LON)] * 6)]).astype(np.float32)).numpy()[:, :, :3].reshape(1, 18, 32, 64)
    want = np.sign(want) * np.log1p(np.abs(want))
    assert z.shape == want.shape and (want[0, 0] > 0.1).sum() > 3
    assert np.abs(z - want)[:, [0, 1, 3, 4]].max() < 1e-3 and (np.abs(z - want) > 0.02).mean() < 0.01  # rounding can still move a border


def test_board_is_read_across_new_year(tmp_path):
    """Six hours after a start on December 31 it is January 1: the next year's file, also when no start lies in that year."""
    import datetime as dt
    from types import SimpleNamespace

    import board_dynamics as bd
    for y, T in ((2015, 1460), (2016, 1464)):
        np.save(tmp_path / f"{y}.npy", np.full((T, 6, 6, 4, 8), y - 2010, np.float16) + (np.arange(T) % 4)[:, None, None, None, None].astype(np.float16) / 8)
    read = lambda d, back: np.expm1(bd.dn.board_channels(SimpleNamespace(board=str(tmp_path)), [d], back, ("high", "low")))  # noqa: E731
    assert np.allclose(read(dt.date(2015, 12, 31), 0), 5.375, atol=1e-3) and np.allclose(read(dt.date(2015, 12, 31), -12), 6.125, atol=1e-3)
    assert np.allclose(read(dt.date(2016, 1, 1), 24), 5.375, atol=1e-3)


def test_the_strongest_of_all_ends_at_the_seasons_value():
    highs, lows = {(30.0, 60.0): 5.0, (42.0, 150.0): 3.0}, {(-40.5, 90.0): -6.0, (10.5, 300.0): -4.0}
    x = np.zeros((2, 6, len(LAT), len(LON)), np.float32)
    x[0, 2] = sum(bump(*at, h) for at, h in {**highs, **lows}.items())
    rng = np.random.default_rng(0)
    for r in range(6):  # a rough field: many pairs, some in the cell of the strongest
        x[1, r] = sum(bump(rng.uniform(-80, 80), rng.uniform(0, 360), rng.normal(), 3.0) for _ in range(150))
    sd = np.ones((6, len(LAT)))
    sd[2] = 2.0
    old, new = rb.Board(LAT, LON, CLAT, CLON, sd), rb.Board(LAT, LON, CLAT, CLON, sd, season=True)
    (y, p), (z, q) = old(x, places=True), new(x, places=True)
    for k, d in ((0, highs), (1, lows)):
        for at, h in d.items():
            assert abs(z[0, 2, k][cell(*at)] - abs(h) / 2) < 0.05
    assert np.array_equal(y[:, :, 2:], z[:, :, 2:]) and (z >= y)[:, :, :2].all()
    assert ((z != y).sum((-1, -2))[1, :, :2] <= 1).all() and (z != y)[1].any()
    # put into the boards that lack them, the same
    whole = lambda p: (254 * p).round().numpy().astype(np.int8)  # noqa: E731
    b, at = rb.mended(x, sd, old, y.numpy().astype(np.float16), whole(p))
    assert np.array_equal(b, z.numpy().astype(np.float16)) and np.array_equal(at, whole(q))
