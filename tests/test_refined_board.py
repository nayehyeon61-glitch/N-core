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
    c, dx, dy, w = rb.cells(LAT, LON, CLAT, CLON)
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
