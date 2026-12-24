import os
import sys

import numpy as np
import pytest
import torch
from scipy.special import lpmv

from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic import places
from ncore.stochastic.annihilation import Blocks, slices
from ncore.stochastic.day_operator import Creation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "topo"))
N = 14


@pytest.fixture(scope="module")
def sphere():
    """Spherical harmonics to degree N at the points of a small mesh: (xyz, inv [M, V], fwd [V, M], deg)."""
    xyz = np.asarray(ManifoldOperators(SphereMesh.icosahedral(3)).unit_xyz, float)
    lon, y, deg = np.arctan2(xyz[:, 1], xyz[:, 0]), [], []
    for n in range(N + 1):
        for m in range(-n, n + 1):
            v = lpmv(abs(m), n, xyz[:, 2]) * (np.cos(m * lon) if m >= 0 else np.sin(-m * lon))
            y.append(v / np.sqrt((v**2).mean()))
            deg.append(n)
    inv = np.stack(y)
    return xyz, inv, np.linalg.pinv(inv), np.array(deg)


def test_bands_and_hats_share_out_one(sphere):
    xyz, _, _, _ = sphere
    psi, (cells, hat) = places.bands(N), places.around(xyz, 162)
    assert np.allclose((psi[:, 1:] ** 2).sum(0), 1) and not psi[:, 0].any()
    assert np.allclose(np.bincount(cells.ravel(), hat.ravel(), minlength=len(xyz)), 1)
    assert len(places.bands(30)) == 5 and np.allclose(places.bands(30)[-1], np.arange(31) > 25)  # what lies beyond the last knot, by itself


def test_what_is_created_goes_together_as_it_does_at_its_place(sphere):
    """Temperature and surface pressure that err together outside of the tropics and against each other inside, larger in one half of the
    globe, with a spectrum of their own: a law for every place draws it, one per degree draws neither."""
    xyz, inv, fwd, deg = sphere
    lat, T, rng = np.rad2deg(np.arcsin(xyz[:, 2])), 600, np.random.default_rng(0)
    share, east = np.clip((40 - np.abs(lat)) / 25, 0, 1), 1 + 0.5 * xyz[:, 1]
    a, b = (rng.normal(size=(T, 2, len(deg))) * (deg > 0) for _ in range(2))
    a[:, 1], b[:, 1] = 0.9 * a[:, 0] + 0.3 * a[:, 1], -0.9 * b[:, 0] + 0.3 * b[:, 1]
    w = ((((a @ inv) * (1 - share) + (b @ inv) * share) * east) @ fwd * (deg > 0) / (1 + deg)).astype(np.float32)
    white = torch.randn(T, 2, len(deg), generator=torch.Generator().manual_seed(1))
    x = places.Places(places.fit(lambda i: w[i], np.arange(T), xyz, inv, fwd, deg), inv, fwd, deg)(white).numpy()
    S = np.stack([np.cov(w[..., s].transpose(1, 0, 2).reshape(2, -1)) for s in slices(deg)])
    globe = Creation(S, deg)(white).numpy()

    def seen(c):
        t, p = ((c * (deg > 3)) @ inv).transpose(1, 0, 2)
        cov = lambda u, v, on: float((u[:, on] * v[:, on]).mean())  # noqa: E731
        r = [cov(t, p, on) / np.sqrt(cov(t, t, on) * cov(p, p, on)) for on in (np.abs(lat) < 12, np.abs(lat) > 45)]
        return r, cov(t, t, xyz[:, 1] > 0.5) / cov(t, t, xyz[:, 1] < -0.5)

    (r, half), (r1, half1), (r0, half0) = seen(w), seen(x), seen(globe)
    assert r[0] < -0.8 and r[1] > 0.8 and half > 3
    assert r1[0] < -0.5 and r1[1] > 0.65 and half1 > 1.7  # a band of few degrees sees a place no sharper than it is wide
    assert abs(r0[0] - r0[1]) < 0.1 and abs(half0 - 1) < 0.2
    size = lambda c: np.stack([(c[..., s] ** 2).mean((0, 2)) for s in slices(deg)[1:]])  # noqa: E731
    assert np.abs(size(x) / size(w) - 1).max() < 0.15 and not x[..., 0].any()


def test_the_tie_to_the_vorticity_is_laid_on_what_the_places_draw(sphere):
    """``day_end.laws`` with places: the rows beside the tie have the law of their place, and mass follows the drawn wind."""
    import day_end as de
    xyz, inv, fwd, deg = sphere
    at, T = slices(deg), 300
    blocks, w = Blocks(inv, fwd, deg), np.random.default_rng(0).normal(size=(T, 4, len(deg))).astype(np.float32)  # ζ, T at the end and in the mean
    w[..., 0] = 0
    b = blocks(torch.from_numpy(w[:, [0, 2]])).numpy()
    signed = [i for i in range(b.shape[1]) if abs((b[:, i] * w[:, 0]).sum()) < 0.1 * (w[:, 0] ** 2).sum() and (b[:, i] ** 2).sum() > 0][0]
    w[:, 1] = -1.2 * b[:, signed] + 0.5 * w[:, 1]
    law = de.laws(w, np.arange(T) < 250, at, {"zeta": (0, 1)}, {"inv": inv, "fwd": fwd, "deg": deg}, True, xyz, 42)
    x = Creation.of({**law, "inv": inv, "deg": deg})(torch.randn(T, 4, len(deg), generator=torch.Generator().manual_seed(1))).numpy()
    y = blocks(torch.from_numpy(x[:, [0, 2]])).numpy()[:, signed]
    assert (y * x[:, 1]).sum() / np.sqrt((y**2).sum() * (x[:, 1] ** 2).sum()) < -0.7
    assert abs((x[:, 1] ** 2).sum() / (w[:, 1] ** 2).sum() - 1) < 0.1
