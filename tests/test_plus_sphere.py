"""The 1.5° grid of the + version: the shift between the poles, the harmonics, the way to the mesh (design.md §65.75)."""

import numpy as np
import pytest
import torch

from ncore.manifold import SphereMesh
from ncore.manifold.face_spectral import FaceSpectralRemap, real_sh
from ncore.manifold.trisk import DualMesh
from ncore.plus.sphere import EARTH, GridMesh, Harmonics, rows_of, shift_rows, unshift_rows


def by_hand(nmax, lat, w, seed=0):
    """A field and its wind (ψ = field) on any rows from the direct series."""
    la, lo = np.meshgrid(np.deg2rad(lat), 2 * np.pi * np.arange(w) / w, indexing="ij")
    c = np.random.default_rng(seed).standard_normal((nmax + 1) ** 2)
    Y, Yl, Yp, _, _ = real_sh(nmax, np.pi / 2 - la.ravel(), lo.ravel())
    cos = np.cos(la).clip(1e-9)
    f, dl, dp = ((X @ c).reshape(la.shape) for X in (Y, Yl, Yp))
    return f, -dp / EARTH, dl / (EARTH * cos)


def test_the_shift_between_the_poles():
    h, w = 24, 48
    with_poles, between = np.linspace(-90, 90, h + 1), rows_of(h)
    f, u, v = (torch.as_tensor(x) for x in by_hand(9, with_poles[1:-1], w))
    g, ug, vg = (torch.as_tensor(x) for x in by_hand(9, between, w))
    poles = by_hand(9, np.array([-90 + 1e-3, 90 - 1e-3]), w)  # a wind at the pole is told by the longitude it is seen from
    ends = lambda k, x: torch.cat([torch.as_tensor(poles[k][:1]), x, torch.as_tensor(poles[k][1:])])  # noqa: E731
    f, u, v = ends(0, f), ends(1, u), ends(2, v)
    assert torch.allclose(shift_rows(f), g, atol=1e-3)
    assert torch.allclose(shift_rows(u, vector=True), ug, atol=1e-3 * float(ug.std())) and torch.allclose(shift_rows(v, vector=True), vg, atol=1e-3 * float(vg.std()))
    for x, vec in ((f, False), (u, True), (v, True)):
        assert torch.allclose(unshift_rows(shift_rows(x, vec), vec), x, atol=1e-4 * float(x.abs().max()))


@pytest.fixture(scope="module")
def sphere():
    return Harmonics(48, 96, 40)


def test_scalars_and_winds_of_the_harmonics(sphere):
    f, u, v = (torch.as_tensor(x).float() for x in by_hand(40, rows_of(48), 96))
    c = sphere.coef(f)
    assert torch.allclose(sphere.grid(c), f, atol=2e-4 * float(f.std()) * 10)
    assert float(sphere.power(c).sum()) == pytest.approx(float((f**2 * sphere.area[:, None]).sum() / 96), rel=1e-3)
    zeta, div = sphere.vortdiv(u, v)
    lap = sphere.laplace * c
    assert float((zeta - lap).abs().max()) < 2e-3 * float(lap.abs().max()) and float(div.abs().max()) < 2e-3 * float(lap.abs().max())
    back = sphere.wind(zeta, div)
    assert float((back[0] - u).abs().max()) < 3e-3 * float(u.std()) and float((back[1] - v).abs().max()) < 3e-3 * float(v.std())
    # a divergent wind: ∇χ = (v_ψ, −u_ψ) turned by a right angle
    zeta, div = sphere.vortdiv(v, -u)
    assert float((div - lap).abs().max()) < 2e-3 * float(lap.abs().max()) and float(zeta.abs().max()) < 2e-3 * float(lap.abs().max())
    both = sphere.wind(lap, 0.5 * lap)
    assert torch.allclose(both[0], u + 0.5 * v, atol=3e-3 * float(u.std())) and torch.allclose(both[1], v - 0.5 * u, atol=3e-3 * float(u.std()))


def test_the_draw_is_white(sphere):
    c = sphere.draw(400, generator=torch.Generator().manual_seed(0))
    p = sphere.power(c).mean(0) / (2 * sphere.degree + 1)
    assert float((p - 1).abs().max()) < 0.25 and float(p.mean()) == pytest.approx(1, abs=0.02)
    f = sphere.grid(sphere.draw(200, generator=torch.Generator().manual_seed(1)) / (2 * sphere.degree + 1).sqrt())
    var = f.var((0, 2)) / 41
    assert float(var.min()) > 0.8 and float(var.max()) < 1.2  # the same everywhere, up to the poles


def test_the_way_to_the_mesh_and_back(tmp_path):
    mesh = SphereMesh.icosahedral(3)
    dual = DualMesh(mesh)
    h, w, top = 32, 64, 16
    lat, lon = rows_of(h), 360 / w * np.arange(w)
    new = GridMesh(mesh, dual, Harmonics(h, w, 30), top, cache=str(tmp_path))
    old = FaceSpectralRemap(mesh, lat, lon, nmax=top, stokes=True)
    old.add_dual_edges(dual)
    f, u, v = (torch.as_tensor(x).float() for x in by_hand(top, lat, w, 1))
    close = lambda a, b, tol: float((a - b).std()) < tol * float(b.std())  # noqa: E731
    assert close(new.scalar_to_mesh(f), old.scalar_to_mesh(f), 1e-3)
    assert close(new.winds_to_dual_edges(u, v), old.winds_to_dual_edges(u, v), 1e-3)
    x = torch.randn(2, mesh.n_vertices)
    assert torch.allclose(new.scalar_to_grid(x), old.scalar_to_grid(x), atol=1e-5)
    z, d = new.scalar_to_mesh(sph_vort(new.sh, u, v)), torch.zeros(mesh.n_vertices)
    assert all(close(a, b, 1e-2) for a, b in zip(new.vortdiv_to_grid(z, d), old.vortdiv_to_grid(z, d)))  # other quadratures of what lies above ``top``
    again = GridMesh(mesh, dual, Harmonics(h, w, 30), top, cache=str(tmp_path))  # from the file
    assert torch.equal(again.to_grid.val, new.to_grid.val)


def sph_vort(sh, u, v):
    return sh.grid(sh.vortdiv(u, v)[0])
