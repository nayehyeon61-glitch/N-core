"""Monitor functions of a partition (design.md §29): the equidistribution functional and its minimiser, the density
with its cap, and the neural operator from the state to the density, which is defined on functions of the manifold and
so gives the same density whatever partition the state is sampled on."""

import numpy as np
import pytest
import torch

from ncore.manifold import SphereMesh
from ncore.manifold.monitor import MonitorOperator, density, eigenbasis, equidistribution, lowpass
from ncore.manifold.operators import ManifoldOperators
from ncore.manifold.partition import SmoothDensity, TabulatedDensity, real_sph_harm, warp_partition

LEVEL = 3
F64 = torch.float64


@pytest.fixture(scope="module")
def base():
    mesh = SphereMesh.icosahedral(LEVEL)
    ops = ManifoldOperators(mesh, dtype=F64, poisson=False)
    return mesh, ops, (ops.mass / ops.mass.sum())


def test_density_is_normalised_and_capped(base):
    _, _, w = base
    s = torch.randn(4, len(w), generator=torch.Generator().manual_seed(0), dtype=F64)
    rho = density(s, w, ratio=2.4)
    assert torch.allclose((rho * w).sum(-1), torch.ones(4, dtype=F64), atol=1e-12)
    assert float((rho.max(-1).values / rho.min(-1).values).max()) <= 2.4 * (1 + 1e-6)
    free = density(0.1 * s, w)
    assert torch.allclose(torch.log(free) - torch.log(free).mean(-1, keepdim=True),
                          0.1 * (s - s.mean(-1, keepdim=True)), atol=1e-12)   # no cap: the log-density is kept


def test_cube_root_density_minimises_the_functional(base):
    mesh, _, w = base
    lat = torch.as_tensor(mesh.lat, dtype=F64)
    f = (1.0 + 5.0 * torch.sin(2 * lat) ** 2)[None]
    uniform = equidistribution(f, torch.ones_like(f), w)
    best = density(torch.log(f) / 3, w)
    e_best = equidistribution(f, best, w)
    assert float(uniform) == pytest.approx(1.0, abs=1e-12)
    assert float(e_best) == pytest.approx(float(((f ** (1 / 3) * w).sum() ** 3) / (f * w).sum()), rel=1e-10)   # ⟨f^⅓⟩³/⟨f⟩
    g = torch.Generator().manual_seed(1)
    for _ in range(5):   # any other normalised density is worse
        other = density(torch.log(f) / 3 + 0.2 * torch.randn(f.shape, generator=g, dtype=F64), w)
        assert float(equidistribution(f, other, w)) > float(e_best)


def test_lowpass_keeps_the_mean(base):
    _, ops, w = base
    fwd, inv, deg = eigenbasis(ops)
    x = torch.randn(3, len(w), generator=torch.Generator().manual_seed(2), dtype=F64)
    y = lowpass(x, fwd, inv, deg, 4.0)
    assert torch.allclose((y * w).sum(-1), (x * w).sum(-1), atol=1e-10)
    assert float(y.std()) < 0.5 * float(x.std())


def test_operator_starts_at_the_base_density_and_does_not_depend_on_the_partition(base):
    mesh, ops, w = base
    xyz = np.asarray(mesh.xyz, dtype=np.float64) / mesh.radius
    net = MonitorOperator(n_in=3, width=8, depth=2, n_max=5, scale=4.0, span=1.0).double()
    fwd, inv, deg = eigenbasis(ops, 5)
    coef = torch.randn(3, 16, generator=torch.Generator().manual_seed(3), dtype=F64)   # three smooth input functions

    def fields(x):
        return (torch.as_tensor(real_sph_harm(x, 3)) @ coef.T).T[None]                  # [1, 3, V]

    assert float(net(fields(xyz), fwd, inv, deg.long()).abs().max()) == 0.0             # zero departure before training
    torch.manual_seed(4)
    torch.nn.init.normal_(net.proj[-1].weight, std=0.5)
    out0 = net(fields(xyz), fwd, inv, deg.long())[0]
    # the same functions and the same weights on a different partition of the sphere
    lat = np.arcsin(xyz[:, 2])
    rho = SmoothDensity.fit(xyz, 1.0 + np.sin(2 * lat) ** 2, np.asarray(mesh.mass, dtype=np.float64), power=1.0, lmax=4)
    x1, f1 = warp_partition(TabulatedDensity(rho, samples=40_000), level=LEVEL, iters=1500)
    mesh1 = SphereMesh.from_simplicial(x1, f1, mesh.radius)
    ops1 = ManifoldOperators(mesh1, dtype=F64, poisson=False)
    fwd1, inv1, deg1 = eigenbasis(ops1, 5)
    out1 = net(fields(x1), fwd1, inv1, deg1.long())[0]
    # compare as functions: their low harmonics (area-weighted projections on each partition)
    w1 = ops1.mass / ops1.mass.sum()
    c0 = (torch.as_tensor(real_sph_harm(xyz, 4)) * (out0 * w)[:, None]).sum(0)
    c1 = (torch.as_tensor(real_sph_harm(x1, 4)) * (out1 * w1)[:, None]).sum(0)
    assert float(out0.abs().max()) > 1e-3
    assert float((c0 - c1).norm() / c0.norm()) < 0.1, float((c0 - c1).norm() / c0.norm())
