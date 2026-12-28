"""The implicit step and the balance of the dual core without dense matrices (design.md §65.75)."""

import numpy as np
import pytest
import torch

from ncore.dynamics.helmholtz import Chebyshev, iterations
from ncore.dynamics.sigma_dual import SigmaDualCore, SigmaDualState
from ncore.manifold import ManifoldOperators, SphereMesh

OPT = {"hyperdiffusion_tau_s": 3 * 3600.0, "scalar_order": 4, "pv_order": 4}


@pytest.fixture(scope="module")
def cores():
    mesh = SphereMesh.icosahedral(3)
    z = torch.as_tensor((mesh.xyz[:, 2] / mesh.radius) ** 2 * 2000.0, dtype=torch.float32)
    dense = SigmaDualCore(ManifoldOperators(mesh), z, **OPT)
    light = SigmaDualCore(ManifoldOperators(mesh, dense=False, poisson=False), z, **OPT)
    return dense, light


def a_state(core, B=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(core.ops.mesh.xyz / core.ops.mesh.radius, dtype=torch.float32)
    L = len(core.sigma)
    lat = torch.asin(x[:, 2])
    smooth = lambda k: torch.sin(k * x[:, 0] + 0.3 * k) * torch.cos(k * x[:, 1])  # noqa: E731
    temp = core.t_ref[:, None] + 20 * (torch.cos(lat) ** 2 - 0.5) + 3 * smooth(3.0)
    u = core.SKEW(core.C2V(-2.0e8 * x[:, 2] + 3e6 * smooth(4.0)))
    u = u[None].expand(L, -1) * torch.linspace(1.3, 0.3, L)[:, None]
    lnps = np.log(1e5) - core.orography / 8e4 + 0.004 * smooth(2.0)
    s = SigmaDualState(u.expand(B, -1, -1).clone(), temp.expand(B, -1, -1).clone(), torch.full((B, L, len(x)), 1e-3), lnps.expand(B, -1).clone())
    s.u += 0.5 * torch.randn(s.u.shape, generator=g)
    return s


def test_the_count_follows_the_bound():
    for a in (0.01, 1.0, 3.0, 100.0):
        k = iterations(a, 1e-6)
        T = lambda k: np.cosh(k * np.arccosh(1 + 2 / a))  # noqa: E731
        assert T(k) >= 1e6 > T(k - 1)
    assert iterations(0.0, 1e-6) == 0


def test_chebyshev_solves_every_mode_to_its_tolerance():
    n = 200  # a ring: −Δ has the eigenvalues 4 sin²(πk/n) ≤ 4
    lap = lambda x: torch.roll(x, 1, -1) + torch.roll(x, -1, -1) - 2 * x  # noqa: E731
    c2 = [9.0, 2.0, 0.3, 1e-3, 0.0]
    solve = Chebyshev(lap, c2, 4.0)
    b = torch.randn(3, 5, n, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    x = solve(b, 1.5, tol=1e-9)
    back = x - 1.5**2 * torch.tensor(c2, dtype=torch.float64)[:, None] * lap(x)
    assert float((back - b).abs().max() / b.abs().max()) < 1e-7
    assert torch.equal(x[:, 4], b[:, 4])  # a mode that does not move is handed back
    with pytest.raises(ValueError):
        Chebyshev(lap, c2[::-1], 4.0)


def test_the_core_without_dense_matrices_is_the_same_core(cores):
    dense, light = cores
    assert light.helmholtz is not None and not hasattr(light, "hm_fwd") and light.ops.K_dense is None
    assert light.lambda_cells == pytest.approx(dense.lambda_cells, rel=1e-4) and light.nu == pytest.approx(dense.nu, rel=1e-4)
    assert all(a >= b for a, b in zip(light.vm_c2.tolist(), light.vm_c2.tolist()[1:]))
    s = a_state(dense)
    a, b = dense.implicit_inverse(s, 1800.0), light.implicit_inverse(s, 1800.0)
    moved = lambda k: (getattr(a, k) - getattr(s, k)).abs().max()  # noqa: E731
    for k in ("u", "temp", "lnps"):
        assert float((getattr(a, k) - getattr(b, k)).abs().max()) < 2e-3 * float(moved(k)), k


def test_a_day_of_both_forms(cores):
    dense, light = cores
    s = a_state(dense)
    s0 = dense.nnmi(s)
    a, b = dense.integrate(s0, 86400.0, 32), light.integrate(s0, 86400.0, 32)
    for k in ("u", "temp", "lnps"):
        x, y, z = getattr(a, k), getattr(b, k), getattr(s0, k)
        assert float((x - y).std()) < 1e-2 * float((x - z).std()), k
    m = light.total_mass(b) / light.total_mass(s0) - 1
    assert float(m.abs().max()) < 1e-6


def test_the_balance_without_eigenmodes(cores):
    """One round is Machenhauer's with the smooth weight γ²c²μ/(1 + γ²c²μ), written out here in the eigenmodes, and
    three calm the fast gravity waves as the sharp cut-off does, with the vorticity untouched."""
    from ncore.dynamics.initialization import _adiabatic, fast_mode_mask

    dense, light = cores
    s = a_state(dense)

    def rates(x):
        with _adiabatic(dense):
            F = dense.tendency(x)
        modes = lambda y: dense._vmat(dense.vm_Einv, y) @ dense.hm_fwd  # noqa: E731
        return modes(dense.DIV(F.u)), modes(dense.linear_geopotential(F.temp, F.lnps))

    fast = fast_mode_mask(dense, 6.0)
    c2, mu = dense.vm_c2[:, None], dense.hm_mu[None, :]
    restless = lambda x: float(sum(torch.where(fast, r**2 / e, 0.0).sum() for r, e in zip(rates(x), (mu, c2))).sqrt())  # noqa: E731
    gamma = 6 * 3600 / (2 * np.pi)
    weigh = torch.where(c2 > 1e-8 * c2.max(), gamma**2 / (1 + gamma**2 * c2 * mu), 0.0)
    d, g = rates(s)
    back = lambda y: dense._vmat(dense.vm_E, (weigh * y) @ dense.hm_inv)  # noqa: E731
    one = light.nnmi(s, n_iter=1)
    by_modes = {"u": s.u + dense.GRAD(-back(g)), "temp": s.temp + dense._vmat(dense.A_lin, back(d)),
                "lnps": s.lnps + (back(d) * dense.b_lin[:, None]).sum(-2)}
    for k, v in by_modes.items():
        assert float((getattr(one, k) - v).std()) < 5e-3 * float((v - getattr(s, k)).std()), k
    smooth = light.nnmi(s)
    before, sharp, after = restless(s), restless(dense.nnmi(s)), restless(smooth)
    assert after < 0.3 * before and sharp < 0.3 * before
    z = dense.CURL(s.u)
    assert float((dense.CURL(smooth.u) - z).abs().max()) < 1e-3 * float(z.abs().max())
