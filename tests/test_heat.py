"""Heat field (design.md §23): the eddies' diabatic heating −ε V* moves heat between rising and sinking air without
changing the heat content of any latitude ring and layer, and vanishes without vertical motion or with ε = 0."""

import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.physics.heat import HeatField

F64 = torch.float64


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    lat, lon = torch.tensor(mesh.lat, dtype=F64), torch.tensor(mesh.lon, dtype=F64)
    oro = 9.81 * 1500 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.1)
    core = SigmaPrimitiveEquations(ops, oro)
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]
    g = torch.Generator().manual_seed(5)

    def smooth():
        x = ops.inverse_laplacian(ops.inverse_laplacian(torch.randn(2, L, V, generator=g, dtype=F64)))
        return x / x.std()

    zeta = 3e-5 * torch.sin(2 * lat)[None, None] + 1e-5 * smooth()
    div = 3e-6 * smooth()
    temp = core.t_ref[:, None] + 15 * torch.cos(lat)[None, None] + 2 * smooth()
    lnps = (np.log(1e5) - oro / (R_DRY * 280.0))[None].expand(2, V).clone()
    s = SigmaState(zeta, div, temp, torch.zeros_like(temp), lnps)
    land = (torch.cos(3 * lon) > 0.3).to(F64)
    return mesh, core, s, land


def tables(value=None, seed=0):
    rng = np.random.default_rng(seed)
    edges = np.linspace(-90, 90, 17)
    p = np.array([200, 300, 500, 700, 850, 925], float)
    shape = (16, len(p), 2)
    up = np.full(shape, value) if value is not None else rng.uniform(0.2, 0.9, shape)
    dn = np.full(shape, value) if value is not None else rng.uniform(0.0, 0.4, shape)
    return {"lat_edges": edges, "p_hpa": p, "eps_up": up, "eps_dn": dn}


def test_zero_table_leaves_the_state(setup):
    mesh, core, s, land = setup
    hf = HeatField(core, mesh.lat, land, tables(0.0))
    s1 = hf(core, s, 600.0)
    assert torch.equal(s1.temp, s.temp)


def test_heating_keeps_the_heat_of_every_ring_and_layer(setup):
    mesh, core, s, land = setup
    hf = HeatField(core, mesh.lat, land, tables())
    H = hf.heating(core, s)
    assert H.abs().max() > 0
    w = (core.ops.mass * torch.exp(s.lnps)).unsqueeze(-2)
    ring_sum = torch.zeros(2, H.shape[1], hf.n_rings, dtype=F64).scatter_add_(
        2, hf.ring.expand(2, H.shape[1], -1), (H * w).double())
    scale = torch.zeros_like(ring_sum).scatter_add_(2, hf.ring.expand(2, H.shape[1], -1), (H.abs() * w).double())
    assert (ring_sum.abs() <= 1e-6 * scale + 1e-9 * scale.max()).all()


def test_rising_air_is_warmed_and_sinking_air_cooled(setup):
    mesh, core, s, land = setup
    hf = HeatField(core, mesh.lat, land, tables(0.5))
    V, omega_p = hf.vertical_warming(core, s)
    w = (core.ops.mass * torch.exp(s.lnps)).unsqueeze(-2)
    Vs = V - hf.zonal_mean(V, w)
    H = hf.heating(core, s)
    # with one ε everywhere the heating is −ε V* exactly (its zonal mean is already zero), below the stratospheric
    # taper of the table
    k = ((hf.eps_up - 0.5).abs().amax(-1) < 1e-6) & ((hf.eps_dn - 0.5).abs().amax(-1) < 1e-6)
    assert k.sum() >= len(core.sigma) // 2
    assert torch.allclose(H[:, k], -0.5 * Vs[:, k], atol=1e-6 * Vs.abs().max().item())
    # clearly rising and cooled (a V* at round-off level can take either sign through the zonal-mean removal)
    up = (omega_p < 0) & (Vs < -1e-5 * Vs.abs().max())
    assert (H[:, k][up[:, k]] > 0).all()


def test_heating_vanishes_without_vertical_motion(setup):
    mesh, core, s, land = setup
    flat = SigmaPrimitiveEquations(core.ops, torch.zeros_like(core.orography))
    flat.flux_continuity = flat.exact_harmonic = True
    s0 = SigmaState(s.zeta, torch.zeros_like(s.div), s.temp, s.q, torch.full_like(s.lnps, np.log(1e5)))
    hf = HeatField(flat, mesh.lat, land, tables())
    assert hf.heating(flat, s0).abs().max() < 1e-12


def test_commutator_closure_keeps_heat_and_its_transport_keeps_variance(setup):
    """C(T) = J(ψ*, T) + ∇·(K∇T): ∫C dA = 0; the commutator part keeps ∫T² and the mixing part lowers it."""
    from ncore.physics.commutator import CommutatorOperator, closure_basis, features
    mesh, core, s, land = setup
    torch.manual_seed(0)
    net = CommutatorOperator(width=8, depth=2, n_max=6).double()
    for p in net.proj[-1].parameters():
        torch.nn.init.normal_(p, std=0.5)
    fwd, inv, deg = closure_basis(core, 6)
    lat = torch.tensor(mesh.lat, dtype=F64)
    f = features(core, s, lat.float()).double()
    out = net(f, fwd.double(), inv.double(), deg).reshape(2, len(core.sigma), 2, -1)
    psi = core.ops.inverse_laplacian(1e-6 * out[:, :, 0])
    K = 2e5 * torch.nn.functional.softplus(out[:, :, 1] - 4.0)
    T = s.temp
    jt, mx = core.ops.jacobian(psi, T), core.ops.div_flux(K, T)
    m = core.ops.mass
    scale = ((jt.abs() + mx.abs()) * m).sum(-1)
    assert (((jt + mx) * m).sum(-1).abs() <= 1e-10 * scale).all()
    Tc = T - (T * m).sum(-1, keepdim=True) / m.sum()
    assert ((Tc * jt * m).sum(-1).abs() <= 1e-8 * (Tc.abs() * jt.abs() * m).sum(-1)).all()
    assert ((Tc * mx * m).sum(-1) <= 0).all()
    assert (K >= 0).all()


def test_vertical_exchange_keeps_every_column_heat(setup):
    """The vertical wind–heat exchange −ΔF/Δσ (F = 0 at the top and the ground) keeps Σ_k Δσ_k C_k = 0 per column."""
    from ncore.physics.commutator import CommutatorOperator, closure_basis, closure_tendency, features
    mesh, core, s, land = setup
    torch.manual_seed(1)
    net = CommutatorOperator(width=8, depth=1, n_max=6, vertical=True).double()
    for p in net.proj[-1].parameters():
        torch.nn.init.normal_(p, std=0.5)
    lat = torch.tensor(mesh.lat, dtype=torch.float32)
    f = features(core, s, lat)
    norm = {"mean": f.mean((0, 2)), "std": f.std((0, 2)).clamp_min(1e-12)}
    fwd, inv, deg = closure_basis(core, 6)

    class Net(torch.nn.Module):  # the operator in float64 on float32 features
        def forward(self, x, a, b, c):
            return net(x.double(), a.double(), b.double(), c)

    C = closure_tendency(Net(), core, s, (fwd, inv, deg), lat, norm)
    col = (C * core.dsigma[None, :, None]).sum(1)  # Σ_k Δσ_k C_k, the horizontal parts integrate to zero over the sphere
    m = core.ops.mass
    assert ((col * m).sum(-1).abs() <= 1e-10 * ((C.abs() * core.dsigma[None, :, None]).sum(1) * m).sum(-1)).all()
    # the vertical part alone: rebuild it with the horizontal outputs switched off
    with torch.no_grad():
        net.proj[-1].weight[:2] = 0
        net.proj[-1].bias[:2] = -50.0
    Cv = closure_tendency(Net(), core, s, (fwd, inv, deg), lat, norm)
    colv = (Cv * core.dsigma[None, :, None]).sum(1)
    assert colv.abs().max() <= 1e-10 * Cv.abs().max()


def test_commutator_carries_vapour_with_the_same_eddy_flow(setup):
    """carry_q (§25): J(ψ*, q) + ∇·(K∇q) with the T closure's own ψ* and K keeps ∫q on every layer and leaves C(T)
    unchanged, so c_p C(T) + L C(q) is the transport of the moist enthalpy by one eddy flow."""
    from ncore.physics.commutator import CommutatorOperator, closure_basis, closure_tendency
    mesh, core, s, land = setup
    torch.manual_seed(1)
    net = CommutatorOperator(width=8, depth=1, n_max=6, vertical=True)
    for p in net.proj[-1].parameters():
        torch.nn.init.normal_(p, std=0.5)
    basis = closure_basis(core, 6)
    lat = torch.tensor(mesh.lat, dtype=F64)
    s = type(s)(s.zeta, s.div, s.temp, 1e-3 * (1 + 0.5 * torch.cos(lat))[None, None].expand_as(s.temp).clone()
                + 1e-4 * torch.sin(3 * lat)[None, None], s.lnps)
    tT = closure_tendency(net, core, s, basis, lat.float(), None)
    tT2, tq = closure_tendency(net, core, s, basis, lat.float(), None, carry_q=True)
    assert torch.equal(tT, tT2)
    m = core.ops.mass
    assert tq.abs().max() > 0
    assert ((tq * m).sum(-1).abs() <= 1e-10 * (tq.abs() * m).sum(-1)).all()
