"""The PH creation map of the Π random force (design.md §65.12)."""
import math

import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.creation_map import CreationMap, hat_weights
from ncore.stochastic.pifield import PiField

F64 = torch.float64
N_MAX = 6
BANDS = [[3, 4], [5, 6]]


@pytest.fixture(scope="module")
def setup():
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    core = SigmaPrimitiveEquations(ops, torch.zeros(ops.mass.shape[0], dtype=F64))
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]
    P = 2 * L + 1
    g = torch.Generator().manual_seed(0)
    A = torch.randn(N_MAX + 1, P, P, generator=g, dtype=F64)
    tb = {"n_max": N_MAX, "xbar": torch.zeros(3, P, V, dtype=F64), "src": torch.zeros(3, P, V, dtype=F64),
          "B": 0.05 * torch.randn(N_MAX + 1, P, P, generator=g, dtype=F64),
          "Q": A @ A.transpose(1, 2) / P + 0.1 * torch.eye(P, dtype=F64),
          "sx": torch.ones(P, dtype=F64), "sd": torch.ones(P, dtype=F64)}
    pi = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0)
    y = torch.randn(3, P, V, generator=g, dtype=F64)
    y = (y @ pi.fwd) @ pi.inv  # a random force inside the law's modes
    return core, tb, pi, y


def test_hats_are_a_partition_of_unity():
    x = torch.linspace(-5, 95, 201, dtype=F64)
    w = hat_weights(x, [0, 30, 60, 90])
    assert torch.allclose(w.sum(0), torch.ones_like(x))
    assert (w >= 0).all()
    assert torch.allclose(w[:, 100], torch.tensor([0, 1 - 15 / 30, 15 / 30, 0], dtype=F64))  # x = 45


def test_gain_one_is_the_identity(setup):
    core, tb, pi, y = setup
    cm = CreationMap(core, pi, {"bands": BANDS, "gain": 1.0})
    assert torch.allclose(cm.apply(y, [10, 100, 200]), y, atol=1e-12)


def test_uniform_gain_scales_only_its_bands_and_fields(setup):
    core, tb, pi, y = setup
    cm = CreationMap(core, pi, {"bands": BANDS, "fields": ["temp"], "gain": 2.0})
    out = cm.apply(y, 100)
    c, c0 = out @ pi.fwd, y @ pi.fwd
    inb = (pi.deg >= 3) & (pi.deg <= 6)
    T = pi.rows["temp"]
    assert torch.allclose(c[:, T][..., inb], 2 * c0[:, T][..., inb], atol=1e-10)
    assert torch.allclose(c[:, T][..., ~inb], c0[:, T][..., ~inb], atol=1e-10)
    for f in ("zeta", "lnps"):
        assert torch.allclose(out[:, pi.rows[f]], y[:, pi.rows[f]], atol=1e-12)


def test_amplitude_follows_latitude_and_season(setup):
    core, tb, pi, y = setup
    th = torch.zeros(2, 2, 4, 2, dtype=F64)
    th[:, :, 2, 1] = math.log(3.0)  # 60° in winter only
    cm = CreationMap(core, pi, {"bands": BANDS, "theta": th.tolist()})
    lat = torch.rad2deg(torch.asin(core.ops.unit_xyz[:, 2]))
    a_jan = cm.amplitude([14], 1)[0, 0, 0]  # 14 January: winter in the north
    north, south = (lat - 60).abs() < 3, (lat + 60).abs() < 3
    assert a_jan[north].mean() > 2.5 and (a_jan[south] - 1).abs().max() < 0.2
    a_jul = cm.amplitude([196], 1)[0, 0, 0]
    assert a_jul[south].mean() > 2.5 and (a_jul[north] - 1).abs().max() < 0.2
    eq = lat.abs() < 5
    assert torch.allclose(a_jan[eq], torch.ones_like(a_jan[eq]))


def test_forcing_uses_the_map_and_members_share_the_day(setup):
    core, tb, pi, y = setup
    pi2 = PiField(core, tb, noise=1.0, evolution="flow", ledger_every=0, members=2,
                  creation_map={"bands": BANDS, "fields": ["temp"], "gain": 0.0})
    pi2.generator = torch.Generator().manual_seed(5)
    L, V = len(core.sigma), core.ops.mass.shape[0]
    z = torch.zeros(4, L, V, dtype=F64)
    s = SigmaState(z, z.clone(), core.t_ref[:, None].expand(4, L, V).clone(), z.clone(),
                   torch.full((4, V), float(np.log(1e5)), dtype=F64))
    f = pi2.forcing(core, s, torch.tensor([10, 10, 200, 200]), 86400.0, 16)
    c = f.rand @ pi2.fwd
    inb = (pi2.deg >= 3) & (pi2.deg <= 6)
    assert c[:, pi2.rows["temp"]][..., inb].abs().max() < 1e-12  # gain 0: no temperature creation there
    assert c[:, pi2.rows["temp"]][..., (pi2.deg > 0) & ~inb].abs().max() > 0
    assert c[:, pi2.rows["zeta"]][..., inb].abs().max() > 0


def test_state_cover_reads_pressure_levels_and_moves_with_the_state(setup):
    core, tb, pi, y = setup
    L, V = len(core.sigma), core.ops.mass.shape[0]
    cm = CreationMap(core, pi, {"bands": BANDS, "cover": "state", "ro_nodes": [-0.2, 0.0, 0.2],
                                "stab_nodes": [-3.0, 8.0, 18.0], "gain": 1.0, "env_n": N_MAX})
    # a field linear in ln p is read exactly at 500 hPa (inside the column)
    lnps = torch.full((2, V), math.log(1.0e5), dtype=F64)
    lp = torch.log(core.sigma.double())[None, :, None] + lnps[:, None]
    x = 3.0 * lp + 1.0
    assert torch.allclose(cm._at_pressure(x, lnps, 5.0e4), torch.full((2, V), 3.0 * math.log(5.0e4) + 1.0, dtype=F64))
    rest = torch.zeros(2, pi.P, V, dtype=F64)
    rest[:, pi.rows["lnps"]], rest[:, pi.rows["temp"]] = math.log(1.0e5), 250.0
    assert torch.allclose(cm.apply(y[:2], 100, state=rest), y[:2], atol=1e-12)
    # gain 3 at the cyclonic node only: the amplitude follows the sign of the 500 hPa vorticity of the state
    g = torch.ones(2, 2, 4, 3, 3, dtype=F64)
    g[:, :, :, 2, :] = 3.0
    cm2 = CreationMap(core, pi, {"bands": BANDS, "cover": "state", "gains": g.tolist(), "env_n": N_MAX})
    sinlat = core.ops.unit_xyz[:, 2]
    st = torch.zeros(2, pi.P, V, dtype=F64)
    st[:, pi.rows["lnps"]] = math.log(1.0e5)
    st[:, pi.rows["temp"]] = 250.0
    st[0, pi.rows["zeta"]] = 2e-4 * sinlat  # cyclonic everywhere (Ro ≈ +1.4 at the poles)
    st[1, pi.rows["zeta"]] = -2e-4 * sinlat  # anticyclonic
    a = cm2.amplitude(100, 2, st)
    pole = sinlat.abs() > 0.9
    assert a[0, 0, 0, pole].min() > 2.5 and (a[1, 0, 0, pole] - 1).abs().max() < 1e-6


def test_stimulated_creation_is_a_random_fraction_of_the_structures_there(setup):
    core, tb, pi, y = setup
    g = torch.Generator().manual_seed(1)
    xa = (torch.randn(y.shape, generator=g, dtype=F64) @ pi.fwd) @ pi.inv
    base = CreationMap(core, pi, {"bands": BANDS, "fields": ["temp"], "gain": 1.0})
    zero = CreationMap(core, pi, {"bands": BANDS, "fields": ["temp"], "gain": 1.0, "stim_gain": 0.0})
    assert zero.stim is None and torch.allclose(zero.apply(y, 100, anom=xa), y, atol=1e-12)
    cm = CreationMap(core, pi, {"bands": BANDS, "fields": ["temp"], "gain": 1.0, "stim_gain": 0.3})
    with pytest.raises(ValueError):
        cm.apply(y, 100)
    assert torch.allclose(cm.apply(y, 100, anom=torch.zeros_like(xa)), base.apply(y, 100), atol=1e-12)  # nothing there
    d1 = cm.apply(y, 100, anom=xa) - y
    d2 = cm.apply(y, 100, anom=2 * xa) - y
    assert torch.allclose(d2, 2 * d1, atol=1e-8)  # proportional to the structures
    c = d1 @ pi.fwd
    inb = (pi.deg >= 3) & (pi.deg <= 6)
    T = pi.rows["temp"]
    big = c[:, T][..., inb].abs().max()
    assert big > 1e-3
    assert c[:, :, ~inb].abs().max() < 1e-8 * big  # only its bands
    other = torch.ones(c.shape[1], dtype=torch.bool)
    other[T] = False
    assert c[:, other].abs().max() < 1e-8 * big  # only its fields
    # the band part: P_b[0.3 · x_b · ξ_b], ξ_b = the band noise at unit variance
    cy, cx = y @ pi.fwd, xa @ pi.fwd
    want = torch.zeros_like(y)
    for lo, hi in BANDS:
        m = ((pi.deg >= lo) & (pi.deg <= hi)).to(F64)
        yb, xb = (cy * m) @ pi.inv, (cx * m) @ pi.inv
        xi = yb / yb.pow(2).mean(-1, keepdim=True).sqrt()
        add = torch.zeros_like(y)
        add[:, T] = 0.3 * xb[:, T] * xi[:, T]
        want = want + (add @ pi.fwd * m) @ pi.inv
    assert torch.allclose(d1, want, atol=1e-8)
    assert "stim" in cm.export()


def test_displacement_moves_structures_and_keeps_their_topology(setup):
    from ncore.manifold.persistence import diagram
    core, tb, pi, y = setup
    ops = core.ops
    g = torch.Generator().manual_seed(2)
    xa = (torch.randn(y.shape, generator=g, dtype=F64) @ pi.fwd) @ pi.inv
    spec = {"bands": BANDS, "fields": ["temp"], "gain": 1.0}
    base = CreationMap(core, pi, spec)
    still = CreationMap(core, pi, {**spec, "move": {"km": 0.0, "src": [1, 6]}})
    assert torch.allclose(still.apply(y, 100, anom=xa), base.apply(y, 100), atol=1e-12)
    cm = CreationMap(core, pi, {**spec, "move": {"km": 200.0, "src": [1, 6]}})
    with pytest.raises(ValueError):
        cm.apply(y, 100)
    d1 = cm.apply(y, 100, anom=xa) - base.apply(y, 100)
    d2 = cm.apply(y, 100, anom=2 * xa) - base.apply(y, 100)
    assert torch.allclose(d2, 2 * d1, atol=1e-8 * d1.abs().max())  # proportional to the structures
    c = d1 @ pi.fwd
    inb = (pi.deg >= 3) & (pi.deg <= 6)
    T = pi.rows["temp"]
    big = c[:, T][..., inb].abs().max()
    assert big > 0
    assert c[:, :, ~inb].abs().max() < 1e-8 * big
    other = torch.ones(c.shape[1], dtype=torch.bool)
    other[T] = False
    assert c[:, other].abs().max() < 1e-8 * big
    # the stream is normalised: area-mean |∇ψ̂|² = 1 on the unit sphere
    psi = cm.displacement_stream(y)
    m = ops.mass
    assert torch.allclose((ops.grad_dot(psi, psi) * m).sum(-1) / m.sum(), torch.ones(3, dtype=F64), atol=1e-8)
    # −D·∇f by a solid rotation about the axis: f(λ + α) − f(λ) for f = cos φ cos λ, ψ̂ = z/√(2/3) (westward)
    xyz = ops.unit_xyz.double()
    a = 6.371e6
    D = 50.0  # km per day, rms over the sphere
    psi_r = a * xyz[:, 2] / math.sqrt(2 / 3)  # SI operators: area-mean |∇ψ|² = 1
    inc = -D * 1e3 * ops.jacobian(psi_r, xyz[:, 0])
    alpha = D * 1e3 / a / math.sqrt(2 / 3)  # radians of rotation for this rms displacement
    want = -alpha * xyz[:, 1]  # cos φ cos(λ + α) − cos φ cos λ ≈ −α cos φ sin λ
    assert torch.allclose(inc, want, atol=0.05 * want.abs().max())
    # topology: moving the band field changes its persistence diagram far less than an additive perturbation of
    # the same size (W₂² of the diagrams, lows and highs; on this coarse mesh 8–20×, finer meshes more)
    from ncore.manifold.persistence import diagram_matching
    E = np.asarray(SphereMesh.icosahedral(3).edges)
    f = ((xa[0, T.start + 3] @ pi.fwd) * inb.to(F64)) @ pi.inv
    mv = -1e3 * ops.jacobian(psi[0], f)
    noise = ((torch.randn(f.shape, generator=g, dtype=F64) @ pi.fwd) * inb.to(F64)) @ pi.inv
    noise = noise * mv.norm() / noise.norm()

    def dgm(h):
        out = []
        for sg in (1.0, -1.0):
            Dg, _ = diagram(h, E, sg)
            Dg = Dg.numpy()
            out.append(Dg[np.isfinite(Dg).all(1)])
        return out

    def w2(h1, h2):
        return sum(diagram_matching(a, b)[-1] for a, b in zip(dgm(h1), dgm(h2)))

    eps = 0.03 * float(f.abs().max() / mv.abs().max())
    assert w2(f, f + eps * mv) < 0.2 * w2(f, f + eps * noise)


def test_coherent_creation_scales_the_structures_with_one_smooth_pattern(setup):
    core, tb, pi, y = setup
    g = torch.Generator().manual_seed(2)
    xa = (torch.randn(y.shape, generator=g, dtype=F64) @ pi.fwd) @ pi.inv
    spec = {"bands": BANDS, "fields": ["zeta", "temp"], "gain": 1.0}
    cm = CreationMap(core, pi, {**spec, "coherent": {"s": [0.4, 0.0], "src": [1, 2]}})
    with pytest.raises(ValueError):
        cm.apply(y, 100)
    assert torch.allclose(cm.apply(y, 100, anom=torch.zeros_like(xa)), y, atol=1e-10)  # nothing there, nothing made
    d = cm.apply(y, 100, anom=xa) - y
    pat = ((y[:, pi.rows["zeta"]].mean(1) @ pi.fwd) * ((pi.deg >= 1) & (pi.deg <= 2)).to(F64)) @ pi.inv
    pat = pat / pat.pow(2).mean(-1, keepdim=True).sqrt()
    m = ((pi.deg >= BANDS[0][0]) & (pi.deg <= BANDS[0][1])).to(F64)
    want = 0.4 * (((xa @ pi.fwd * m) @ pi.inv * pat[:, None]) @ pi.fwd * m) @ pi.inv
    for f in ("zeta", "temp"):
        assert torch.allclose(d[:, pi.rows[f]], want[:, pi.rows[f]], atol=1e-8)
    assert d[:, pi.rows["lnps"]].abs().max() < 1e-8 * d.abs().max()
    assert cm.export()["coherent"] == {"s": [0.4, 0.0], "src": [1, 2]}
