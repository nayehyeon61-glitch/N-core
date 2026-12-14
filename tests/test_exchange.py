"""Itô energy exchange with a sub-grid reservoir (design.md §21): the loss is the first variation of the core's own
quadratic forms, the kick is an exact band-limited 2-form, its quadratic variation is the generation, the cross term
is a martingale, and flow + reservoir keep their energy along every path."""

import numpy as np
import pytest
import torch

from ncore.dynamics.primitive import R_DRY
from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.exchange import ItoEnergyExchange

DT = 1800.0
F64 = torch.float64


@pytest.fixture(scope="module")
def setup():
    """Structure-preserving σ core in float64 on a level-3 mesh: a jet, smooth eddies, a 2 km mountain."""
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    lat, lon = torch.tensor(mesh.lat, dtype=F64), torch.tensor(mesh.lon, dtype=F64)
    oro = 9.81 * 2000 * torch.exp(-((lat - 0.6) ** 2 + (lon - 1.5) ** 2) / 0.1)
    core = SigmaPrimitiveEquations(ops, oro)
    core.flux_continuity = core.exact_harmonic = True
    L, V = len(core.sigma), ops.mass.shape[0]

    def state(batch, seed=3):
        g = torch.Generator().manual_seed(seed)

        def smooth():
            x = ops.inverse_laplacian(ops.inverse_laplacian(torch.randn(1, L, V, generator=g, dtype=F64)))
            return (x / x.std()).expand(batch, L, V)

        zeta = 3e-5 * torch.sin(2 * lat)[None, None] + 1e-5 * smooth()
        temp = core.t_ref[:, None] + 15 * torch.cos(lat)[None, None] + 2 * smooth()
        z = torch.zeros(batch, L, V, dtype=F64)
        return SigmaState(zeta.clone(), z, temp.clone(), z.clone(),
                          (np.log(1e5) - oro / (R_DRY * 280.0))[None].expand(batch, V).clone())

    return mesh, ops, core, state


def _degree(core, mesh):
    return torch.round((-1 + torch.sqrt(1 + 4 * core.hm_mu * mesh.radius**2)) / 2)


def test_feed_is_the_first_variation_of_the_cores_energies(setup):
    """ε_K and ε_A are what the ∇⁴ terms take from K and from Lorenz's quadratic A: for a quadratic form the central
    difference along the forcing is exact, so ∫ε dm = −[E(x + hf) − E(x − hf)]/2h to round-off."""
    mesh, ops, core, state = setup
    s = state(1)
    ex = ItoEnergyExchange(core, band=(3, 10))
    eps_k, eps_a = ex.dissipation(core, s)
    assert eps_k.min() >= 0 and eps_a.min() >= 0
    dm = ex._dm(core, s)
    f_zeta, f_div, f_temp = core.hyper_forcing(s)
    h = 3600.0

    def kinetic(sign):
        x = SigmaState(s.zeta + sign * h * f_zeta, s.div + sign * h * f_div, s.temp, s.q, s.lnps)
        return (dm * core.ops.kinetic_energy(*core.streamfunctions(x))).sum(-1)

    def available(sign):
        x = SigmaState(s.zeta, s.div, s.temp + sign * h * f_temp, s.q, s.lnps)
        return (dm * ex.available_energy(core, x)).sum(-1)

    loss_k = -(kinetic(1) - kinetic(-1)) / (2 * h)  # [1, L] W per layer
    loss_a = -(available(1) - available(-1)) / (2 * h)
    assert (loss_k > 0).all()
    assert torch.allclose((dm * eps_k).sum(-1), loss_k, rtol=1e-7)  # polarisation with δψ ≪ ψ: ~1e-8 round-off
    # T_bal couples the layers over the mountain: a layer whose A the diffusion raises books nothing
    fed, pos = (dm * eps_a).sum(-1), loss_a > 0
    assert pos.sum() >= pos.numel() - 2
    assert torch.allclose(fed[pos], loss_a[pos], rtol=1e-9) and (fed[~pos] == 0).all()
    # over the 2 km mountain the loss of A is the geometry of the σ layer, not a cascade: it is not booked
    plain = ItoEnergyExchange(core, band=(3, 10), init="zero", spread_km=0.0, terrain_km=0.0)
    masked = ItoEnergyExchange(core, band=(3, 10), init="zero", spread_km=0.0)
    for e in (plain, masked):
        e.feed(core, s, DT)
    top = int(core.orography.argmax())
    assert torch.allclose(plain.book["fed_ape"], (dm * eps_a).sum((-1, -2)) * DT, rtol=1e-12)
    assert (masked.book["fed_ape"] < plain.book["fed_ape"]).all() and (masked.book["fed_ape"] > 0).all()
    assert plain.pool[..., top].max() > 0
    assert (masked.pool[..., top] - masked.c_visc * (eps_k * DT * masked._mpa(core, s))[..., top]).abs().max() \
        < 0.03 * plain.pool[..., top].max()
    far = int(core.orography.argmin())
    assert torch.allclose(masked.pool[..., far], plain.pool[..., far], rtol=1e-9)


def test_exchange_closes_the_energy_on_every_path(setup):
    """Flow + reservoir: feed takes the available energy out of the enthalpy, release pays for the realised kick
    (martingale part included); ∫ζ dA and the mass do not change; the ledger adds up."""
    mesh, ops, core, state = setup
    s0 = state(3)
    area = float(ops.mass.sum())
    for coherent in (0.0, 0.5, 1.0):
        ex = ItoEnergyExchange(core, tau_b_h=6.0, band=(3, 10), coherent=coherent, tau_heat_h=48.0)
        ex.generator = torch.Generator().manual_seed(1)
        e0 = core.total_energy(s0)
        s1 = ex.feed(core, s0, DT)
        p1, e1 = ex.energy(), core.total_energy(s1)
        # enthalpy debit = available energy booked, to the round-off of the total energy
        assert ((e0 - e1) - ex.book["fed_ape"]).abs().max() < 1e-14 * e0.max()
        assert (ex.book["fed_ape"] > 1e-10 * e0).all()
        s = s1
        for _ in range(3):
            s = ex.release(core, s, DT)
        p2, e2 = ex.energy(), core.total_energy(s)
        assert ((e2 - e1) + (p2 - p1)).abs().max() < 1e-9 * (e2 - e1).abs().max()
        assert ex.pool.min() >= 0
        assert torch.allclose(core.total_mass(s), core.total_mass(s0), rtol=1e-14)
        dz = s.zeta - s1.zeta
        assert (ops.integrate(dz).abs() / ops.integrate(dz.abs())).max() < 1e-12  # the kick is an exact 2-form
        b = ex.budget(core, s)
        ledger = b["initial"] + b["fed_visc"] + b["fed_ape"] - b["realised"] - b["heat"]
        np.testing.assert_allclose(ledger, b["pool"], rtol=1e-9)
        assert abs(b["realised"]).max() * area > 0


def test_ito_term_is_the_generation_and_the_cross_term_a_martingale(setup):
    """dK = ⟨u, ⋆d(dψ)⟩ + ½|d(dψ)|²: the quadratic variation equals the release on every layer and step (dW·dW =
    Q dt), the cross term has zero mean over the Wiener paths, so E[dK] is the Itô term."""
    mesh, ops, core, state = setup
    B = 256
    s = state(B)
    ex = ItoEnergyExchange(core, tau_b_h=100.0, band=(3, 10), init="zero")
    ex.generator = torch.Generator().manual_seed(5)
    g = torch.Generator().manual_seed(9)
    k = 20 + 30 * torch.rand(1, *s.zeta.shape[1:], generator=g, dtype=F64)  # J/kg, rough in space
    ex.pool, ex.book = (k * ex._mpa(core, s)).clone(), {}
    s1 = ex.release(core, s, DT)
    bk = ex.book
    assert "limited" not in bk
    assert torch.allclose(bk["quadratic"], bk["expected"], rtol=1e-10)
    np.testing.assert_allclose(float(bk["expected"][0]), float((ex._dm(core, s)[0] * k[0]).sum()) * DT / ex.tau_b,
                               rtol=1e-12)
    mart = bk["realised"] - bk["quadratic"]
    assert mart.std() > 0.1 * bk["quadratic"].mean()  # the martingale part is not small on one path …
    assert abs(mart.mean()) < 4 * mart.std() / B**0.5  # … and has zero mean over the paths
    assert abs(bk["realised"].mean() / bk["expected"].mean() - 1) < 4 * mart.std() / B**0.5 / bk["expected"].mean()
    # the kick lies in the band although b = √k is rough
    c = (s1.zeta - s.zeta) @ core.hm_fwd
    n = _degree(core, mesh)
    out = (n < 3) | (n > 10)
    assert (c[..., out] ** 2).sum() < 1e-20 * (c**2).sum()
    # members differ, the same seed reproduces
    assert (s1.zeta[0] - s1.zeta[1]).abs().max() > 0
    ex.generator = torch.Generator().manual_seed(5)
    ex.pool, ex.book = (k * ex._mpa(core, s)).clone(), {}
    assert torch.equal(ex.release(core, s, DT).zeta, s1.zeta)


def test_wiener_pattern_normalisation_and_vertical_coherence(setup):
    mesh, ops, core, state = setup
    ex = ItoEnergyExchange(core, band=(3, 10), vertical_coherence=0.75)
    ex.generator = torch.Generator().manual_seed(2)
    w = ex.pattern(400, 2, DT)
    ke = ops.kinetic_energy(w, torch.zeros_like(w))
    assert abs(float(ops.mean(ke).mean()) / DT - 1) < 0.02  # E[½|∇ΔW|²] = Δt
    r = torch.corrcoef(torch.stack([w[:, 0].flatten(), w[:, 1].flatten()]))[0, 1]
    assert abs(float(r) - 0.75) < 0.03


def test_coherent_release_adds_exactly_the_release(setup):
    """coherent = 1: the same energy without noise, α per layer solves α²K(Pψ) + α·2B(ψ, Pψ) = k Δt/τ_b."""
    mesh, ops, core, state = setup
    s = state(2)
    ex = ItoEnergyExchange(core, tau_b_h=24.0, band=(3, 10), coherent=1.0)
    s1 = ex.feed(core, s, DT)
    a = ex.release(core, s1, DT)
    assert torch.allclose(ex.book["realised"], ex.book["expected"], rtol=1e-9)
    ex.reset()
    b = ex.release(core, ex.feed(core, s, DT), DT)
    assert torch.equal(a.zeta, b.zeta)


def test_reservoir_limits_the_kick_and_stays_nonnegative(setup):
    """A nearly empty reservoir against a strong flow: the kick is scaled so that it takes at most ``max_draw`` of
    the reservoir (Egger's clipping), k ≥ 0, and the energy still closes."""
    mesh, ops, core, state = setup
    s = state(64)
    ex = ItoEnergyExchange(core, tau_b_h=0.5, band=(3, 10), init="zero", max_draw=0.5)
    ex.generator = torch.Generator().manual_seed(7)
    ex.pool, ex.book = torch.full_like(s.zeta, 1e-4), {}
    p0, e0 = ex.energy(), core.total_energy(s)
    s1 = ex.release(core, s, DT)
    p1, e1 = ex.energy(), core.total_energy(s1)
    assert ex.pool.min() >= 0 and (p1 >= 0.5 * p0 * (1 - 1e-9)).all()
    assert ex.book["limited"].sum() > 0
    assert ((e1 - e0) + (p1 - p0)).abs().max() < 1e-14 * e0.max()  # to the round-off of the total energy


def test_integration_with_exchange_keeps_mass_and_ledger(setup):
    mesh, ops, core, state = setup
    s0 = state(2)
    ex = ItoEnergyExchange(core, tau_b_h=48.0, band=(3, 10))
    ex.generator = torch.Generator().manual_seed(0)
    s1 = core.integrate(s0, 6 * DT, 6, exchange=ex)
    assert all(torch.isfinite(x).all() for x in (s1.zeta, s1.div, s1.temp, s1.lnps))
    assert torch.allclose(core.total_mass(s1), core.total_mass(s0), rtol=1e-12)
    assert ex.pool.min() >= 0
    b = ex.budget(core, s1)
    np.testing.assert_allclose(b["initial"] + b["fed_visc"] + b["fed_ape"] - b["realised"], b["pool"], rtol=1e-9)
    assert (b["fed_visc"] > 0).all() and (b["fed_ape"] > 0).all() and "limited_steps" not in b
    np.testing.assert_allclose(b["quadratic"], b["expected"], rtol=1e-9)


def test_reservoir_spreads_on_its_layer_and_keeps_its_energy(setup):
    """κ_e Δk with κ_e = ℓ²/4τ_b: a reservoir that sits in one cell spreads, stays ≥ 0, every layer keeps its
    energy, and after τ_b its rms distance from the cell is ℓ (as far as the mesh resolves it)."""
    mesh, ops, core, state = setup
    s = state(2)
    ell = 2000.0
    ex = ItoEnergyExchange(core, tau_b_h=24.0, band=(3, 10), spread_km=ell)
    pool = torch.zeros_like(s.zeta)
    pool[:, :, 100] = 1e6
    pool[1] += 3.0
    ex.pool = pool.clone()
    e0 = (pool * ops.mass).sum(-1)
    for _ in range(48):
        ex.spread_pool(core, DT)
    e1 = (ex.pool * ops.mass).sum(-1)
    assert torch.allclose(e1, e0, rtol=1e-13) and ex.pool.min() >= 0
    assert ex.pool.max() < 0.2 * pool.max()
    xyz = torch.tensor(mesh.xyz, dtype=F64)
    xyz = xyz / xyz.norm(dim=-1, keepdim=True)
    dist = mesh.radius * torch.arccos((xyz @ xyz[100]).clamp(-1, 1))
    w = ex.pool[0, 0] * ops.mass
    rms = float(torch.sqrt((w * dist**2).sum() / w.sum()))
    assert 0.8 * ell * 1e3 < rms < 1.2 * ell * 1e3
    ex0 = ItoEnergyExchange(core, band=(3, 10), spread_km=0.0)
    ex0.pool = pool.clone()
    ex0.spread_pool(core, DT)
    assert torch.equal(ex0.pool, pool)


# ---------------------------------------------------------------------------------------------------------------
# dW → X(x): Rᵐ → TₓM → the advected forms (Elworthy 1998; Ikeda & Watanabe ch. V): the Stratonovich transport


def _q_state(core, ops, mesh, batch, seed=11):
    lat = torch.tensor(mesh.lat, dtype=F64)
    L, V = len(core.sigma), ops.mass.shape[0]
    g = torch.Generator().manual_seed(seed)
    x = ops.inverse_laplacian(ops.inverse_laplacian(torch.randn(1, L, V, generator=g, dtype=F64)))
    q = (5e-3 * (1 + 0.5 * x / x.abs().max())).expand(batch, L, V).clone()
    return lat, q


def test_noise_vector_fields_induce_the_round_metric(setup):
    """X(x)e_k = Hamiltonian vector field of the k-th band mode: X(x)X(x)* = Σ_k ξ_k ξ_kᵀ is a multiple of the
    inverse metric (tangent, isotropic), the Riemannian structure a non-degenerate SDE induces (Elworthy §1C)."""
    mesh, ops, core, state = setup
    ex = ItoEnergyExchange(core, band=(3, 10))
    modes = ex.sqrt_q[:, None] * ex.inv_band  # [m, V] stream functions √q_k e_k
    xi = ops.velocity_xyz(modes, torch.zeros_like(modes))  # [m, V, 3]
    C = torch.einsum("kvi,kvj->vij", xi, xi)
    ev = torch.linalg.eigvalsh(C)  # ascending: normal, two tangent
    c = ev[:, 1:].mean()
    assert ev[:, 0].abs().max() < 1e-3 * c  # no component along the normal
    assert (ev[:, 1:] / c - 1).abs().max() < 0.08  # isotropic and the same at every vertex
    assert 0.6 < float(c) <= 1.0  # E[½|ξ|²] = 1 per unit time, less the face-to-vertex averaging


def test_transport_carries_the_advected_forms_and_closes_the_energy(setup):
    """The mass-consistent stochastic flow: pₛ untouched, ∫dζ dA = 0 (Kelvin's 2-form is exact), tracer mass kept,
    flow + reservoir energy closed, and the Stratonovich (Heun) step keeps ∫pₛq² where an Itô–Euler step raises it."""
    mesh, ops, core, state = setup
    s = state(3)
    lat, q = _q_state(core, ops, mesh, 3)
    s = SigmaState(s.zeta, s.div, s.temp, q, s.lnps)
    ex = ItoEnergyExchange(core, tau_b_h=24.0, band=(3, 10), transport_h=6.0)
    ex.generator = torch.Generator().manual_seed(1)
    s1 = ex.feed(core, s, DT)
    p1, e1 = ex.energy(), core.total_energy(s1)
    s2 = ex.release(core, s1, DT)
    p2, e2 = ex.energy(), core.total_energy(s2)
    dm = ex._dm(core, s1)
    assert torch.equal(s2.lnps, s1.lnps) and torch.equal(s2.div, s1.div)
    assert ((e2 - e1) + (p2 - p1)).abs().max() < 1e-8 * (e2 - e1).abs().max()
    dz = s2.zeta - s1.zeta
    assert (ops.integrate(dz).abs() / ops.integrate(dz.abs())).max() < 1e-12
    mass_q = lambda x: (dm * x.q).sum((-1, -2))  # noqa: E731
    assert torch.allclose(mass_q(s2), mass_q(s1), rtol=1e-13)
    assert (s2.q - s1.q).abs().max() > 0 and (s2.temp - s1.temp).abs().max() > 0
    assert ex.book["transport_k"].abs().max() > 0
    b = ex.budget(core, s2)
    assert "transport_skipped_steps" not in b
    np.testing.assert_allclose(b["initial"] + b["fed_visc"] + b["fed_ape"] - b["realised"] - b["transport_k"],
                               b["pool"], rtol=1e-9)
    # θ is carried at fixed pₛ: no work, the enthalpy of every layer is what it was
    h = lambda x: (dm * x.temp).sum(-1)  # noqa: E731
    assert torch.allclose(h(s2), h(s1), rtol=1e-13)
    # the rms displacement of a layer is capped
    ex2 = ItoEnergyExchange(core, tau_b_h=24.0, band=(3, 10), transport_h=6.0, max_disp_km=1.0)
    ex2.generator = torch.Generator().manual_seed(1)
    s3 = ex2.release(core, ex2.feed(core, s, DT), DT)
    kick = lambda x: x.zeta - s1.zeta  # noqa: E731
    ex0 = ItoEnergyExchange(core, tau_b_h=24.0, band=(3, 10))
    ex0.generator = torch.Generator().manual_seed(1)
    s4 = ex0.release(core, ex0.feed(core, s, DT), DT)  # the same kick without transport
    full, capped = (kick(s2) - kick(s4)).abs().max(), (kick(s3) - kick(s4)).abs().max()
    assert 0 < capped < 0.2 * full and (s3.q - s1.q).abs().max() < 0.2 * (s2.q - s1.q).abs().max()
    # Stratonovich vs Itô on one displacement: the variance of a carried 0-form
    phi = 3e3 * ex.pattern(3, s.zeta.shape[1], DT)  # ≈ 180 km rms displacement
    a = ex.lie(core, s1, phi)
    pred = SigmaState(s1.zeta + a[0], s1.div, s1.temp + a[1], s1.q + a[2], s1.lnps)
    heun = s1.q + 0.5 * (a[2] + ex.lie(core, pred, phi)[2])
    var = lambda x: (dm * x**2).sum((-1, -2))  # noqa: E731
    d_euler, d_heun = var(s1.q + a[2]) - var(s1.q), var(heun) - var(s1.q)
    assert (d_euler > 0).all() and (d_heun.abs() < 0.05 * d_euler).all()


def test_ito_correction_of_the_transport_is_the_eddy_diffusion():
    """dq = −£_ξ q ∘ dW in Itô form is −£_ξ q dW + ½ Σ_k £_k£_k q dt (Ikeda & Watanabe V.1; the generator
    ½ΣL_{X_k}L_{X_k} of Elworthy eq. 2). On a flat-bottomed sphere the mean of the Heun increments over the Wiener
    paths is that second-order term, and by the isotropy of X X* it is an eddy diffusion κΔq."""
    mesh = SphereMesh.icosahedral(3)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    core = SigmaPrimitiveEquations(ops, torch.zeros(len(mesh.lat), dtype=F64))
    L, V = 2, ops.mass.shape[0]
    core_sigma_L = len(core.sigma)
    n = _degree(core, mesh)
    e = core.hm_inv[int(torch.nonzero(n == 2)[0])]
    q0 = 5e-3 * (1 + 0.5 * e / e.abs().max())
    B = 384
    z = torch.zeros(B, core_sigma_L, V, dtype=F64)
    s = SigmaState(z, z.clone(), core.t_ref[:, None].expand(B, core_sigma_L, V).clone(),
                   q0.expand(B, core_sigma_L, V).clone(), torch.full((B, V), float(np.log(1e5)), dtype=F64))
    ex = ItoEnergyExchange(core, band=(3, 10), transport_h=1.0)
    ex.generator = torch.Generator().manual_seed(4)
    amp = 300.0  # φ = amp·ΔW: rms displacement amp·√(2Δt) ≈ 18 km
    phi = amp * ex.pattern(B, core_sigma_L, DT)
    a = ex.lie(core, s, phi)
    pred = SigmaState(s.zeta + a[0], s.div, s.temp + a[1], s.q + a[2], s.lnps)
    dq = 0.5 * (a[2] + ex.lie(core, pred, phi)[2])[:, :L]
    # exact second-order term: ½ Σ_k q_k J(e_k, J(e_k, q)) amp² Δt
    J = ops.jacobian
    modes = ex.sqrt_q[:, None] * ex.inv_band
    gen = 0.5 * amp**2 * DT * J(modes, J(modes, q0.expand_as(modes))).sum(0)
    proj = lambda x, y: float((x * y * ops.mass).sum() / (y * y * ops.mass).sum())  # noqa: E731
    mean = dq.mean((0, 1))
    assert abs(proj(mean, gen) - 1) < 0.15  # sample mean of the Stratonovich increments = the Itô correction
    assert abs(proj(a[2][:, :L].mean((0, 1)), gen)) < 0.15  # the Itô–Euler (martingale) part alone has zero mean
    lap = ops.laplacian(q0)
    c = proj(gen, lap)
    assert c > 0 and ((gen - c * lap) ** 2 * ops.mass).sum() < 0.02 * ((c * lap) ** 2 * ops.mass).sum()
    kappa = c / DT  # m²/s; ¼E|d|²/Δt = ½ amp² up to the face-to-vertex averaging
    assert 0.6 < kappa / (0.5 * amp**2) <= 1.0


# ---------------------------------------------------------------------------------------------------------------
# the numerics of the increments, after the model-error sampling of ensemble data assimilation (Evensen 2009)


def test_data_assimilation_sampling_of_the_increments(setup):
    """Centred members (Σ_members ΔW = 0 with the variance kept), red increments z_k = ρ z_{k−1} + √(1−ρ²) w_k
    (Evensen eq. 11.33) with the per-step quadratic variation lowered by (1−ρ)/(1+ρ) so that what a persistent flow
    accumulates is the white-noise variance (eqs. 12.11–12.13), and the pathwise closure with both."""
    mesh, ops, core, state = setup
    L = len(core.sigma)
    zero = torch.zeros(1, dtype=F64)
    # centred: the four members of each of 100 initial states
    ex = ItoEnergyExchange(core, band=(3, 10), members=4)
    ex.generator = torch.Generator().manual_seed(3)
    w = ex.pattern(400, 2, DT)
    grp = w.view(100, 4, 2, -1)
    assert grp.sum(1).abs().max() < 1e-12 * grp.abs().max()
    assert abs(float(ops.mean(ops.kinetic_energy(w, zero.expand_as(w))).mean()) / DT - 1) < 0.02
    assert ItoEnergyExchange(core, band=(3, 10), members=4).pattern(6, 2, DT).view(6, -1).sum(0).abs().max() > 0
    # red in time: stationary unit variance, lag-1 correlation ρ, accumulated variance = white after scaling
    tau_h = 1.0
    ex = ItoEnergyExchange(core, band=(3, 10), memory_h=tau_h)
    ex.generator = torch.Generator().manual_seed(4)
    rho = ex.memory_rho(DT)
    assert abs(rho - np.exp(-DT / 3600.0 / tau_h)) < 1e-15 and ItoEnergyExchange(core, band=(3, 10)).memory_rho(DT) == 0
    N, B = 40, 64
    ws = torch.stack([ex.pattern(B, 1, DT, step=DT) for _ in range(N)])  # [N, B, 1, V]
    var = lambda x: float(ops.mean(ops.kinetic_energy(x, torch.zeros_like(x))).mean())  # noqa: E731
    assert abs(var(ws[0]) / DT - 1) < 0.05 and abs(var(ws[-1]) / DT - 1) < 0.05
    c01 = float((ws[1:] * ws[:-1] * ops.mass).sum() / (ws[:-1] ** 2 * ops.mass).sum())
    assert abs(c01 - rho) < 0.02
    c2 = (1 - rho) / (1 + rho)
    exact = c2 * ((1 + rho) / (1 - rho) - 2 * rho * (1 - rho**N) / (N * (1 - rho) ** 2))  # finite-N ratio to white
    assert abs(c2 * var(ws.sum(0)) / (N * DT) / exact - 1) < 0.08 and 0.9 < exact < 1.0
    ex.reset()
    assert ex._z is None
    # in the exchange: the Itô term is (1−ρ)/(1+ρ) of the release, flow + reservoir still close on every path
    s1 = state(8)
    ex = ItoEnergyExchange(core, tau_b_h=100.0, band=(3, 10), members=4, memory_h=tau_h, init="zero")
    ex.generator = torch.Generator().manual_seed(6)
    ex.pool, ex.book = torch.full_like(s1.zeta, 40.0) * ex._mpa(core, s1), {}
    p1, e1 = ex.energy(), core.total_energy(s1)
    s = s1
    for _ in range(4):
        s = ex.release(core, s, DT)
    p2, e2 = ex.energy(), core.total_energy(s)
    assert ((e2 - e1) + (p2 - p1)).abs().max() < 1e-9 * (e2 - e1).abs().max()
    assert "limited" not in ex.book
    assert torch.allclose(ex.book["quadratic"], c2 * ex.book["expected"], rtol=1e-10)
    assert ex.pool.min() >= 0
