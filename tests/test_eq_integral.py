"""design.md §62: the LLM's equation inside the core with a structure-conditioned integral transfer."""
from types import SimpleNamespace

import torch

from ncore.discovery import grammar as G
from ncore.discovery.eq_integral import EquationIntegral, descriptor, split_terms

F64 = torch.float64
T4_17 = ("Add(Mul(cz, Dl(Pa)), Add(Mul(cz, Ta), Add(Mul(cz, Dl(Ta)), Add(Mul(cz, Dl(Lap(Ta))), Add(Mul(cz, Dl(Tz)), "
         "Add(Mul(cz, Neg(Mul(Tz, omega_p))), Add(Mul(cz, Dl(Mul(Tz, Dl(T)))), Mul(cz, Tz))))))))")


def _target(V=40, n_max=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    nm = torch.tensor([(n, m) for n in range(n_max + 1) for m in range(n + 1)])
    K = len(nm)
    r = lambda *s: torch.randn(*s, generator=g, dtype=F64)  # noqa: E731
    pi = SimpleNamespace(transfer={"nm": nm}, tr_w_re=r(V, K), tr_w_im=r(V, K), tr_y_re=r(K, V), tr_y_im=r(K, V))
    return SimpleNamespace(pi=pi, features=lambda ctx, doy: ctx)


def _ctx(B=2, L=3, V=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda: torch.randn(B, L, V, generator=g, dtype=F64)  # noqa: E731
    M = torch.randn(V, V, generator=g, dtype=F64)
    ops = SimpleNamespace(lap_cells=lambda x: x @ M, dlam=lambda x: x @ M.T)
    return {"T": 250 + r(), "Ta": r(), "Tz": r(), "Pa": r(), "omega_p": r(), "core": ops}


def _eq(cond="struct", cap_n=3, **kw):
    bodies = [G.to_text(b) for b in split_terms(G.parse(G.from_text(T4_17)))]
    K = len(bodies)
    kw.setdefault("zero_mean", False)
    return EquationIntegral(_target(), bodies, torch.linspace(1, 2, K * 3, dtype=F64).view(K, 3),
                            torch.tensor([1e-5, 2e-5, 3e-5], dtype=F64), cond=cond, cap_n=cap_n, **kw)


def test_split_terms_and_descriptor():
    bodies = [G.to_text(b) for b in split_terms(G.parse(G.from_text(T4_17)))]
    assert bodies == ["Dl(Pa)", "Ta", "Dl(Ta)", "Dl(Lap(Ta))", "Dl(Tz)", "Neg(Mul(Tz, omega_p))",
                      "Dl(Mul(Tz, Dl(T)))", "Tz"]
    d = torch.stack([descriptor(G.parse(G.from_text(b))) for b in bodies])
    assert len({tuple(x.tolist()) for x in d}) == len(bodies)  # every term has its own structure vector
    order, degree = d[:, -3] * 3, d[:, -2] * 3
    assert order.tolist() == [1, 0, 1, 3, 1, 0, 2, 0]
    assert degree.tolist() == [1, 1, 1, 1, 1, 2, 2, 1]


def test_starts_as_plain_tendency_and_coefficients_round_trip():
    eq, ctx = _eq(), _ctx()
    c = torch.randn(8, 3, generator=torch.Generator().manual_seed(2), dtype=F64)
    eq.set_coef(c)
    assert torch.allclose(eq.coef(), c, rtol=1e-12)
    none = torch.zeros(0, dtype=F64)
    plain = sum(c[k][None, :, None] * G.evaluate(n, ctx, none) for k, n in enumerate(eq.nodes))
    assert torch.allclose(eq.tendency(ctx, None), plain, rtol=1e-12, atol=1e-14)  # h = 1 at the start


def test_transfer_reads_the_structure_and_is_capped():
    torch.manual_seed(0)
    for cond in ("struct", "shared"):
        eq = _eq(cond)
        torch.nn.init.normal_(eq.h_net[-1].weight, std=0.5)
        re, im = eq.transfer()  # [K, L, Kh]
        same = torch.allclose(re[0], re[3]) and torch.allclose(im[0], im[3])
        assert same == (cond == "shared")  # one transfer for all terms unless the network sees the term
        n = eq.nm[:, 0]
        assert float(re[..., n == 0].abs().max()) == 0 and float(im[..., n == 0].abs().max()) == 0
        mod = torch.complex(re + 1, im).abs()
        assert float(mod[..., n >= eq.cap_n].max()) <= 1 + 1e-12  # never amplifies the small scales
        assert float(mod[..., n < eq.cap_n].max()) > 1


def test_vertical_basis_and_gauge():
    eq = _eq(vbasis=2)  # 3 layers on 2 linear B-splines: the middle layer is the mean of the outer two
    assert eq.theta.shape == (8, 2)
    with torch.no_grad():
        eq.theta.copy_(torch.randn(8, 2, generator=torch.Generator().manual_seed(3), dtype=F64))
    a = eq.a
    assert torch.allclose(a[:, 1], 0.5 * (a[:, 0] + a[:, 2]))
    eq.set_a(a.detach().clone())
    assert torch.allclose(eq.a, a)
    # the size of a term belongs to its coefficient: a constant added to log|h| changes nothing
    eq = _eq(cap_n=0)
    torch.nn.init.normal_(eq.h_net[-1].weight, std=0.3)
    re0, im0 = eq.transfer()
    with torch.no_grad():
        eq.h_net[-1].bias[:eq.L] += 0.7
    re1, im1 = eq.transfer()
    assert torch.allclose(re0, re1) and torch.allclose(im0, im1)


def test_gradient_reaches_coefficients_and_transfer():
    eq, ctx = _eq(), _ctx()
    eq.set_coef(torch.ones(8, 3, dtype=F64))
    eq.tendency(ctx, None).square().mean().backward()
    assert float(eq.theta.grad.abs().min()) > 0
    assert float(eq.h_net[-1].weight.grad.abs().max()) > 0
    d = eq.export()
    eq2 = EquationIntegral.load(_target(), d)
    assert torch.allclose(eq2.tendency(ctx, None), eq.tendency(ctx, None))


def test_no_net_heating():
    eq, ctx = _eq(zero_mean=True), _ctx()
    eq.set_coef(torch.ones(8, 3, dtype=F64))
    g = eq.tendency(ctx, None)
    assert float((g * eq.area).sum(-1).abs().max()) < 1e-12 * float(g.abs().max())  # no layer gains or loses heat


def test_static_stability_bound():
    from ncore.discovery.eq_integral import omega_factor
    from ncore.dynamics.primitive import KAPPA
    flags = [omega_factor(G.parse(G.from_text(b))) for b in
             ("omega_p", "Neg(Mul(Tz, omega_p))", "Mul(Mul(q, Tz), omega_p)", "Dl(Mul(T, omega_p))", "Sq(omega_p)", "Ta")]
    assert flags == [True, True, True, False, False, False]  # only f(x)·ω/p changes the static stability
    eq, ctx = _eq(cond="none"), _ctx()
    k = eq.bodies.index("Neg(Mul(Tz, omega_p))")
    c = torch.zeros(8, 3, dtype=F64)
    c[k], c[1] = 500.0, 2.0  # δΓ = −500 Tz: far outside the bound; the Ta term must pass untouched
    eq.set_coef(c)
    gam = (KAPPA * ctx["T"] - ctx["Tz"]).clamp_min(0)
    d_gamma = (eq.tendency(ctx, None) - 2.0 * ctx["Ta"]) / ctx["omega_p"]
    assert float((d_gamma - gam).max()) < 1e-9 and float((d_gamma + 0.75 * gam).min()) > -1e-9
    assert eq.clamped > 0.8
    eq.set_coef(c * 1e-4)  # a small change of the stability is not touched
    assert torch.allclose(eq.tendency(ctx, None), -0.05 * ctx["Tz"] * ctx["omega_p"] + 2e-4 * ctx["Ta"])
    assert eq.clamped == 0
    eq2 = EquationIntegral.load(_target(), eq.export())
    assert eq2.gamma_clamp == (0.75, 1.0) and bool((eq2.om == eq.om).all())
    # the bound holds for what enters the tendency: also after a transfer that amplifies and moves the term
    torch.manual_seed(3)
    eq = EquationIntegral(_target(), ["Neg(Mul(Tz, omega_p))", "omega_p"], torch.ones(2, 3, dtype=F64),
                          torch.ones(3, dtype=F64), cond="struct", cap_n=0, zero_mean=False)
    torch.nn.init.normal_(eq.h_net[-1].weight, std=1.0)
    eq.set_coef(torch.tensor([[30.0] * 3, [-40.0] * 3], dtype=F64))
    d_gamma = eq.tendency(ctx, None) / ctx["omega_p"]
    assert float((d_gamma - gam).max()) < 1e-9 and float((d_gamma + 0.75 * gam).min()) > -1e-9
    # … and the term stays a change of the stability: where the air does not move vertically it does nothing, whatever
    # the transfer is (the transfer acts on the factor f, not on the product f·ω/p)
    still = {**ctx, "omega_p": ctx["omega_p"].clone()}
    still["omega_p"][..., :10] = 0.0
    assert float(eq.tendency(still, None)[..., :10].abs().max()) == 0
    eq.om_mode, clamp = "product", eq.gamma_clamp  # the structure before §62.11: the transferred product f·ω/p
    eq.gamma_clamp = None  # … heats where ω = 0 (its bound ±Γ·ω/p also vanishes there, so look without the bound)
    assert float(eq.tendency(still, None)[..., :10].abs().max()) > 0
    eq.gamma_clamp = clamp
    assert EquationIntegral.load(_target(), eq.export()).om_mode == "product"


def test_sign_projection():
    sign = [0, -1, 0, 0, 0, +1, 0, 0]
    eq = _eq(sign=sign, vbasis=2)
    with torch.no_grad():
        eq.theta.copy_(torch.randn(8, 2, generator=torch.Generator().manual_seed(5), dtype=F64))
    free = eq.a.detach().clone()
    eq.project()
    a = eq.a
    assert float(a[1].max()) <= 0 and float(a[5].min()) >= 0
    assert torch.allclose(a[[0, 2, 3, 4, 6, 7]], free[[0, 2, 3, 4, 6, 7]])
    assert EquationIntegral.load(_target(), eq.export()).sign.tolist() == [float(s) for s in sign]


def test_composed_transfer():
    torch.manual_seed(1)
    eq = _eq("comp", cap_n=0, center=False)
    assert float(torch.cat(eq.transfer()).abs().max()) == 0  # h = 1 at the start
    torch.nn.init.normal_(eq.h_net[-1].weight, std=0.3)
    re, im = eq.transfer()
    assert not torch.allclose(re[0], re[3])  # terms of different structure get different transfers
    # log h of a term is the sum of its parts' responses: U_0 + Σ_j e_kj U_j
    U = eq.responses()  # [Kh, D + 1, 2L]
    k = eq.bodies.index("Dl(Lap(Ta))")
    log_h = torch.log(torch.complex(re[k] + 1, im[k]))[:, eq.nm[:, 0] > 0]  # [L, Kh′]
    want = torch.einsum("d,hdl->lh", eq.parts()[k], U)[:, eq.nm[:, 0] > 0]
    assert torch.allclose(log_h.real, want[:eq.L]) and torch.allclose(torch.exp(1j * log_h.imag), torch.exp(1j * want[eq.L:]))
    # a term never trained on gets a transfer from its parts
    eq2 = EquationIntegral(_target(), ["Lap(Dl(Ta))", "Ta"], torch.ones(2, 3, dtype=F64), torch.ones(3, dtype=F64),
                           cond="comp", cap_n=0, center=False, zero_mean=False)
    eq2.h_net.load_state_dict(eq.h_net.state_dict())
    re2, im2 = eq2.transfer()
    assert torch.allclose(re2[0], re[k]) and torch.allclose(im2[0], im[k])  # same parts (Dl, Lap, Ta): same transfer
    ctx = _ctx()
    eq.set_coef(torch.ones(8, 3, dtype=F64))
    eq.tendency(ctx, None).square().mean().backward()
    assert float(eq.h_net[-1].weight.grad.abs().max()) > 0
    assert torch.allclose(EquationIntegral.load(_target(), eq.export()).tendency(ctx, None), eq.tendency(ctx, None))


def test_moisture_cap():
    """The terms see at most the saturation value of the water vapour: vapour above it cannot condense, and a term
    that heats with it would have fuel that is never used up (§62.12)."""
    from ncore.discovery.eq_integral import q_saturation
    T, p = torch.tensor([273.15, 300.0, 220.0], dtype=F64), torch.tensor([1e5, 1e5, 2.5e4], dtype=F64)
    qs = q_saturation(T, p)
    assert abs(float(qs[0]) - 3.8e-3) < 2e-4 and abs(float(qs[1]) - 22.3e-3) < 1e-3 and float(qs[2]) < 1.5e-4
    ctx = _ctx()
    ctx["p"] = torch.full_like(ctx["T"], 5e4)
    ctx["q"] = torch.full_like(ctx["T"], 0.014)  # 2–3 times the saturation value at 250 K and 500 hPa
    ctx["q"][..., :20] = 1e-5  # dry air is not touched
    eq = EquationIntegral(_target(), ["Mul(q, omega_p)", "q"], torch.ones(2, 3, dtype=F64), torch.ones(3, dtype=F64),
                          cond="none", zero_mean=False, gamma_clamp=None)
    eq.set_coef(torch.tensor([[2.0] * 3, [3.0] * 3], dtype=F64))
    qc = torch.minimum(ctx["q"], q_saturation(ctx["T"], ctx["p"]))
    assert float((qc < ctx["q"]).double().mean()) == 0.5
    assert torch.allclose(eq.tendency(ctx, None), 2.0 * qc * ctx["omega_p"] + 3.0 * qc)
    old = eq.export()
    assert EquationIntegral.load(_target(), old).q_cap
    old.pop("q_cap")  # a run saved before the guard is evaluated as it was trained
    eq0 = EquationIntegral.load(_target(), old)
    assert not eq0.q_cap
    assert torch.allclose(eq0.tendency(ctx, None), 2.0 * ctx["q"] * ctx["omega_p"] + 3.0 * ctx["q"])


def test_step_one_and_a_half_trains_the_transfer_only():
    """§62.14: with ``transfer`` the optimiser sees the terms' integral structure and nothing of the equation itself:
    the coefficients stay bit for bit, the tendency changes, and no term changes its overall size (centred)."""
    eq, ctx = _eq(cond="comp", cap_n=0), _ctx()
    c = torch.randn(8, 3, generator=torch.Generator().manual_seed(4), dtype=F64)
    eq.set_coef(c)
    groups = eq.param_groups(["transfer"], 1e-2, 1e-2)
    ids = {id(q) for g in groups for q in g["params"]}
    assert id(eq.theta) not in ids and ids == {id(q) for q in eq.h_net.parameters()}
    assert {id(q) for g in eq.param_groups(["coef"], 1e-2, 1e-2) for q in g["params"]} == {id(eq.theta)}
    assert len(eq.param_groups(["eq"], 1e-2, 1e-2)) == 2 and not _eq(cond="none").param_groups(["transfer"], 1, 1)
    c0, g0 = eq.coef().detach().clone(), eq.tendency(ctx, None).detach().clone()
    target = torch.randn(g0.shape, generator=torch.Generator().manual_seed(5), dtype=F64)
    opt = torch.optim.Adam(groups)
    for _ in range(5):
        opt.zero_grad()
        (eq.tendency(ctx, None) - target).square().mean().backward()
        opt.step()
    assert torch.equal(eq.coef(), c0)
    assert not torch.allclose(eq.tendency(ctx, None), g0)
    re, im = eq.transfer()
    loga = torch.log(torch.hypot(re + 1, im))[..., eq.nm[:, 0] > 0]
    assert float(loga.abs().max()) > 1e-4 and float(loga.mean(-1).abs().max()) < 1e-10


def test_noise_structure_of_the_equation():
    """§62.15: the equation's noise is multiplicative along its own tendency: unit-variance smooth patterns, centred
    over the members of an initial state (their mean equation is the equation where no bound acts), nothing where
    the equation's tendency is nothing, and none at all in a batch that is not a run of members."""
    M, N = 4, 2
    eq = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    c = torch.randn(8, 3, generator=torch.Generator().manual_seed(6), dtype=F64)
    eq.set_coef(c)
    one = _ctx(B=N)
    ctx = {k: (v.repeat_interleave(M, 0) if torch.is_tensor(v) else v) for k, v in one.items()}
    g0 = eq.tendency(ctx, None)
    eq.set_noise(alpha_om=0.4, alpha_rest=0.3, members=M, tau_days=3.0, n_c=3, seed=1, clip=100.0,
                 keep_sign=False)  # no cut in this check: the cuts are what breaks the exact centring
    assert torch.equal(eq.tendency(ctx, None), g0)  # no pattern drawn yet: the deterministic equation
    eq.advance_noise(N * M, restart=True)
    xi = eq._xi[:, :, 0]
    var = (xi.square() * eq.area).sum(-1).view(N, M, 2)
    assert torch.allclose(var.mean(1), torch.ones(N, 2, dtype=F64), atol=1e-10) and float(var.min()) > 0.2
    assert float(xi.view(N, M, 2, -1).mean(1).abs().max()) < 1e-10
    g1 = eq.tendency(ctx, None)
    assert not torch.allclose(g1, g0)
    assert torch.allclose(g1.view(N, M, *g1.shape[1:]).mean(1), g0.view(N, M, *g0.shape[1:])[:, 0], atol=1e-10)
    assert torch.equal(eq.tendency(one, None), g0[::M])  # another batch size (a warm start's one forecast): no noise
    x0 = eq._xi.clone()
    eq.advance_noise(N * M)
    rho = float(torch.exp(torch.tensor(-1 / 3.0)))
    fresh = (((eq._xi - rho * x0)[:, :, 0]).square() * eq.area).sum(-1).view(N, M, 2).mean(1)
    assert torch.allclose(fresh, torch.full((N, 2), 1 - rho * rho, dtype=F64), atol=1e-10)  # ξ ← ρξ + √(1 − ρ²)·new
    zero = {**ctx, "omega_p": torch.zeros_like(ctx["omega_p"])}
    eq2 = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    eq2.set_coef(c * torch.tensor(eq2.om, dtype=F64)[:, None])  # only the ω-proportional terms
    eq2.set_noise(alpha_om=0.4, members=M, n_c=3)
    eq2.advance_noise(N * M, restart=True)
    assert float(eq2.tendency(zero, None).abs().max()) == 0.0  # no ascent, no heating, no noise
    # a further amplitude from the feedback loop (§62.16): amp · g(x) · ξ / day on top of the equation
    eq3 = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    eq3.set_coef(c)
    eq3.set_noise(members=M, n_c=3, clip=100.0, extra=[("Mul(Ta, omega_p)", 2.0)], cap_k_day=1e9)
    eq3.advance_noise(N * M, restart=True)
    add = eq3.tendency(ctx, None) - g0
    want = (2.0 / 86400.0) * (ctx["Ta"] * ctx["omega_p"]).abs() * eq3._xi[:, 2]  # the amplitude's size, not its sign
    assert float(want.abs().max()) > 1e-6 and torch.allclose(add, want, rtol=0, atol=1e-10)  # g0 is of order 1e4
    assert float(want.view(N, M, *want.shape[1:]).mean(1).abs().max()) < 1e-15  # centred over the members
    eq3.set_noise(members=M, n_c=3, clip=100.0, extra=[("Mul(Ta, omega_p)", 2.0)], cap_k_day=1e-3)
    eq3.advance_noise(N * M, restart=True)
    assert float((eq3.tendency(ctx, None) - g0).abs().max()) <= 1e-3 / 86400.0 + 1e-10  # the cap (g0 is of order 1e4)
    # the backscatter partner (§62.18): where the equation removes temperature variance (−T′·G > 0) the same place
    # gets a noise of that size back, a_b · √(removed · day) · ξ / day, and nothing where the equation creates variance
    eq4 = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    eq4.set_coef(c)
    eq4.set_noise(members=M, n_c=3, clip=100.0, backscatter=0.7, cap_k_day=1e9)
    eq4.advance_noise(N * M, restart=True)
    add = eq4.tendency(ctx, None) - g0
    removed = (-(ctx["Ta"] * g0)).clamp_min(0.0)
    want = 0.7 * (removed / 86400.0).sqrt() * eq4._xi[:, 2]
    assert float(want.abs().max()) > 1e-6 and torch.allclose(add, want, rtol=0, atol=1e-10)
    assert float(add[(ctx["Ta"] * g0) > 0].abs().max()) == 0.0
    # the regimes' own stationary noise (§62.22): fields [J, L, V] in K per day, each with a pattern of its own, next
    # to an amplitude of the state; a layer or a place where a field is zero gets none of its noise
    eq5 = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    eq5.set_coef(c)
    L, V = g0.shape[1:]
    fl = torch.rand(2, L, V, generator=torch.Generator().manual_seed(3), dtype=F64)
    fl[0, 1:], fl[1, :, : V // 2] = 0.0, 0.0  # field 0: the first layer only; field 1: half of the sphere only
    eq5.set_noise(members=M, n_c=3, clip=100.0, extra=[("Mul(Ta, omega_p)", 2.0)], cap_k_day=1e9, fields=fl)
    eq5.advance_noise(N * M, restart=True)
    assert eq5._xi.shape[1] == 2 + 1 + 2
    add = eq5.tendency(ctx, None) - g0
    want = (2.0 / 86400.0) * (ctx["Ta"] * ctx["omega_p"]).abs() * eq5._xi[:, 2] \
        + (fl[None] / 86400.0 * eq5._xi[:, 3:5]).sum(1)
    assert torch.allclose(add, want, rtol=0, atol=1e-10)
    only = eq5.tendency(ctx, None) - g0 - (2.0 / 86400.0) * (ctx["Ta"] * ctx["omega_p"]).abs() * eq5._xi[:, 2]
    assert float(only[:, 1:, : V // 2].abs().max()) < 1e-10 and float(only[:, 0].abs().max()) > 1e-8
    assert float(want.view(N, M, *want.shape[1:]).mean(1).abs().max()) < 1e-15  # centred over the members
    eq5.set_noise(members=M, fields={"fields": torch.zeros(0)})  # an empty set of fields is no noise
    assert eq5.noise is None


def test_neutral_equation_does_not_shrink_the_anomalies():
    """§62.18: with neutral = "damping" the part of the equation that only shrinks a layer's temperature anomaly
    (−d·T′ with d > 0) is taken out: the layer's anomaly variance no longer falls by the equation, a layer whose
    anomalies the equation feeds keeps its tendency unchanged, and the rest of the tendency is what it was."""
    eq = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    eq.set_coef(torch.randn(8, 3, generator=torch.Generator().manual_seed(6), dtype=F64))
    ctx = _ctx(B=4)
    g0 = eq.tendency(ctx, None)
    ta = ctx["Ta"] - (ctx["Ta"] * eq.area).sum(-1, keepdim=True)
    p0 = (g0 * ta * eq.area).sum(-1)  # [B, L]: half the rate of change of the layer's anomaly variance
    assert bool((p0 < 0).any()) and bool((p0 > 0).any())
    eq.neutral = "damping"
    g1 = eq.tendency(ctx, None)
    p1 = (g1 * ta * eq.area).sum(-1)
    assert float(p1[p0 < 0].abs().max()) < 1e-9 * float(p0.abs().max())  # no net damping left
    assert torch.equal(g1[p0 > 0], g0[p0 > 0])  # creation is untouched
    d = eq.damping[..., 0]
    assert torch.allclose(g1 - g0, d[..., None] * ta) and bool((d >= 0).all())  # only −d·T′ was removed
    assert torch.allclose(d[p0 < 0], -p0[p0 < 0] / (ta * ta * eq.area).sum(-1)[p0 < 0])


def test_noise_patterns_have_a_scale_and_a_depth():
    """§62.22, weakness 17: the patterns were 1500 km wide and the same in all layers, the one-day residual is not.
    ``rho_v`` makes a pattern an AR(1) chain over the layers, the regimes' fields carry a horizontal weight and a
    vertical correlation of their own; with neither the draw is the one it was."""
    M, N = 4, 12
    eq = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    L, V = eq.vb.shape[0], eq.area.shape[0]
    eq.set_noise(alpha_om=0.4, members=M, n_c=3, seed=1)
    eq.advance_noise(N * M, restart=True)
    old = eq._xi.clone()
    assert old.shape == (N * M, 2, 1, V)
    eq.set_noise(alpha_om=0.4, members=M, n_c=3, seed=1, rho_v=1.0)
    eq.advance_noise(N * M, restart=True)
    assert torch.equal(eq._xi, old)  # nothing asked for: the same numbers

    def corr(u, v):
        m = lambda x: float((x * eq.area).sum(-1).mean())  # noqa: E731
        return m(u * v) / (m(u * u) * m(v * v)) ** 0.5

    eq.set_noise(alpha_om=0.4, members=M, n_c=3, seed=1, rho_v=0.5)
    eq.advance_noise(N * M, restart=True)
    xi = eq._xi
    assert xi.shape == (N * M, 2, L, V)
    assert abs(corr(xi[:, :, :-1], xi[:, :, 1:]) - 0.5) < 0.12 and abs(corr(xi[:, :, :-2], xi[:, :, 2:]) - 0.25) < 0.12
    var = (xi.square() * eq.area).sum(-1).view(N, M, 2, L)
    assert torch.allclose(var.mean((1, 3)), torch.ones(N, 2, dtype=F64), atol=1e-10)  # unit variance per start and pattern
    assert float(xi.view(N, M, 2, L, V).mean(1).abs().max()) < 1e-10  # centred over the members
    ctx = {k: (v.repeat_interleave(M, 0) if torch.is_tensor(v) else v) for k, v in _ctx(B=N).items()}
    eq.set_coef(torch.randn(8, 3, generator=torch.Generator().manual_seed(6), dtype=F64))
    assert eq.tendency(ctx, None).shape == ctx["T"].shape  # the layered patterns enter the tendency as they are

    # the regimes' fields: one wide and deep, one narrow and shallow
    fields = torch.ones(2, L, V, dtype=F64)
    eq.set_noise(members=M, n_c=3, seed=2, clip=100.0, fields={"fields": fields, "n_c": [1.0, 40.0], "rho_v": [1.0, 0.0]})
    assert eq.noise["w_fields"].shape == (2, eq.nm.shape[0]) and eq.noise["rho_v_fields"].tolist() == [1.0, 0.0]
    eq.advance_noise(N * M, restart=True)
    f = eq._xi[:, 2:]  # [B, 2, L, V]
    assert abs(corr(f[:, 0, :-1], f[:, 0, 1:]) - 1.0) < 1e-10 and abs(corr(f[:, 1, :-1], f[:, 1, 1:])) < 0.15
    pi = eq.target.pi  # the patterns' coefficients: real parts, imaginary parts and the removed area mean
    basis = torch.cat([pi.tr_y_re, pi.tr_y_im, torch.ones(1, V, dtype=pi.tr_y_re.dtype)]).double()
    coef = (f @ torch.linalg.pinv(basis))[..., :eq.nm.shape[0]]
    n = eq.nm[:, 0]
    power = lambda j, k: float(coef[:, j][..., n == k].square().mean())  # noqa: E731
    assert power(0, 4) / power(0, 1) < 1e-6 < 0.2 < power(1, 4) / power(1, 1)  # n_c = 1 has nothing at degree 4
    out = eq.extra_noise(ctx, torch.zeros_like(ctx["T"]))
    assert out.shape == ctx["T"].shape and float(out.abs().max()) > 0


def test_noise_patterns_take_a_measured_spectrum():
    """§62.22, weakness 18: one length is one Gaussian spectrum and the residual's is wider. ``spectrum`` gives the
    patterns a power per degree as it was measured, ``fields_spectrum`` one per field of a regime."""
    M, N = 4, 6
    eq = _eq(cond="none", gamma_clamp=None, om_mode="factor")
    L, V, K = eq.vb.shape[0], eq.area.shape[0], eq.nm.shape[0]
    pi, deg = eq.target.pi, eq.nm[:, 0]
    unit = ((pi.tr_y_re.square() + pi.tr_y_im.square()) * eq.area).sum(-1)  # variance of the field of one coefficient
    want = [9.0, 0.5, 0.0, 0.3, 0.2]  # degree 0 is asked for and not given: a pattern has no area mean
    eq.set_noise(alpha_om=0.4, members=M, n_c=3, seed=1, spectrum=want)
    w = eq.noise["w"]
    assert eq.noise["spectrum"] and w.shape == (K,) and float(w[deg == 0].abs().max()) == 0.0
    got = [float((w.square() * unit)[deg == n].sum()) for n in range(5)]
    assert got[0] == 0.0 and got[2] == 0.0 and max(abs(g - v) for g, v in zip(got[1:], want[1:])) < 1e-12
    eq.advance_noise(N * M, restart=True)
    xi = eq._xi
    assert xi.shape == (N * M, 2, 1, V)  # no depth asked for: still one pattern for all layers
    assert torch.allclose((xi.square() * eq.area).sum(-1).view(N, M, 2).mean(1), torch.ones(N, 2, dtype=F64), atol=1e-10)
    basis = torch.cat([pi.tr_y_re, pi.tr_y_im, torch.ones(1, V, dtype=pi.tr_y_re.dtype)]).double()
    coef = (xi @ torch.linalg.pinv(basis))[..., :K]
    assert float(coef[..., deg == 2].square().mean()) < 1e-6 * float(coef[..., deg == 1].square().mean())

    eq.set_noise(alpha_om=0.4, members=M, n_c=3, seed=1, spectrum=[0.0, 1.0])  # shorter than the pattern's degrees
    assert float(eq.noise["w"][deg > 1].abs().max()) == 0.0 and float(eq.noise["w"][deg == 1].min()) > 0.0

    # the regimes' fields: a spectrum each, from the fields' file; it wins over the file's n_c
    fields = {"fields": torch.ones(2, L, V, dtype=F64), "n_c": [1.0, 1.0], "rho_v": [1.0, 0.5],
              "spectrum": [[0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.0]]}
    eq.set_noise(members=M, n_c=3, seed=2, clip=100.0, fields=fields)
    wf = eq.noise["w_fields"]
    assert wf.shape == (2, K) and not eq.noise["spectrum"]
    assert float(wf[0][deg != 1].abs().max()) == 0.0 and float(wf[1][deg != 4].abs().max()) == 0.0
    eq.advance_noise(N * M, restart=True)
    f = eq._xi[:, 2:]  # [B, 2, L, V]
    coef = (f @ torch.linalg.pinv(basis))[..., :K]
    power = lambda j, k: float(coef[:, j][..., deg == k].square().mean())  # noqa: E731
    assert power(0, 4) < 1e-6 * power(0, 1) and power(1, 1) < 1e-6 * power(1, 4)
