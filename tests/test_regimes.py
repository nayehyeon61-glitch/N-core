"""Regimes and gates for a mixture of experts in the equation (design.md §62.21)."""
import numpy as np
import pytest
import torch

from ncore.discovery import grammar as G
from ncore.discovery import regimes as R
from ncore.discovery.eq_integral import DESC_TOKENS, EquationIntegral, descriptor, omega_factor, wellposed_sign
from ncore.discovery.noise_score import neutral_part


def _ctx(gates=True, B=2, L=3, V=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = {k: torch.randn(B, L, V, generator=g, dtype=torch.float64) for k in G.STATE}
    c["T"] = c["T"].abs() + 250.0
    if gates:
        c["Gl"] = torch.rand(V, generator=g, dtype=torch.float64)
        c["Gt"] = torch.rand(V, generator=g, dtype=torch.float64)
    return c


def test_gates_are_in_the_grammar_but_not_in_the_vocabulary():
    assert len(G.VOCAB) == 27 and not set(G.GATES) & set(G.VOCAB)  # generators and trained networks keep their size
    assert len(DESC_TOKENS) == 25
    n = G.parse(G.from_text("Mul(cz, Mul(Gl, Neg(Mul(Tz, omega_p))))"))
    assert G.check(G.tokens_of(n))[1] is None  # units: a gate is dimensionless
    body = G.parse(G.from_text(R.gated("Neg(Mul(Tz, omega_p))", ("Gl", "Gt"))))
    assert G.to_text(body) == "Mul(Gl, Mul(Gt, Neg(Mul(Tz, omega_p))))"
    c = _ctx()
    none = torch.zeros(0, dtype=torch.float64)
    plain = G.evaluate(G.parse(G.from_text("Neg(Mul(Tz, omega_p))")), c, none)
    assert torch.allclose(G.evaluate(body, c, none), c["Gl"] * c["Gt"] * plain)
    with pytest.raises(KeyError):
        G.evaluate(body, _ctx(gates=False), none)
    # the core's rules look through a gate: an ω term stays an ω term, a diffusion keeps its admissible sign
    assert omega_factor(body)
    assert wellposed_sign(G.parse(G.from_text("Mul(Gl, Lap(Ta))"))) == wellposed_sign(G.parse(G.from_text("Lap(Ta)"))) == 1
    d0, d1 = descriptor(G.parse(G.from_text("Tz"))), descriptor(G.parse(G.from_text("Mul(Gl, Tz)")))
    assert d0.shape == d1.shape and not torch.equal(d0, d1)


def test_gate_fields_are_smooth_steps_between_zero_and_one():
    grid_lat = np.linspace(-87.1875, 87.1875, 32)
    grid_lon = np.arange(64) * 5.625
    lsm = np.zeros((32, 64))
    lsm[:, :32] = 1.0  # land on the eastern hemisphere
    lon = np.radians([90.0, 270.0, 359.0, 90.0, 90.0, 90.0])
    lat = np.radians([0.0, 0.0, 0.0, 25.0, 60.0, 89.9])
    g = R.gate_fields(lon, lat, lsm, grid_lat, grid_lon)
    assert float(g["Gl"].min()) >= 0 and float(g["Gl"].max()) <= 1
    assert abs(float(g["Gl"][0]) - 1) < 1e-12 and abs(float(g["Gl"][1])) < 1e-12
    assert 0 < float(g["Gl"][2]) < 1  # between the last sea column and the first land column across 0°
    assert float(g["Gt"][0]) > 0.99 and abs(float(g["Gt"][3]) - 0.5) < 1e-12 and float(g["Gt"][4]) < 1e-3
    assert np.isfinite(g["Gl"].numpy()).all()  # past the last grid row too
    # the four gate products span the four classes: with hard gates they are the indicators' linear combinations
    assert R.GATE_SETS == ((), ("Gl",), ("Gt",), ("Gl", "Gt"))
    assert R.band_of_layers([0.04, 0.26, 0.32, 0.73, 0.85, 1.0]).tolist() == [2, 2, 1, 1, 0, 0]


def _planted(seed=0, D=12, L=2, V=60):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(3, D, L, V, generator=g, dtype=torch.float64)
    hcl = np.arange(V) % 2
    w = torch.ones(V, dtype=torch.float64)
    return X, hcl, w, g


def test_experts_are_found_when_the_classes_follow_different_terms():
    X, hcl, w, g = _planted()
    m = torch.as_tensor(hcl == 0)
    e = torch.where(m, X[0], X[1]) + 0.05 * torch.randn(X.shape[1:], generator=g, dtype=torch.float64)
    Xv, _, _, gv = _planted(seed=1)
    ev = torch.where(m, Xv[0], Xv[1])
    fit, val = R.grams(e, X, w, hcl, n_class=2), R.grams(ev, Xv, w, hcl, n_class=2)
    Af, bf = fit["A"].mean(0), fit["b"].mean(0)
    L = X.shape[2]
    G1 = [[(layer, h)] for layer in range(L) for h in range(2)]
    tot = float(val["ee"].mean(0).sum())
    one = R.greedy(Af, bf, G1, 1)
    s1 = float(R.explained(Af, bf, val["A"], val["b"], G1, one).mean(0).sum()) / tot
    s2 = 0.0
    for h in range(2):
        cells = [[(layer, h)] for layer in range(L)]
        sel = R.greedy(Af, bf, cells, 1)
        assert sel == [h]  # class 0 follows term 0, class 1 term 1
        s2 += float(R.explained(Af, bf, val["A"], val["b"], cells, sel).mean(0).sum()) / tot
    assert 0.4 < s1 < 0.6 and s2 > 0.98  # one term for all: half; a term per class: all


def test_gating_the_strength_is_told_apart_from_different_terms():
    X, hcl, w, g = _planted(seed=2)
    m = torch.as_tensor(hcl == 0)
    e = torch.where(m, X[0], 3.0 * X[0])  # the same term, three times as strong in class 1
    fit = R.grams(e, X, w, hcl, n_class=2)
    Af, bf = fit["A"].mean(0), fit["b"].mean(0)
    L = X.shape[2]
    G0 = [[(layer, 0), (layer, 1)] for layer in range(L)]
    G1 = [[(layer, h)] for layer in range(L) for h in range(2)]
    tot = float(fit["ee"].mean(0).sum())
    s0 = float(R.explained(Af, bf, fit["A"], fit["b"], G0, [0]).mean(0).sum()) / tot
    s1 = float(R.explained(Af, bf, fit["A"], fit["b"], G1, [0]).mean(0).sum()) / tot
    assert abs(s0 - 0.8) < 0.05 and s1 > 0.999  # shared coefficient 2: (10 − 2)/10 explained; own coefficients: all
    assert R.greedy(Af, bf, G1, 1) == [0]


def test_the_gated_pool_finds_a_term_that_acts_over_land_only():
    X, _, w, g = _planted(seed=3)
    V = X.shape[-1]
    gates = {"Gl": torch.rand(V, generator=g, dtype=torch.float64), "Gt": torch.rand(V, generator=g, dtype=torch.float64)}
    e = gates["Gl"] * X[1]
    e = e - (e * w).mean(-1, keepdim=True)
    fit = R.grams_gated(e, X, None, w, gates)
    fit, _, _ = R.rescale(fit, fit)
    Af, bf = fit["A"].mean(0), fit["b"].mean(0)
    GL = [[(layer, 0)] for layer in range(X.shape[2])]
    S = len(R.GATE_SETS)
    sel = R.greedy(Af, bf, GL, 1)
    assert sel == [1 * S + 1]  # term 1 with the land gate
    tot = float(fit["ee"].mean(0).sum())
    assert float(R.explained(Af, bf, fit["A"], fit["b"], GL, sel).mean(0).sum()) / tot > 0.999
    blocks = [[k * S + j for j in range(S)] for k in range(X.shape[0])]
    assert R.greedy_blocks(Af, bf, GL, blocks, 1) == [1]
    txt = R.regime_feedback({"regime": "near the surface, land, tropics", "layers": [10, 11, 12], "residual_share": 1.8,
                             "S0": 8.7, "S1": 12.0, "S2": 14.7, "terms": ["Tz", "Lap(q)"]}, ["Tz", "q"])
    assert "14.7%" in txt and "Lap(q)" in txt and "THIS regime" in txt


def test_a_gated_term_cannot_be_the_relaxation_of_one_regime():
    """Mul(Gt, Ta) damps the tropics; with its layer-wide part removed it still damps there and amplifies outside.
    Over the gate products nothing of it is left, and a relaxation rate that follows a gate is recovered."""
    g = torch.Generator().manual_seed(4)
    V = 50
    w = torch.rand(V, generator=g, dtype=torch.float64) + 0.5
    ta = torch.randn(1, 7, V, generator=g, dtype=torch.float64)
    ta = ta - (ta * w / w.sum()).sum(-1, keepdim=True)
    gates = {"Gl": torch.rand(V, generator=g, dtype=torch.float64), "Gt": torch.rand(V, generator=g, dtype=torch.float64)}
    gp = R.gate_products(gates)
    x = torch.randn(3, 7, V, generator=g, dtype=torch.float64)
    assert torch.allclose(R.neutral_by(x, ta, w, gp[:1]), neutral_part(x, ta, w), atol=1e-9)  # one basis: the old rule
    relax = gates["Gt"] * ta.expand(3, 7, V)
    assert float(neutral_part(relax, ta, w).abs().max()) > 0.1  # the way around the layer-wide rule
    assert float(R.neutral_by(relax, ta, w, gp).abs().max()) < 1e-8
    assert torch.allclose(R.damping_rate(-0.3 * gates["Gl"] * ta, ta, w, gp), 0.3 * gates["Gl"].expand(1, 7, V), atol=1e-8)
    free = R.neutral_by(x, ta, w, gp)
    assert float(R.damping_rate(free, ta, w, gp).abs().max()) < 1e-8  # what is left rescales the anomalies nowhere


def _eq(bodies, V=40, L=3, seed=0):
    from types import SimpleNamespace

    g = torch.Generator().manual_seed(seed)
    nm = torch.tensor([(n, m) for n in range(5) for m in range(n + 1)])
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    pi = SimpleNamespace(transfer={"nm": nm}, tr_w_re=r(V, len(nm)), tr_w_im=r(V, len(nm)), tr_y_re=r(len(nm), V),
                         tr_y_im=r(len(nm), V))
    target = SimpleNamespace(pi=pi, features=lambda ctx, doy: ctx)
    K = len(bodies)
    eq = EquationIntegral(target, bodies, torch.ones(K, L, dtype=torch.float64), torch.ones(L, dtype=torch.float64),
                          cond="none", zero_mean=False, gamma_clamp=None, q_cap=False)
    eq.set_coef(torch.randn(K, L, generator=g, dtype=torch.float64))
    return eq


def test_the_core_takes_the_damping_out_regime_by_regime_when_the_equation_has_gates():
    c = _ctx(B=3, L=3, V=40, seed=5)
    ta = c["Ta"] - (c["Ta"] * (1.0 / 40)).sum(-1, keepdim=True)
    plain = _eq(["Ta", "Tz"])
    assert plain.gate_names == ()
    plain.neutral = "both"
    g = plain.tendency(c, None)
    assert plain.damping.shape[-1] == 1  # the layer-wide rule, as before
    assert float((g * ta).sum(-1).abs().max()) < 1e-9
    eq = _eq(["Mul(Gt, Ta)", "Mul(Gl, Tz)", "Tz"])
    assert eq.gate_names == ("Gl", "Gt")
    g0 = eq.tendency(c, None)
    eq.neutral = "both"
    g1 = eq.tendency(c, None)
    gp = R.gate_products({k: c[k] for k in ("Gl", "Gt")})
    w = torch.ones(40, dtype=torch.float64)
    assert float(R.damping_rate(g0, ta, w, gp).abs().max()) > 1e-2
    assert float(R.damping_rate(g1, ta, w, gp).abs().max()) < 1e-8  # no relaxation left in any regime
    assert eq.damping.shape == g1.shape and torch.allclose(g1 - g0, eq.damping * ta)
    eq.neutral = "damping"
    g2 = eq.tendency(c, None)
    assert bool((eq.damping >= 0).all()) and torch.allclose(g2 - g0, eq.damping * ta)  # only damping is removed


def test_degree_spectrum_tells_the_scales_of_a_field_apart():
    """§62.22, weakness 18: the share of a field's variance by spherical-harmonic degree, with the rest above."""
    from scipy.special import sph_harm_y

    lon, lat = R.mesh_lonlat(642)
    colat = np.pi / 2 - lat
    a, b, c = 2.0, 1.0, 0.5
    days = np.asarray([1.0, -0.7, 0.4])[:, None]  # the same shares on every day
    x = days * (a * np.sqrt(2) * sph_harm_y(3, 1, colat, lon).real + b * sph_harm_y(7, 0, colat, lon).real
                + c * np.sqrt(2) * sph_harm_y(14, 5, colat, lon).imag)[None]
    p = R.degree_spectrum(x, lon, lat, n_max=10)
    tot = a * a + b * b + c * c
    assert p.shape == (12,) and abs(p.sum() - 1.0) < 0.02
    assert abs(p[3] - a * a / tot) < 0.02 and abs(p[7] - b * b / tot) < 0.02 and abs(p[-1] - c * c / tot) < 0.02
    assert p[[0, 1, 2, 4, 5, 6, 8, 9, 10]].max() < 0.01
