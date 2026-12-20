"""The wrapper that puts a written term into NeuralGCM's learned physics (ncore.discovery.ngcm_reward), checked on
Dinosaur's state with a stand-in for the learned physics. The trained model itself is not needed (nor loaded)."""
import os
import sys

import numpy as np
import pytest

DATA = os.environ.get("NCORE_TEST_DATA", "data/era5_5p625_daily")
for var in ("NCORE_DINOSAUR", "NCORE_NEURALGCM"):
    if os.environ.get(var) and os.environ[var] not in sys.path:
        sys.path.insert(0, os.environ[var])
pytest.importorskip("jax")
pytest.importorskip("dinosaur")
pytest.importorskip("gin")
pytest.importorskip("neuralgcm")
if not os.path.exists(os.path.join(DATA, "static.npz")):
    pytest.skip("no ERA5 daily files", allow_module_level=True)


def test_replace_takes_the_learned_share_and_add_does_not():
    import jax
    import jax.numpy as jnp

    from ncore.discovery import ngcm_reward as NG
    from ncore.discovery.dino_reward import DinoReward

    R = DinoReward(DATA, n_dates=1, days=1, log=lambda *_: None)
    m = NG._modules()
    NG._register(m)
    host = NG.NgcmReward.__new__(NG.NgcmReward)
    host.m, host.data, host.st, host.window = m, DATA, np.load(os.path.join(DATA, "static.npz")), 15
    host.dates, host._helpers, host.log = R.dates, {}, lambda *_: None
    host.sim_t0 = np.array([0.0])
    aux = {m["xu"].REF_TEMP_KEY: R.ref}
    state = jax.tree.map(lambda a: a[0], R.x0)
    hz, L = R.coords.horizontal, len(R.sig)
    h = host.features_for(R.coords, R.ps, aux)
    f = h._features(state, h.tbar[0], h.lnps_bar[0])
    node, _ = R.term("Mul(c, Mul(q, omega_p))", [1.0])
    w = jnp.asarray(np.cos(np.radians(h.lat)), jnp.float32)[None, None, :]
    mean = lambda a: (a * w).sum((1, 2), keepdims=True) / (w.sum() * a.shape[1])  # noqa: E731
    b = h._evaluate(node, f, jnp.ones(L, jnp.float32)) * h.k["Ks"]
    b = hz.to_nodal(hz.to_modal(b - mean(b)))
    other = jnp.asarray(np.random.default_rng(0).normal(0, float(jnp.abs(b).mean()), b.shape), jnp.float32)
    other = hz.to_nodal(hz.to_modal(other))
    other = other - mean(other * b) / mean(b * b) * b  # what the stand-in holds beside the term's direction
    share = jnp.linspace(-2.0, 3.0, L)[:, None, None]  # the stand-in's own coefficient along the body, per layer

    def inner_module(coords, dt, physics_specs, aux_features):
        def call(inputs, memory=None, diagnostics=None, randomness=None, forcing=None):
            z = jax.tree.map(jnp.zeros_like, inputs)
            return m["pe"].State(vorticity=z.vorticity, divergence=z.divergence,
                                 temperature_variation=hz.to_modal(share * b + other),
                                 log_surface_pressure=z.log_surface_pressure, tracers=z.tracers)
        return call

    prof = np.linspace(0.5, 1.5, 13)
    out = {}
    for mode in ("replace", "add"):
        NG._TERMS["x"] = dict(node=node, prof=prof, mode=mode, zero_mean=True, host=host)
        wrap = NG._register.cls(R.coords, R.dt, R.ps, aux, inner_module=inner_module, term_id="x")
        out[mode] = np.asarray(hz.to_nodal(wrap(state).temperature_variation))
    NG._TERMS.pop("x")
    plain = NG._register.cls(R.coords, R.dt, R.ps, aux, inner_module=inner_module, term_id="none")
    base = np.asarray(hz.to_nodal(plain(state).temperature_variation))
    c = np.interp(np.linspace(0, 1, L), np.linspace(0, 1, 13), prof)
    bn, wn = np.asarray(b), np.asarray(w)
    along = lambda a: ((a * bn * wn).sum((1, 2)) / (bn * bn * wn).sum((1, 2)))  # noqa: E731  (coefficient per layer)
    learned = along(base)  # the stand-in's share as the grid holds it (the spectral truncation moves it a little)
    assert np.abs(learned - np.asarray(share).ravel()).max() < 0.2
    # replace: the learned share along the body is gone, the written coefficient stands in its place
    assert np.abs(along(out["replace"]) - c).max() < 0.02
    # add: both stay
    assert np.abs(along(out["add"]) - (learned + c)).max() < 0.02
    # and what the stand-in holds beside the body's direction is left alone
    rest = lambda a: a - along(a)[:, None, None] * bn  # noqa: E731
    rms = lambda a: float(np.sqrt((a * a).mean()))  # noqa: E731
    print("rest changed by", rms(rest(out["replace"]) - rest(base)) / rms(rest(base)))
    assert rms(rest(out["replace"]) - rest(base)) < 0.02 * rms(rest(base))
