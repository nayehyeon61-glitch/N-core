"""Sub-Riemannian (hypoelliptic) noise: forcing only the vorticity sub-bundle still reaches every field
through the brackets of the drift, with Kolmogorov short-time scaling Var ∝ t^(2k+1)."""

import math

import torch

from ncore.dynamics import CoreState
from ncore.stochastic.forcing import FIELDS, StochasticForcing
from tests.conftest import LEVELS


def test_vorticity_noise_spreads_by_brackets_with_kolmogorov_scaling(core, ops):
    L, V, n = len(LEVELS), ops.mass.shape[0], 8
    z = lambda: torch.zeros(n, L, V)  # noqa: E731
    s = CoreState(z(), z(), core.t_ref[:, None].expand(n, L, V).clone(), z(), torch.zeros(n, V))
    sf = StochasticForcing(core, L, fields=("zeta",))
    sf.generator = torch.Generator().manual_seed(0)
    assert set(sf.log_amp.keys()) == {"zeta"}
    tscale = {f: torch.ones(L) for f in FIELDS}
    tscale["surface"] = torch.ones(1)
    tscale["zeta"] = torch.full((L,), 1e-8 / (0.05 * 60))  # small: stays in the linear regime
    noise = lambda s, dt: sf.increment(s, dt, 3600.0, tscale)  # noqa: E731
    var = lambda x: float(((x - x.mean(0)) ** 2).mean())  # noqa: E731
    hist = []
    with torch.no_grad():
        for _ in range(12):
            s = core.integrate(s, 600.0, 1, noise=noise)
            hist.append({f: var(getattr(s, f)) for f in ("zeta", "div", "temp", "phib")})
    # one step from rest: the noise has touched ζ only
    assert hist[0]["div"] < 1e-30 and hist[0]["phib"] < 1e-15
    # then the drift carries it on: ζ —[A₀,·] (Coriolis)→ δ —[A₀,[A₀,·]] (gravity-wave terms)→ T, Φ_b
    expected = {"zeta": 1, "div": 3, "temp": 5, "phib": 5}
    for f, k in expected.items():
        slope = math.log2(hist[11][f] / hist[5][f])  # 1 h → 2 h
        assert abs(slope - k) < 0.6, (f, slope)
