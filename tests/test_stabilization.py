import numpy as np
import torch

from ncore.dynamics.adjustment import KAPPA, dry_adjust
from ncore.dynamics.primitive import PressurePrimitiveEquations

LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0])


def _column():
    p = torch.tensor(LEVELS, dtype=torch.float64) * 100
    ph = torch.cat([torch.zeros(1, dtype=p.dtype), 0.5 * (p[1:] + p[:-1]), p[-1:]])
    return p, ph.diff()


def test_dry_adjust_removes_instability_and_conserves():
    p, dp = _column()
    g = torch.Generator().manual_seed(0)
    T = 200 + 100 * (p / p[-1])[:, None] ** 0.5 + 15 * torch.rand(13, 50, generator=g, dtype=p.dtype)
    q = torch.rand(13, 50, generator=g, dtype=p.dtype)
    T2, q2, n = dry_adjust(T, q, p, dp, n_sweeps=100)
    assert n > 0
    th = T2 / ((p / p[-1]) ** KAPPA)[:, None]
    assert float((th[:-1] - th[1:]).min()) > -1e-6
    assert torch.allclose((T * dp[:, None]).sum(0), (T2 * dp[:, None]).sum(0), rtol=1e-12)
    assert torch.allclose((q * dp[:, None]).sum(0), (q2 * dp[:, None]).sum(0), rtol=1e-12)
    stable = T2.clone()
    T3, _, n3 = dry_adjust(stable, None, p, dp, tol=1e-3)
    assert n3 == 0 and torch.equal(T3, stable)


def test_boundary_upwind_omega():
    om = torch.tensor([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]])  # [L=3, V=2]
    o = PressurePrimitiveEquations._boundary_upwind(om)
    assert o[0].tolist() == [0.0, -1.0]  # top: only rising air (from below) advects
    assert o[1].tolist() == [2.0, -2.0]
    assert o[2].tolist() == [3.0, 0.0]  # bottom: only sinking air (from above) advects
