"""The adjusted spectral loss (ncore/discovery/spectral_loss.py, design.md §62.20)."""
import torch

from ncore.discovery import spectral_loss as SL


def _fields(rho, a, seed=0):
    """Per degree: a truth u and a forecast a·(ρ u + √(1 − ρ²) v) with v ⊥ u and |v| = |u| in the metric."""
    g = torch.Generator().manual_seed(seed)
    deg = torch.tensor([n for n in range(1, 7) for _ in range(2 * n + 1)])
    W = torch.rand(3, len(deg), generator=g, dtype=torch.float64) + 0.5
    u = torch.randn(2, 3, len(deg), generator=g, dtype=torch.float64)
    v = torch.randn(2, 3, len(deg), generator=g, dtype=torch.float64)
    for n in range(1, 7):
        s = deg == n
        uu = (W[:, s] * u[..., s] ** 2).sum(-1, keepdim=True)
        v[..., s] -= (W[:, s] * u[..., s] * v[..., s]).sum(-1, keepdim=True) / uu * u[..., s]
        v[..., s] *= (uu / (W[:, s] * v[..., s] ** 2).sum(-1, keepdim=True)).sqrt()
    return a * (rho * u + (1 - rho ** 2) ** 0.5 * v), u, W, deg


def test_split_without_the_adjustment_is_the_squared_error():
    X, Y, W, deg = _fields(0.6, 0.8)
    mse = (W * (X - Y) ** 2).sum()
    assert torch.allclose(SL.amse(X, Y, W, deg, adjust=False), mse, rtol=1e-9)
    assert SL.amse(X, Y, W, deg) > mse  # the forecast has less power than the truth: the adjustment costs


def test_double_penalty_squared_error_wants_damping_adjusted_error_does_not():
    rho = 0.6
    amps = torch.linspace(0.3, 1.5, 25)
    mse, adj = [], []
    for a in amps:
        X, Y, W, deg = _fields(rho, float(a))
        mse.append(float(SL.amse(X, Y, W, deg, adjust=False)))
        adj.append(float(SL.amse(X, Y, W, deg)))
    assert abs(float(amps[torch.tensor(mse).argmin()]) - rho) < 0.03   # the squared error is smallest at a = ρ
    assert abs(float(amps[torch.tensor(adj).argmin()]) - 1.0) < 0.03   # the adjusted one at the truth's amplitude
    r = SL.amplitude_ratio(*_fields(rho, 0.8), {"all": (1, 6)})["all"]
    assert abs(r["amp"] - 0.8) < 1e-3 and abs(r["coh"] - rho) < 1e-3


def test_gradient_is_finite_for_an_empty_forecast_and_an_unweighted_degree():
    X, Y, W, deg = _fields(0.5, 1.0)
    W = W.clone()
    W[:, deg == 1] = 0  # as degree 0 in the trainer's metric
    X = torch.zeros_like(X, requires_grad=True)
    SL.amse(X, Y, W, deg).backward()
    assert torch.isfinite(X.grad).all()


def test_common_component_brings_the_double_penalty_back():
    """Why the loss is taken on anomalies: with a large shared part the adjusted error's minimum returns to a = ρ."""
    rho = 0.6
    amps = torch.linspace(0.3, 1.5, 25)
    adj = []
    for a in amps:
        X, Y, W, deg = _fields(rho, float(a))
        c = 30.0 * _fields(rho, 1.0, seed=5)[1]
        adj.append(float(SL.amse(X + c, Y + c, W, deg)))
    assert abs(float(amps[torch.tensor(adj).argmin()]) - rho) < 0.1


def test_harmonic_climatology_recovers_an_annual_cycle():
    def cycle(doy):  # [N, 1, 2]: a field with an annual and a semi-annual part, and a constant one
        t = 2 * torch.pi * (torch.as_tensor(doy).double() + 0.5) / 365.25
        return torch.stack([270 + 10 * torch.cos(t) - 3 * torch.sin(2 * t), 250 + 0 * t], -1)[:, None]

    doy = torch.arange(0, 365, 3)
    g = torch.Generator().manual_seed(1)
    noisy = cycle(doy) + 0.5 * torch.randn(len(doy), 1, 2, generator=g, dtype=torch.float64)
    coef = SL.harmonic_climatology(noisy, doy)
    days = torch.tensor([10, 100, 200, 300])
    assert coef.shape == (5, 1, 2)
    assert (SL.annual_cycle(coef, days) - cycle(days)).abs().max() < 0.3  # 0.5 K noise, 122 samples, 5 unknowns
