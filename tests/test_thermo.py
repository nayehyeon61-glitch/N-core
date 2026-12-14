"""Local available potential energy (Novak & Tailleux 2018; design.md §17)."""

import numpy as np
import torch

from ncore.physics.thermo import local_ape_density, reference_theta, sorted_reference_theta

P = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000], dtype=np.float64) * 100


def _profile():
    # a stable reference: T decreasing 6.5 K/km below a 210 K tropopause
    z = -7000 * np.log(P / 1e5)
    t = np.maximum(288 - 6.5e-3 * z, 210.0)
    return torch.tensor(t)


def test_local_ape_is_positive_and_zero_for_the_reference():
    t = _profile()[None, :, None].repeat(1, 1, 5)
    th = t * (1e5 / torch.tensor(P))[:, None] ** 0.2857
    w = torch.ones(5, dtype=torch.float64)
    ea, y = local_ape_density(t, P, reference_theta(th, w))
    assert float(ea.max()) < 1.0  # J/kg: the reference state itself holds no APE
    pert = torch.linspace(-3, 3, 5, dtype=torch.float64)
    t2 = t + pert
    th2 = t2 * (1e5 / torch.tensor(P))[:, None] ** 0.2857
    ea2, y2 = local_ape_density(t2, P, reference_theta(th2, w))
    assert (ea2 >= 0).all() and float(ea2.max()) > 1.0
    assert (torch.sign(y2[0, 6:10, 0]) == -1).all() and (torch.sign(y2[0, 6:10, -1]) == 1).all()  # cold / warm


def test_local_ape_small_amplitude_matches_the_quadratic_form():
    """E_a → R T'²/(2 p s) with s = κT/p − ∂T/∂p for small T' (N&T eq. 16; Lorenz 1955)."""
    t = _profile()
    tt = torch.stack([t - 0.5, t + 0.5], -1)[None]  # two columns, ±0.5 K about the mean
    th = tt * (1e5 / torch.tensor(P))[:, None] ** 0.2857
    ea, _ = local_ape_density(tt, P, reference_theta(th, torch.ones(2, dtype=torch.float64)))
    s = 0.2857 * t.numpy() / P - np.gradient(t.numpy(), P)
    quad = 287.05 * 0.25 / (2 * P * s)
    k = slice(6, 10)  # 400–700 hPa, away from the ends of the reference column
    assert np.allclose(ea[0, k].mean(-1).numpy(), quad[k], rtol=0.25)


def test_sorted_reference_is_the_restacked_state():
    """Lorenz's rearranged reference: a horizontally uniform stable state is its own reference, and the reference
    of a perturbed state is stable (θ_r decreasing with p) and keeps the range of θ."""
    t = _profile()[None, :, None].repeat(1, 1, 6)
    th = t * (1e5 / torch.tensor(P))[:, None] ** 0.2857
    area = torch.ones(6, dtype=torch.float64)
    thr = sorted_reference_theta(th, P, area)
    assert torch.allclose(thr[0, 1:-1], th[0, 1:-1, 0], rtol=1e-6)
    pert = 4.0 * torch.sin(torch.arange(6, dtype=torch.float64))[None, None, :] * torch.ones(1, 13, 1)
    th2 = (t + pert) * (1e5 / torch.tensor(P))[:, None] ** 0.2857
    thr2 = sorted_reference_theta(th2, P, area)
    assert (thr2[0, 1:] < thr2[0, :-1]).all()
    assert float(thr2.max()) <= float(th2.max()) + 1e-9 and float(thr2.min()) >= float(th2.min()) - 1e-9
    ea, _ = local_ape_density(t + pert, P, thr2)
    assert (ea >= 0).all() and float(ea.mean()) > 0
