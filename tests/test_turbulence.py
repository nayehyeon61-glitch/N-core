"""Two-dimensional turbulence structure on the mesh (design.md §15): the Laplace–Beltrami spectrum and the
energy-conserving Casimir (enstrophy) dissipation."""

import numpy as np
import torch

from ncore.manifold.spectra import ModalSpectrum, spectral_slope


def _fields(mesh, ops64, seed=0):
    g = torch.Generator().manual_seed(seed)
    V = mesh.n_vertices
    psi = torch.randn(2, V, generator=g, dtype=torch.float64) * 1e7
    psi = ops64.inverse_laplacian(ops64.inverse_laplacian(ops64.laplacian(psi)) * 1e-12)  # redden
    psi = psi / psi.abs().max() * 3e7
    q = ops64.laplacian(psi) + 2 * 7.292e-5 * torch.tensor(np.sin(mesh.lat), dtype=torch.float64)
    return psi, q


def test_spectrum_parseval_and_multiplets(mesh, ops64):
    sp = ModalSpectrum(ops64)
    cnt = np.bincount(sp.degree)
    assert all(cnt[n] == 2 * n + 1 for n in range(13))  # spherical-harmonic multiplets of the discrete Laplacian
    psi, _ = _fields(mesh, ops64)
    chi = psi.flip(-1) - psi.flip(-1).mean()
    zeta, div = ops64.laplacian(psi), ops64.laplacian(chi)
    ke = 0.5 * ((psi * ops64.stiffness(psi)).sum(-1) + (chi * ops64.stiffness(chi)).sum(-1)) / sp.area
    assert torch.allclose(sp.kinetic(zeta, div).sum(-1), ke, rtol=1e-9)
    assert torch.allclose(sp.enstrophy(zeta).sum(-1), 0.5 * ops64.integrate(zeta**2) / sp.area, rtol=1e-9)


def test_spectral_slope_recovers_power_law():
    n = np.arange(40, dtype=float)
    e = np.concatenate([[0.0], n[1:] ** -3.0])
    assert abs(spectral_slope(e, 8, 30) + 3) < 1e-9


def test_casimir_dissipation_conserves_energy_and_mass_and_dissipates_enstrophy(mesh, ops64):
    psi, q = _fields(mesh, ops64)
    for k_max in (None, 1e6):
        d = ops64.casimir_dissipation(psi, q, 3600.0, k_max)
        dE = ops64.integrate(psi * d)  # dE/dt = −∫ψ ∂ζ/∂t: zero to round-off
        dZ = ops64.integrate(q * d)  # d/dt ½∫q² ≤ 0
        dM = ops64.integrate(d)
        scale = ops64.integrate(psi.abs() * d.abs())
        assert (dE.abs() < 1e-12 * scale).all()
        assert (dZ < 0).all()
        assert (dM.abs() < 1e-12 * ops64.integrate(d.abs())).all()


def test_casimir_dissipation_vanishes_on_steady_states(mesh, ops64):
    # q = aψ + b ⇒ u·∇q = 0 on every face: Arnold-steady flows (q a function of ψ) are left untouched
    psi, _ = _fields(mesh, ops64)
    d = ops64.casimir_dissipation(psi, 3e-12 * psi + 1e-4, 3600.0)
    assert d.abs().max() < 1e-12 * ops64.casimir_dissipation(psi, ops64.laplacian(psi), 3600.0).abs().max()


def test_transfer_sums_to_zero(mesh, ops64):
    sp = ModalSpectrum(ops64)
    psi, _ = _fields(mesh, ops64)
    zeta = ops64.laplacian(psi)
    te, tz = sp.transfer(ops64, zeta)
    scale_e = sp.transfer(ops64, zeta)[0].abs().sum(-1)
    assert (te.sum(-1).abs() < 1e-9 * scale_e).all()
    assert (tz.sum(-1).abs() < 1e-9 * tz.abs().sum(-1)).all()
    pi = ModalSpectrum.flux(te.numpy())
    assert np.allclose(pi[..., -1], 0) and np.allclose(pi[..., 0], -te[..., 0].numpy())


def test_lorenz_energetics_transfers_conserve(mesh, ops64):
    """Saltzman / Boer–Shepherd budget terms: the rotational transfers of K and A only redistribute (Σ_n = 0)."""
    sp = ModalSpectrum(ops64)
    psi, _ = _fields(mesh, ops64)
    L = 3
    zeta = torch.stack([ops64.laplacian(psi) * (1 + 0.2 * k) for k in range(L)], -2)  # [2, L, V]
    div = 0.1 * zeta.flip(-1)
    lat = torch.tensor(mesh.lat, dtype=torch.float64)
    temp = torch.stack([250 + 20 * torch.cos(lat) ** 2 + 1e-6 * psi[b] for b in range(2)])[:, None].repeat(1, L, 1)
    p = np.array([25000.0, 50000.0, 85000.0])
    en = sp.energetics(ops64, zeta, div, temp, p, np.array([1.4e-3, 5e-4, 5e-4]))
    for k in ("I", "M"):
        scale = en[k].abs().sum(-1)
        assert (en[k].sum(-1).abs() < 1e-8 * scale).all(), k
    assert (en["A"] >= 0).all() and (en["K"] >= 0).all()
    # conversion = amplitude × amplitude × cospectral correlation: |r_n| ≤ 1 (Cauchy–Schwarz per n)
    cA = torch.as_tensor(287.05 / (p * np.array([1.4e-3, 5e-4, 5e-4])))[:, None]
    ab = torch.sqrt(2 * en["W"] * 2 * en["A"] / cA) * torch.as_tensor(287.05 / p)[:, None]
    assert (en["C"].abs() <= ab * (1 + 1e-9) + 1e-30).all() and float(en["W"].sum()) > 0
