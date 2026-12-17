"""Drag of the orography the mesh does not resolve (design.md §49).

The 5.6° mesh (A cells ~480 km apart) keeps only the cell mean of the terrain. The rest — the Alps inside one cell,
the ridges of the Andes and of the Tibetan plateau — still stops and lifts the air, and without it the core's
low-level flow over land is too zonal and too strong, the error that the medium-range models of the 1980s carried
until they added this drag (Palmer, Shutts & Swinbank 1986, QJRMS 112; Lott & Miller 1997, QJRMS 123; the IFS
scheme of today keeps the same two parts):

1. blocking: below the blocking height Z_b the low-level flow goes around the subgrid mountains and each layer is
   slowed by the form drag of the obstacles it meets,

       D(z) = −C_d · σ/(2μ) · √((Z_b − z)/(z + μ)) · G · |U| U / 2,     Z_b = H (1 − H_nc/H_n)₊,

   H = 2μ the subgrid peak height, H_n = N H/|U| its non-dimensional height, H_nc = 0.5, G = 0.78 the shape factor
   of an isotropic obstacle (B = C of Lott & Miller with γ = 1);
2. gravity waves: the flow above Z_b goes over and launches a stationary wave with the surface stress
   τ₀ = ρ_L N_L |U_L| (H − Z_b)² σ/(4μ) G along the low-level wind; going up, the stress is kept until the wave
   saturates (Lindzen: the displacement may not exceed Fr_c U_p/N, τ_sat = ρ U_p³ Fr_c² σ/(4μN)) or meets a
   critical level (U_p ≤ 0), and each layer is decelerated by the stress it takes, du = −g Δτ/Δp along the
   low-level wind. Stress that reaches the top leaves through the lid.

The subgrid statistics come from ERA5's 0.25° surface geopotential and its own subgrid standard deviation
(``standard_deviation_of_orography``, the relief below ~5 km): within each A cell, μ² = var(h₀.₂₅) + mean(sdor²),
and σ = the root-mean-square slope of both, σ² = mean|∇h₀.₂₅|² + mean(slope_sdor²).
"""
from __future__ import annotations

import math

import numpy as np
import torch

GRAVITY = 9.80665
R_DRY = 287.04
KAPPA = 2.0 / 7.0


def subgrid_orography(xyz: np.ndarray, path: str) -> dict[str, np.ndarray]:
    """Subgrid standard deviation μ (m) and slope σ of the terrain inside the Voronoi cell of each mesh vertex
    (``xyz`` [V, 3] unit vectors) from the 0.25° ERA5 fields in ``path`` (``data/orography/era5_0p25_orography.npz``,
    written by ``scripts/orodrag_data.py``)."""
    from scipy.spatial import cKDTree

    d = np.load(path)
    lat = np.deg2rad(d["latitude"].astype(np.float64))
    lon = np.deg2rad(d["longitude"].astype(np.float64))
    h = d["geopotential_at_surface"].astype(np.float64) / GRAVITY  # [lat, lon] m
    sdor = d["standard_deviation_of_orography"].astype(np.float64)
    slor = d["slope_of_sub_gridscale_orography"].astype(np.float64)
    sflt = d["standard_deviation_of_filtered_subgrid_orography"].astype(np.float64) \
        if "standard_deviation_of_filtered_subgrid_orography" in d.files else np.zeros_like(sdor)
    # slope of the 0.25° field itself (centred differences, metres per metre)
    a = 6.371e6
    dphi = abs(lat[1] - lat[0])
    dlam = abs(lon[1] - lon[0])
    clat = np.cos(lat)[:, None]
    hy = np.gradient(h, axis=0) / (a * dphi)
    hx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * a * dlam * np.maximum(clat, 1e-3))
    grad2 = hx**2 + hy**2
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    pts = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
    w = np.broadcast_to(np.cos(lat)[:, None], h.shape).reshape(-1)
    xyz = np.asarray(xyz, np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    _, idx = cKDTree(xyz).query(pts)
    V = len(xyz)
    W = np.bincount(idx, w, V)
    W = np.where(W > 0, W, 1.0)
    mean = lambda f: np.bincount(idx, w * f.reshape(-1), V) / W  # noqa: E731
    hm = mean(h)
    var = np.maximum(mean(h**2) - hm**2, 0.0)
    mu = np.sqrt(var + mean(sdor**2))
    sig = np.sqrt(mean(grad2) + mean(slor**2))
    return {"std": mu.astype(np.float32), "slope": sig.astype(np.float32), "mean_height": hm.astype(np.float32),
            "std_filtered": np.sqrt(mean(sflt**2)).astype(np.float32),
            "std_resolved_cell": np.sqrt(var).astype(np.float32)}


class OrographicDrag(torch.nn.Module):
    """Blocking + gravity-wave drag of the subgrid orography on the column winds (see the module docstring).

    ``std`` / ``slope`` [V]: the subgrid statistics of each column. ``blocking`` and ``gwd`` scale the two parts
    (C_d = ``blocking``; the wave stress coefficient G times ``gwd``); ``hnc`` = H_nc, ``frc`` = Fr_c."""

    def __init__(self, std, slope, blocking: float = 1.0, gwd: float = 1.0, hnc: float = 0.5, frc: float = 0.5,
                 min_std: float = 10.0, shape: float = 0.78, std_filtered=None, tofd: float = 0.0):
        super().__init__()
        sflt = torch.zeros_like(torch.as_tensor(std, dtype=torch.float32)) if std_filtered is None else \
            torch.as_tensor(std_filtered, dtype=torch.float32)
        # turbulent orographic form drag (Beljaars, Brown & Wood 2004, QJRMS 130; the IFS form): the relief of 2–20 km
        # (σ_flt) drags the wind of the lowest ~2 km, ∂u/∂t = −α β C_md C_corr 2.109 a₂ e^{−(z/1500)^1.5} z^{−1.2} |U| U
        # with α β C_md C_corr = 12 · 1 · 0.005 · 0.6, a₂ = a₁ k₁^{n₁−n₂}, a₁ = σ_flt² k_flt^{−n₁} / I_H
        # (n₁ = −1.9, n₂ = −2.8, k₁ = 0.003 m⁻¹, k_flt = 0.00035 m⁻¹, I_H = 0.00102 m⁻¹)
        a1 = sflt.double() ** 2 * 0.00035**1.9 / 0.00102
        a2 = a1 * 0.003**0.9
        self.register_buffer("tofd_coef", (12 * 1 * 0.005 * 0.6 * 2.109 * a2).float(), persistent=False)
        self.tofd = float(tofd)
        std = torch.as_tensor(std, dtype=torch.float32)
        slope = torch.as_tensor(slope, dtype=torch.float32)
        self.register_buffer("mu", std.clamp_min(1.0), persistent=False)
        self.register_buffer("sig", slope.clamp_min(1e-4), persistent=False)
        self.register_buffer("active", (std > min_std).float(), persistent=False)
        self.blocking, self.gwd, self.hnc, self.frc, self.shape = float(blocking), float(gwd), float(hnc), float(frc), float(shape)

    def forward(self, u, temp, p, ph, z, dt: float):
        """u [B, L, V, 3] column winds, temp [B, L, V], p [B, L, V] layer pressures, ph [B, L+1, V] interfaces,
        z [B, L, V] layer heights above the surface (layers top → bottom). Returns du and a diagnostic dict."""
        mu, sig, act = self.mu, self.sig, self.active
        H = 2.0 * mu  # [V]
        rho = p / (R_DRY * temp)
        theta = temp * (1.0e5 / p) ** KAPPA
        dp = ph[:, 1:] - ph[:, :-1]
        # low level: the layers whose middle is below H (at least the lowest one), mass weighted
        low = (z <= H).float()
        low[:, -1] = 1.0
        wl = low * dp
        wsum = wl.sum(1)
        UL = (wl.unsqueeze(-1) * u).sum(1) / wsum.unsqueeze(-1)  # [B, V, 3]
        rhoL = (wl * rho).sum(1) / wsum
        # N over the low layer: from the lowest layer to the top of the low layer (or the layer above the lowest)
        kt = (low.flip(1).cumprod(1).sum(1) - 1).clamp_min(1).long()  # number of low layers above the lowest
        L = temp.shape[1]
        ktop = (L - 1 - kt).clamp_min(0)
        th_top = theta.gather(1, ktop.unsqueeze(1)).squeeze(1)
        z_top = z.gather(1, ktop.unsqueeze(1)).squeeze(1)
        th_b, z_b = theta[:, -1], z[:, -1]
        n2 = GRAVITY * (th_top - th_b) / (0.5 * (th_top + th_b) * (z_top - z_b).clamp_min(50.0))
        NL = n2.clamp_min(1e-6).sqrt()
        speed = torch.sqrt((UL**2).sum(-1) + 1e-2)
        e = UL / speed.unsqueeze(-1)
        Hn = NL * H / speed
        Zb = (H * (1 - self.hnc / Hn)).clamp_min(0.0)  # blocking height
        # 1. blocking drag: implicit in the local wind (|U| U form, linearised in the speed)
        below = (z < Zb.unsqueeze(1)).float()
        # (clamped at a tiny positive value, not 0: the same forward, since below = 0 there, and a finite gradient
        # when the core is differentiated, design.md §59)
        fac = torch.sqrt(((Zb.unsqueeze(1) - z).clamp_min(1e-20)) / (z + mu))
        sp_k = torch.sqrt((u**2).sum(-1) + 1e-2)
        kb = self.blocking * sig / (2 * mu) * fac * self.shape * sp_k / 2 * below * act  # 1/s
        du_b = -u * (dt * kb / (1 + dt * kb)).unsqueeze(-1)
        # 2. gravity-wave stress from the part above the blocked layer
        Heff = (H - Zb).clamp_min(0.0)
        tau0 = self.gwd * self.shape * rhoL * NL * speed * Heff**2 * sig / (4 * mu) * act  # N/m²
        Up = (u * e.unsqueeze(1)).sum(-1)  # [B, L, V] wind along the low-level direction
        # N at the layers (centred θ difference, one-sided at the ends)
        dth = torch.zeros_like(theta)
        dzz = torch.zeros_like(theta)
        dth[:, 1:-1] = theta[:, :-2] - theta[:, 2:]
        dzz[:, 1:-1] = z[:, :-2] - z[:, 2:]
        dth[:, 0], dzz[:, 0] = theta[:, 0] - theta[:, 1], z[:, 0] - z[:, 1]
        dth[:, -1], dzz[:, -1] = theta[:, -2] - theta[:, -1], z[:, -2] - z[:, -1]
        Nk = (GRAVITY * dth / (theta * dzz.clamp_min(10.0))).clamp_min(1e-6).sqrt()
        tau_sat = rho * Up.clamp_min(0) ** 3 * self.frc**2 * sig / (4 * mu * Nk)
        # going up from the lowest layer above Zb: stress at the top interface of each layer
        taus = []
        tau = tau0
        for k in range(L - 1, -1, -1):
            above = (z[:, k] >= Zb).float()
            lim = torch.where(Up[:, k] > 0, tau_sat[:, k], torch.zeros_like(tau))
            new = torch.minimum(tau, lim) * above + tau * (1 - above)
            taus.append(new)
            tau = new
        tau_top = torch.stack(taus[::-1], 1)  # [B, L, V] stress through the top of layer k
        tau_bot = torch.cat([tau_top[:, 1:], tau0.unsqueeze(1)], 1)  # through its bottom (the lowest: τ₀)
        # layers below Zb take no wave stress (the wave starts at Zb): τ through their top = τ₀
        acc = -GRAVITY * (tau_bot - tau_top) / dp  # m/s² along e
        dvp = (acc * dt).clamp_min(-Up.clamp_min(0))  # never reverse the wind along e
        du_g = dvp.unsqueeze(-1) * e.unsqueeze(1)
        du = du_b + du_g
        if self.tofd > 0:  # turbulent orographic form drag, implicit in the local wind
            zz = z.clamp_min(10.0)
            kt = self.tofd * self.tofd_coef * torch.exp(-((zz / 1500.0) ** 1.5)) * zz ** (-1.2) * sp_k
            du_t = -(u + du) * (dt * kt / (1 + dt * kt)).unsqueeze(-1)
            du = du + du_t
            diag_tofd = (du_t * (dp / GRAVITY).unsqueeze(-1)).sum(1).norm(dim=-1) / dt
        diag = {} if self.tofd <= 0 else {"oro_stress_tofd": diag_tofd}
        diag.update({"oro_tau0": tau0, "oro_blocking_height": Zb,
                "oro_stress_blocking": (du_b * (dp / GRAVITY).unsqueeze(-1)).sum(1).norm(dim=-1) / dt,
                "oro_stress_gwd": -(du_g * (dp / GRAVITY).unsqueeze(-1)).sum(1).mul(e).sum(-1) / dt})
        return du, diag
