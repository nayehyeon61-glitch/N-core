"""Heat field: the diabatic heating of eddies that rides on their vertical motion (design.md §23).

The pure σ core is dry. Air that rises cools at the full adiabatic rate S_p ω and sinking air warms at it, so the
temperature eddies are tied to the vertical motion as in a dry atmosphere. In the real atmosphere a share ε of that
cooling is paid back by latent heat released in the rising air (Wallace & Hobbs §7.4; Schneider & Novak ch. 6, moist
convection), and in the tropics nearly all of it (weak temperature gradient, ε ≈ 1). This is what O'Gorman (2011) calls
the effective static stability of a moist atmosphere: (1 − ε) S_p in ascent.

The heat field adds, at every sub-step,

    H = −ε(φ, p, ↑/↓, land/sea) · V*,      V = κTω/p − σ̇ ∂T/∂σ   (the core's own vertical warming)

with V* its departure from the zonal mean and ε taken from a table fitted to ERA5 (scripts/heat_field_fit.py), with
separate values for rising (ω < 0) and sinking air. Its zonal mean (pₛ-weighted) is removed, so it moves heat between
the rising and sinking parts of an eddy and leaves the zonal-mean heat budget, which the climatological sources of the
core carry, untouched: ∫ c_p H pₛ dσ dA/g = 0 on every latitude ring and layer.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from ncore.dynamics.moisture import q_sat
from ncore.dynamics.primitive import GRAVITY, KAPPA


class HeatField:
    def __init__(self, core, mesh_lat, land, tables=None, gain: float = 1.0, eddy: bool = True, top_hpa: float = 100.0,
                 n_rings: int = 32, sinking: float = 1.0, rh_crit: float | None = None, table: str | None = None,
                 compensate: str = "ring", source: str | None = None, source_gain: float = 1.0,
                 source_lat=(25.0, 40.0), source_sigma=(0.15, 0.8), remap=None):
        """``core``: the σ core; ``mesh_lat`` [V] (radians); ``land`` [V] land fraction; ``tables``: dict or path
        (torch.save) with lat_edges (deg, nb+1), p_hpa (K), eps_up and eps_dn [nb, K, 2 (sea, land)] (``table``: use
        the table of that key instead, e.g. "physical"). ``sinking``: factor on ε of sinking air (0: latent heat is
        released only where air rises). ``rh_crit``: ε of rising air × clip((RH − rh_crit)/(1 − rh_crit), 0, 1), the
        condensation of moist ascent only (RH of the core's own q and T). ``source``: path of a seasonal climatology
        of ERA5's apparent heat source Q₁/c_p on pressure levels (scripts/heat_field_fit.py --q1-only), added as a
        prescribed heating × ``source_gain`` within |φ| < source_lat[0] (tapered to zero at source_lat[1]) and
        source_sigma[0] < σ < source_sigma[1] (the free troposphere: the latent heating that drives the Hadley cell);
        needs ``remap`` (lat-lon → mesh) and ``set_day(doy)`` before every step. ``compensate``: the heating's mean is
        removed on every latitude ring ("ring": eddies only) or over the whole sphere ("global": a uniform cooling of
        each layer pays for it, as radiative cooling pays for convective heating in radiative–convective balance,
        Schneider & Novak ch. 6, so the zonal-mean heating of the rising branch of the Hadley cell stays)."""
        self.src = None
        if source is not None:
            self._init_source(core, mesh_lat, source, source_gain, source_lat, source_sigma, remap)
        self.book = {}
        self.eps_up = None
        self.mass = core.ops.mass.detach().to(torch.float32)
        if tables is None:
            return
        if isinstance(tables, str):
            if not os.path.exists(tables):
                tables = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), tables)
            tables = torch.load(tables, weights_only=False)
        if table is not None:
            t = tables[table]
            tables = {**tables, "eps_up": t[:, :, 0], "eps_dn": t[:, :, 1]}
        self.tables = tables
        self.gain = float(gain)
        self.eddy = bool(eddy)
        self.sinking = float(sinking)
        self.rh_crit = None if rh_crit is None else float(rh_crit)
        if compensate not in ("ring", "global"):
            raise ValueError(f"compensate must be 'ring' or 'global', got {compensate!r}")
        self.compensate = compensate
        lat = torch.as_tensor(mesh_lat, dtype=torch.float64)
        land = torch.as_tensor(land, dtype=torch.float64).clamp(0, 1)
        dev = core.sigma.device
        # pressure of every σ level at every vertex from a standard-atmosphere surface pressure over the terrain
        zs = core.orography.detach().double().cpu() / GRAVITY
        ps = 1013.25 * torch.exp(-zs / 8000.0)  # hPa
        p = core.sigma.detach().double().cpu()[:, None] * ps[None, :]  # [L, V]
        edges = np.asarray(tables["lat_edges"], float)
        nb = len(edges) - 1
        ib = np.clip(np.searchsorted(edges, np.rad2deg(lat.numpy()), side="right") - 1, 0, nb - 1)
        ph = np.asarray(tables["p_hpa"], float)
        lnp_t = np.log(ph)

        def table_to_mesh(tab):
            tab = np.asarray(tab, float)  # [nb, K, 2]
            col = tab[ib]  # [V, K, 2]
            col = col[..., 0] * (1 - land.numpy()[:, None]) + col[..., 1] * land.numpy()[:, None]  # [V, K]
            lnp = np.log(p.numpy())  # [L, V]
            out = np.empty_like(lnp)
            for v in range(lnp.shape[1]):
                out[:, v] = np.interp(lnp[:, v], lnp_t, col[v])
            # above the table: taper linearly in ln p to zero at top_hpa (no latent heating in the stratosphere)
            top = np.log(ph.min())
            fade = np.clip((lnp - np.log(top_hpa)) / (top - np.log(top_hpa)), 0, 1)
            return torch.as_tensor(np.where(lnp < top, out * fade, out), dtype=torch.float32, device=dev)

        self.eps_up = table_to_mesh(tables["eps_up"])
        self.eps_dn = table_to_mesh(tables["eps_dn"])
        # latitude rings for the zonal mean (as the 5.625° grid)
        ring = np.clip(((np.rad2deg(lat.numpy()) + 90.0) / (180.0 / n_rings)).astype(int), 0, n_rings - 1)
        self.ring = torch.as_tensor(ring, dtype=torch.long, device=dev)
        self.n_rings = n_rings

    def _init_source(self, core, mesh_lat, path, gain, lat_band, sig_band, remap):
        if remap is None:
            raise ValueError("a heat source needs the lat-lon → mesh remap")
        if not os.path.exists(path):
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path)
        t = torch.load(path, weights_only=False)
        coef = torch.as_tensor(t["coef"], dtype=torch.float32)  # [H, K, 32, 64]
        Hn, K = coef.shape[:2]
        mesh_c = torch.stack([torch.stack([remap.scalar_to_mesh(coef[h, k]) for k in range(K)]) for h in range(Hn)])
        zs = core.orography.detach().double().cpu() / GRAVITY
        ps = 1013.25 * torch.exp(-zs / 8000.0)
        sig = core.sigma.detach().double().cpu()
        lnp = np.log((sig[:, None] * ps[None, :]).numpy())  # [L, V]
        lnp_t = np.log(np.asarray(t["p_hpa"], float))
        mc = mesh_c.double().numpy()  # [H, K, V]
        out = np.zeros((Hn, len(sig), mc.shape[-1]))
        for v in range(mc.shape[-1]):
            for h in range(Hn):
                out[h, :, v] = np.interp(lnp[:, v], lnp_t, mc[h, :, v], left=0.0, right=mc[h, -1, v])
        latd = np.rad2deg(np.asarray(mesh_lat, float))
        lw = np.clip((lat_band[1] - np.abs(latd)) / (lat_band[1] - lat_band[0]), 0, 1)
        s0, s1 = sig_band
        sw = np.clip(np.minimum((sig.numpy() - s0) / 0.05 + 0.5, (s1 - sig.numpy()) / 0.05 + 0.5), 0, 1)
        self.src = torch.as_tensor(float(gain) * out * sw[None, :, None] * lw[None, None, :], dtype=torch.float32,
                                   device=core.sigma.device)  # [H, L, V]
        self.n_harm = int(t.get("n_harm", (Hn - 1) // 2))
        self.src_now = None

    def set_day(self, doy):
        """Day of year [B] of the coming step (the prescribed heating's season)."""
        if self.src is None:
            return
        d = torch.as_tensor(doy, dtype=torch.float32).reshape(-1) + 0.5
        basis = [torch.ones_like(d)]
        for k in range(1, self.n_harm + 1):
            basis += [torch.cos(2 * np.pi * k * d / 365.25), torch.sin(2 * np.pi * k * d / 365.25)]
        self.src_now = torch.einsum("bh,hlv->blv", torch.stack(basis, 1).to(self.src.device), self.src)

    def zonal_mean(self, x, w):
        """Weighted mean over each latitude ring, broadcast back to the vertices. x, w: [..., V]."""
        shp = x.shape
        xf = (x * w).reshape(-1, shp[-1])
        wf = w.expand(shp).reshape(-1, shp[-1])
        idx = self.ring.expand_as(xf)
        num = torch.zeros(xf.shape[0], self.n_rings, dtype=x.dtype, device=x.device).scatter_add_(1, idx, xf)
        den = torch.zeros_like(num).scatter_add_(1, idx, wf)
        return (num / den.clamp_min(1e-30)).gather(1, idx).reshape(shp)

    @staticmethod
    def vertical_warming(core, s):
        """V = κTω/p − σ̇ ∂T/∂σ, the temperature tendency of the core's vertical motion (K/s), and ω/p."""
        psi, chi = core.streamfunctions(s)
        _, sdot, omega_p, _, _ = core.vertical(s, psi, chi)
        V = KAPPA * s.temp * omega_p
        if core.include_vertical_advection and core.vertical_scheme == "sb81":
            V = V + core.vertical_advection(sdot, s.temp)
        elif core.include_vertical_advection:
            V = V - sdot * core._vmat(core.Ds, s.temp)
        return V, omega_p

    def heating(self, core, s):
        """H [B, L, V] in K/s."""
        H = self.eps_heating(core, s) if self.eps_up is not None else torch.zeros_like(s.temp)
        if self.src is not None:
            if self.src_now is None:
                raise RuntimeError("HeatField.set_day(doy) must be called before stepping with a heat source")
            src = self.src_now.to(s.temp.dtype)
            if src.shape[0] != H.shape[0]:  # members of an initial state share its day
                src = src.repeat_interleave(H.shape[0] // src.shape[0], 0)
            H = H + src
        return H

    def eps_heating(self, core, s):
        V, omega_p = self.vertical_warming(core, s)
        w = (self.mass * torch.exp(s.lnps)).unsqueeze(-2)  # pₛ-weighted area
        if self.eddy:
            V = V - self.zonal_mean(V, w)
        up = self.eps_up
        if self.rh_crit is not None:
            p = core.sigma[:, None] * torch.exp(s.lnps).unsqueeze(-2)
            rh = s.q / q_sat(s.temp, p).clamp_min(1e-9)
            up = up * ((rh - self.rh_crit) / (1 - self.rh_crit)).clamp(0, 1)
        eps = torch.where(omega_p < 0, up, self.sinking * self.eps_dn)
        H = -self.gain * eps * V
        if self.compensate == "ring":
            return H - self.zonal_mean(H, w)
        return H - (H * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)

    def __call__(self, core, s, dt: float):
        H = self.heating(core, s)
        self._note("heat_rms_K_per_day", torch.sqrt((H ** 2 * self.mass).sum(-1).mean(0) / self.mass.sum()) * 86400.0)
        return type(s)(s.zeta, s.div, s.temp + dt * H, s.q, s.lnps)

    def _note(self, k, v):
        v = v.detach().double()
        b = self.book.get(k)
        self.book[k] = (v, 1) if b is None else (b[0] + v, b[1] + 1)

    def ledger(self):
        return {k: (v / n).tolist() for k, (v, n) in self.book.items()}

    def reset(self):
        self.book = {}
