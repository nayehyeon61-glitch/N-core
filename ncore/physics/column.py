"""Column physics on the fibres of the σ core: textbook parameterizations in flux form.

Geometry. The model atmosphere is the trivial bundle E = S² × [0, 1]_σ. The dynamical core moves the state along
the base S² (advection, pressure gradient, Coriolis: the DEC operators of ``ncore.manifold``); the physics acts on
each fibre (column) separately and never couples two vertices. Every process here is written as the divergence of
a vertical flux on the fibre, carried on the layer boundaries of the Simmons–Burridge grid,

    m_k dX_k/dt = F_{k+½} − F_{k−½},        m_k = Δp_k / g,

so the fibre integral Σ m_k dX_k/dt = F_surface − F_top is a boundary term (Stokes' theorem on the fibre) and the
column budgets close to round-off. The boundary of E is the surface S² × {1} and the top S² × {0}: surface fluxes
of momentum, heat and water and the radiative fluxes enter only there. Dry-air mass is not changed (the dry-mass
Noether charge of §13 holds), and the processes are applied after each dynamical sub-step (Lie–Trotter splitting,
exp(Δt X_phys) ∘ exp(Δt X_dyn)).

Processes (references: Satoh, *Atmospheric Circulation Dynamics and General Circulation Models*, 2nd ed.;
Wallace & Hobbs, *Atmospheric Science*, 2nd ed.):

1. surface layer: neutral bulk formulas τ = ρC_D|v|v, H = ρc_pC_H|v|(θ_s − θ_1), E = ρC_Eβ|v|(q_s(T_s) − q_1),
   C = (k / ln(z_1/z_0))² (Satoh 11.3.3, eq. 11.3.15–18; W&H 9.3);
2. boundary layer: K-profile diffusion K = k u_* z (1 − z/h)² of momentum, dry static energy s = c_pT + Φ and q,
   implicit in time (Satoh 11.2.2, 11.3.4);
3. moist convection: simplified Betts–Miller relaxation to the pseudo-adiabat of the lowest-layer parcel with
   relative humidity RH_c, enthalpy conserving (Satoh 14.5.2, 15.2; Frierson 2007, J. Atmos. Sci. 64);
4. large-scale condensation: saturation adjustment at p = σpₛ (``ncore.dynamics.moisture``);
5. radiation: gray two-stream longwave dU/dτ = U − σT⁴, dD/dτ = σT⁴ − D (Satoh 10.6, eq. 10.6.7–8; W&H 4.5) with
   an optical depth from well-mixed gases and water vapour, dτ = (a + b q) dp/p₀ (Byrne & O'Gorman 2013, J. Clim.
   26), and daily-mean insolation absorbed with τ_sw = τ_s0 (p/pₛ)² (O'Gorman & Schneider 2008).

The surface temperature T_s is a boundary condition (held at its initial value, as SST is in NWP).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import torch
from torch import nn

from ncore.dynamics.moisture import LATENT_HEAT, q_sat, saturation_adjustment
from ncore.dynamics.primitive import CP_DRY, GRAVITY, KAPPA, R_DRY

STEFAN_BOLTZMANN = 5.670374e-8
R_VAPOR = 461.5
SOLAR_CONSTANT = 1361.0
VON_KARMAN = 0.4


@dataclass
class ColumnOptions:
    surface: bool = True  # bulk surface fluxes + boundary-layer diffusion
    bl_scalars: bool = True  # also exchange heat and water with the surface and mix them (False: momentum only)
    bl_water: bool = True  # with bl_scalars: also the water flux (False: sensible heat only, q is only mixed)
    # "mixed": the surface heat and water fluxes decrease linearly to zero at the mixed-layer top h, so they warm
    # and moisten the whole layer uniformly (Satoh 15.4; the daytime convective layer that a daily mean averages);
    # "diffusive": they enter the lowest layer and spread only by the (stability-limited) K diffusion
    flux_profile: str = "mixed"
    mixed_depth: float = 1000.0  # m
    convection: bool = True  # simplified Betts–Miller
    condensation: bool = True  # large-scale saturation adjustment
    radiation: bool = True  # gray two-stream longwave + absorbed insolation
    z0_ocean: float = 2e-4  # roughness length (m)
    z0_land: float = 0.1
    # constants below are set so that the global-mean fluxes on ERA5 2016 states match the textbook budget
    # (W&H fig. 4.34 / Satoh 12.2: OLR ≈ 239, surface LW down ≈ 340, SW absorbed in the atmosphere ≈ 78,
    # latent ≈ 80 W/m²); see docs/design.md §14
    beta_land: float = 0.2  # evaporation efficiency over land (soil moisture), 1 over the ocean
    skin_ocean: float = 0.5  # T_s = t2m + offset (K): the sea surface is a little warmer than the 2 m air
    skin_land: float = 0.0
    ri_stable: float = 5.0  # stability function f(Ri) = 1/(1 + c Ri)² for Ri > 0, (1 − 16 Ri)^½ for Ri < 0
    gust: float = 1.0  # m/s added in quadrature to |v₁|
    pbl_depth: float = 1500.0  # m, height of the K profile
    k_min: float = 0.0  # background diffusivity (m²/s)
    tau_conv_h: float = 2.0  # Betts–Miller relaxation time
    rh_conv: float = 0.7  # relative humidity of the convective reference profile
    entrainment: float = 2e-4  # 1/m: the plume mixes in environmental air, dh_p/dz = −ε (h_p − h_env) (Satoh 15.3)
    conv_subcloud: bool = True  # relax the sub-cloud layer too (Frierson 2007): convection then removes the
    #                             boundary-layer moisture that the surface flux supplies
    lw_a: float = 1.2  # dτ = (a + b q) dp / p0 (Byrne & O'Gorman use a = 0.87, b = 1998 without clouds)
    lw_b: float = 1000.0
    lw_p0: float = 1.0e5
    sw_tau0: float = 0.4
    albedo: float = 0.3  # planetary (cloud) albedo applied to the insolation at the top
    # Held & Suarez (1994) forcing: Newtonian relaxation of T to a zonally symmetric radiative-convective equilibrium
    # T_eq(φ, p) with k_T = k_a + (k_s − k_a) max(0, (σ − σ_b)/(1 − σ_b)) cos⁴φ; Rayleigh friction k_f in σ > σ_b.
    # The relaxation is the APE generation G = c_p γ T'(T_eq − T) k_T that drives the Lorenz cycle (design.md §16)
    newtonian: bool = False
    hs_ka_days: float = 40.0
    hs_ks_days: float = 4.0
    hs_dty: float = 60.0  # K, equator-to-pole contrast of T_eq
    hs_dthz: float = 10.0  # K, static stability of T_eq
    hs_sigma_b: float = 0.7
    rayleigh_kf_days: float = 0.0  # 1/k_f in days; 0 = off (HS use 1 day)
    # boundary conditions of the long range (design.md §34). ``hs_lat_power``: the near-surface coupling k_s acts with
    # cos^p φ (4 = Held & Suarez: the high latitudes are nearly free; 0 = the same coupling to the surface state at
    # every latitude). ``top_relax_days`` > 0: an absorbing layer under the lid, k_T += (σ_t − σ)/σ_t / τ_top in
    # σ < σ_t = ``top_relax_sigma`` (the lid at σ = 0 reflects the planetary waves that should leave upward)
    hs_lat_power: float = 4.0
    hs_ocean_only: bool = False  # the near-surface coupling acts with the ocean fraction (the surface with memory)
    top_relax_days: float = 0.0
    top_relax_sigma: float = 0.15
    # dry convective adjustment (Manabe & Strickler 1964): adjacent layers whose potential temperature decreases
    # upward are mixed to one θ, the enthalpy of the pair unchanged. Without it the core has nothing that removes a
    # static instability: inverted layer pairs appear in the equatorial upper troposphere and, on thinner layers,
    # grow until a column blows up (design.md §34.4)
    dry_adjustment: bool = False
    dry_adjustment_sweeps: int = 4
    dry_adjustment_above: float = 1.0  # only layers with their middle above this σ: the air next to the ground is unstable in nature too
    # reference state of the relaxation: "hs" = the idealised T_eq above; "climatology" = the day-of-year mean
    # temperature of the training years (an open thermodynamic port, design.md §18): it supplies the planetary
    # APE generation of the real seasonal state; needs bc["t_ref_p"] [B, Lp, V] on the pressure levels bc["ln_p"]
    newtonian_ref: str = "hs"
    # first law for the irreversible momentum exchange (Gay-Balmaz 2019; Gay-Balmaz & Yoshimura 2019): the kinetic
    # energy that friction removes reappears as heat where it is dissipated, each term ≥ 0 (second law), design.md §17
    dissipative_heating: bool = False
    # rain process (Gay-Balmaz 2019, §3): condensate falls at its terminal velocity, so the drag it exerts converts its
    # potential energy into heat of the air it falls through (Pauluis, Balaji & Held 2000); with the phase-change
    # entropy production R_v ln(q/q_s) per kg condensed as a diagnostic
    rain_friction: bool = False
    # drag of the orography the mesh does not resolve (``ncore.physics.orodrag``, design.md §49): blocking of the
    # low-level flow below the blocking height + the stress of the stationary gravity waves it launches (Lott &
    # Miller 1997); ``oro_blocking`` = C_d, ``oro_gwd`` scales the wave stress, both 0 = off
    oro_blocking: float = 0.0
    oro_gwd: float = 0.0
    oro_path: str = "data/orography/era5_0p25_orography.npz"
    oro_hnc: float = 0.5
    oro_frc: float = 0.5
    oro_tofd: float = 0.0  # turbulent orographic form drag of the 2–20 km relief (Beljaars et al. 2004), scale; 0 = off
    # where the Held–Suarez weights k_T(σ) and the absorbing layer read σ: "nominal" = the layer's nominal σ (η on
    # hybrid layers); "pressure" = its actual p/pₛ, as Held & Suarez define it (the same on σ layers; over high terrain
    # the hybrid layers sit at other p/pₛ, design.md §49)
    kt_sigma: str = "nominal"
    # damping of the planetary-scale temperature anomaly (degrees n ≤ ``planetary_damping_nmax`` of the mesh
    # Laplacian's eigenmodes, n = 0 included) toward the reference of the Newtonian relaxation, on the layers below
    # σ = 0.15: the effective thermal damping of planetary waves in the analyses is ~2 days in the troposphere
    # (Haklander et al. 2006, ACP 6), far faster than radiation, as convection and other heat transports act on them
    # (design.md §49). 0 = off
    planetary_damping_days: float = 0.0
    planetary_damping_nmax: int = 5
    # what the climatological reference of ``newtonian_ref="climatology"`` holds on the pressure levels below the
    # climatological surface (read by ``ncore.forecast.Forecaster`` when it builds the reference): "era5" = ERA5's
    # below-ground extrapolation as stored (a standard lapse rate down from the lowest model level: over the Antarctic
    # plateau 6–8 K warmer than the real surface inversion, which the near-surface coupling of §34 then imposes as a
    # warm drift, design.md §49); "surface" = linear in ln p from the lowest level above the ground to the
    # climatological 2 m temperature at the climatological surface pressure, and that temperature below it
    clim_below_ground: str = "era5"

    @classmethod
    def from_dict(cls, d: dict | None) -> "ColumnOptions":
        return cls(**(d or {}))


def daily_insolation(lat_rad: torch.Tensor, timestamp: torch.Tensor) -> torch.Tensor:
    """Daily-mean TOA insolation (W/m²) at latitudes ``lat_rad`` [V] for UTC timestamps [B] (Berger-free
    approximation: declination and Earth–Sun distance from the day of year; W&H 2.7, Satoh 13.2)."""
    doy = ((timestamp.double() / 86400.0) % 365.2422)[:, None]  # day of the tropical year since 1 Jan (±1 day)
    gamma = 2 * math.pi * doy / 365.2422
    decl = (0.006918 - 0.399912 * torch.cos(gamma) + 0.070257 * torch.sin(gamma) - 0.006758 * torch.cos(2 * gamma)
            + 0.000907 * torch.sin(2 * gamma) - 0.002697 * torch.cos(3 * gamma) + 0.00148 * torch.sin(3 * gamma))
    dist = 1.000110 + 0.034221 * torch.cos(gamma) + 0.001280 * torch.sin(gamma) + 0.000719 * torch.cos(2 * gamma)
    phi = lat_rad.double()[None, :]
    cos_h0 = (-torch.tan(phi) * torch.tan(decl)).clamp(-1.0, 1.0)
    h0 = torch.arccos(cos_h0)
    q = SOLAR_CONSTANT / math.pi * dist * (h0 * torch.sin(phi) * torch.sin(decl)
                                           + torch.cos(phi) * torch.cos(decl) * torch.sin(h0))
    return q.clamp_min(0).float()


def _tridiag_solve(lower, diag, upper, rhs):
    """Thomas algorithm along dim −2 (levels) for [B, L, V(, C)] systems; lower[k] multiplies x[k−1]."""
    L = diag.shape[1]
    c = [None] * L
    d = [None] * L
    c[0] = upper[:, 0] / diag[:, 0]
    d[0] = rhs[:, 0] / diag[:, 0]
    for k in range(1, L):
        den = diag[:, k] - lower[:, k] * c[k - 1]
        c[k] = upper[:, k] / den
        d[k] = (rhs[:, k] - lower[:, k] * d[k - 1]) / den
    x = [None] * L
    x[L - 1] = d[L - 1]
    for k in range(L - 2, -1, -1):
        x[k] = d[k] - c[k] * x[k + 1]
    return torch.stack(x, 1)


class ColumnPhysics(nn.Module):
    """Fibre-wise physics for ``SigmaPrimitiveEquations`` with the "sb81" layers.

    ``__call__(state, dt, bc)`` returns the new state and a dict of fluxes (W/m², kg/m²/s) for budget checks;
    ``bc`` holds ``ts`` [B, V] surface temperature (K) and ``insolation`` [B, V] daily-mean TOA flux (W/m²)."""

    def __init__(self, core, lsm_mesh: torch.Tensor, options: ColumnOptions | dict | None = None):
        super().__init__()
        if core.vertical_scheme != "sb81":
            raise ValueError("column physics needs the layer boundaries of vertical_scheme='sb81'")
        self.core = core
        self.opt = options if isinstance(options, ColumnOptions) else ColumnOptions.from_dict(options)
        dtp = core.sigma.dtype
        bnd = torch.cat([torch.zeros(1, dtype=dtp), torch.cumsum(core.dsigma, 0)])
        self.register_buffer("bnd", bnd, persistent=False)
        land = lsm_mesh.to(dtp).clamp(0, 1)
        self.register_buffer("land", land, persistent=False)
        z0 = torch.exp(land * math.log(self.opt.z0_land) + (1 - land) * math.log(self.opt.z0_ocean))
        self.register_buffer("z0", z0, persistent=False)
        self.register_buffer("beta", land * self.opt.beta_land + (1 - land), persistent=False)
        self.register_buffer("lat", torch.as_tensor(core.ops.mesh.lat, dtype=dtp), persistent=False)
        self.oro = None
        self.planetary = None
        if self.opt.planetary_damping_days > 0:
            from ncore.manifold.spectra import ModalSpectrum

            spec = ModalSpectrum(core.ops)
            sel = torch.as_tensor(spec.degree <= int(self.opt.planetary_damping_nmax))
            fwd = spec.fwd[:, sel].to(dtp)  # x̂ = x @ fwd, x = x̂ @ (fwd.T / M)
            inv = (spec.fwd[:, sel].T / core.ops.mass.double().cpu()[None, :]).to(dtp)
            self.register_buffer("p_fwd", fwd, persistent=False)
            self.register_buffer("p_inv", inv, persistent=False)
            self.planetary = True
        if self.opt.oro_blocking > 0 or self.opt.oro_gwd > 0 or self.opt.oro_tofd > 0:
            from ncore.physics.orodrag import OrographicDrag, subgrid_orography

            sub = subgrid_orography(np.asarray(core.ops.mesh.xyz), self.opt.oro_path)
            self.oro = OrographicDrag(sub["std"], sub["slope"], blocking=self.opt.oro_blocking, gwd=self.opt.oro_gwd,
                                      hnc=self.opt.oro_hnc, frc=self.opt.oro_frc, std_filtered=sub["std_filtered"],
                                      tofd=self.opt.oro_tofd)

    # ------------------------------------------------------------------ helpers
    def _layers(self, temp, q, lnps):
        ps = torch.exp(lnps)  # [B, V]
        ph = self.core.interface_pressure(ps)  # [B, L+1, V] boundary pressures (σ or hybrid layers)
        p = self.core.layer_pressure(ps)  # [B, L, V]
        m = (ph[:, 1:] - ph[:, :-1]) / GRAVITY  # kg/m²
        phi = self._geopotential(temp, q, lnps)  # [B, L, V]
        return ps, ph, p, m, phi

    def _geopotential(self, temp, q, lnps):
        if getattr(self.core, "hybrid", None) is not None:
            return self.core.geopotential(temp, q, lnps=lnps)
        return self.core.geopotential(temp, q)

    def _stability(self, ri):
        """Louis-type stability function of the bulk Richardson number (Satoh 11.3.3 universal functions)."""
        stable = 1.0 / (1.0 + self.opt.ri_stable * ri.clamp_min(0)) ** 2
        unstable = torch.sqrt(1.0 - 16.0 * ri.clamp_max(0)).clamp_max(3.0)
        return torch.where(ri > 0, stable, unstable)

    def surface_temperature(self, t2m_mesh):
        return t2m_mesh + self.land * self.opt.skin_land + (1 - self.land) * self.opt.skin_ocean

    # ------------------------------------------------------------------ 1-2 surface layer + boundary layer
    def boundary_layer(self, temp, q, u, lnps, dt, ts):
        o = self.opt
        ps, ph, p, m, phi = self._layers(temp, q, lnps)
        L = temp.shape[1]
        z = (phi - self.core.orography) / GRAVITY  # height above the surface [B, L, V]
        tv = temp * (1 + 0.6078 * q)
        rho = p / (R_DRY * tv)
        z1 = z[:, -1].clamp_min(10.0)
        speed = torch.sqrt((u[:, -1] ** 2).sum(-1) + o.gust**2)  # [B, V]
        cd = (VON_KARMAN / torch.log(z1 / self.z0)) ** 2  # neutral (Satoh 11.3.18)
        # stratification: bulk Richardson numbers with virtual potential temperature θ_v = T_v (p_s/p)^κ
        thv = tv * (ps.unsqueeze(1) / p) ** KAPPA
        ts_v = ts * (1 + 0.6078 * q_sat(ts, ps) * self.beta)
        ri_s = GRAVITY * z1 * (thv[:, -1] - ts_v) / (thv[:, -1] * speed**2)
        f_s = self._stability(ri_s)
        cdm = cd * f_s
        ustar = torch.sqrt(cdm) * speed
        ds = rho[:, -1] * cdm * speed  # kg/m²/s: surface exchange "conductance" (C_H = C_E = C_D)
        # K at the internal boundaries k+½ (between layers k and k+1), height of the boundary
        zb = 0.5 * (z[:, 1:] + z[:, :-1])
        dz = (z[:, :-1] - z[:, 1:]).clamp_min(1.0)
        shear2 = ((u[:, :-1] - u[:, 1:]) ** 2).sum(-1) + 0.01 * dz  # (+ a small floor, m²/s²)
        ri = GRAVITY * dz * (thv[:, :-1] - thv[:, 1:]) / (0.5 * (thv[:, :-1] + thv[:, 1:]) * shear2)
        h = o.pbl_depth
        K = (VON_KARMAN * ustar.unsqueeze(1) * zb * (1 - zb / h).clamp_min(0) ** 2 * self._stability(ri)
             + o.k_min)
        rhob = 0.5 * (rho[:, 1:] + rho[:, :-1])
        D = rhob * K / dz  # [B, L−1, V] kg/m²/s
        zero = torch.zeros_like(D[:, :1])
        Dm = torch.cat([zero, D], 1)  # D_{k−½}
        Dp = torch.cat([D, zero], 1)  # D_{k+½}
        md = m / dt
        lower, upper = -Dm, -Dp
        diag = md + Dm + Dp
        # scalars: s = c_pT + Φ (Φ held during the step), q; bottom flux ds (X_s − X_L) implicit in X_L
        s_dry = CP_DRY * temp + phi
        s_srf = CP_DRY * ts + self.core.orography
        q_srf = q_sat(ts, ps)
        beta = self.beta
        out = {}
        bottom = torch.zeros_like(diag)
        bottom[:, -1] = 1.0

        def solve(x, cs, xs):  # cs [B, V] bottom conductance, xs surface value
            dg = diag + bottom * cs.unsqueeze(1)
            r = md * x + bottom * (cs * xs).unsqueeze(1)
            return _tridiag_solve(lower, dg, upper, r)

        if o.bl_scalars and o.flux_profile == "mixed":
            # bulk fluxes from the current lowest layer (explicit: the mixed layer's relaxation time is ~1 day)
            fs = ds * (s_srf - s_dry[:, -1])
            fq = ds * beta * (q_srf - q[:, -1]) if o.bl_water else torch.zeros_like(ds)
            # F(z) = F_s (1 − z/h)₊ on the layer boundaries; layer k gets F(z_{k+½}) − F(z_{k−½})
            zh = torch.cat([zb, torch.zeros_like(zb[:, :1])], 1)  # lower boundary height of each layer
            zt = torch.cat([z[:, :1] * 2, zb], 1)  # upper boundary height (top layer: generous)
            prof = lambda zz: (1 - zz / o.mixed_depth).clamp_min(0)  # noqa: E731
            share = prof(zh) - prof(zt)  # fraction of the surface flux deposited in each layer, Σ = 1
            share = share / share.sum(1, keepdim=True).clamp_min(1e-9)
            s_new = solve(s_dry + dt * share * fs.unsqueeze(1) / m, torch.zeros_like(ds), s_srf)
            q_new = solve(q + dt * share * fq.unsqueeze(1) / m, torch.zeros_like(ds), q_srf)
            out["sensible"], out["evaporation"] = fs, fq
        elif o.bl_scalars:
            s_new = solve(s_dry, ds, s_srf)
            q_new = solve(q, ds * beta if o.bl_water else torch.zeros_like(ds), q_srf)
            out["sensible"] = ds * (s_srf - s_new[:, -1])  # W/m² into the atmosphere
            out["evaporation"] = ds * beta * (q_srf - q_new[:, -1]) if o.bl_water else torch.zeros_like(ds)
        else:
            s_new, q_new = s_dry, q
            out["sensible"] = torch.zeros_like(ds)
            out["evaporation"] = torch.zeros_like(ds)
        # momentum: surface value 0 (drag); the three Cartesian components share the tridiagonal operator
        uc = u.permute(0, 3, 1, 2).reshape(-1, L, u.shape[2])  # [B*3, L, V]
        rep = lambda a: a.repeat_interleave(3, 0)  # noqa: E731
        dg = rep(diag + bottom * ds.unsqueeze(1))
        u_new = _tridiag_solve(rep(lower), dg, rep(upper), rep(md) * uc)
        u_new = u_new.reshape(u.shape[0], 3, L, -1).permute(0, 2, 3, 1)
        out["stress"] = ds.unsqueeze(-1) * u_new[:, -1]  # N/m², opposing the wind
        if o.dissipative_heating:
            # backward Euler: ΔKE = −dt Σ D|Δu'|² − dt d_s|u'_L|² − ½ Σ m|u' − u|², every term a positive dissipation;
            # shear dissipation at k±½ is shared by the two layers, the surface term heats the lowest layer
            e_int = D * ((u_new[:, :-1] - u_new[:, 1:]) ** 2).sum(-1) * dt  # J/m² at the internal boundaries
            heat = 0.5 * m * ((u_new - u) ** 2).sum(-1)
            heat = heat + 0.5 * (torch.cat([e_int, zero], 1) + torch.cat([zero, e_int], 1))
            heat[:, -1] = heat[:, -1] + ds * (u_new[:, -1] ** 2).sum(-1) * dt
            s_new = s_new + heat / m
            out["dissipation"] = heat.sum(1) / dt  # W/m²
            out["entropy_production_friction"] = (heat / temp).sum(1) / dt  # W/m²/K, ≥ 0
        return (s_new - phi) / CP_DRY, q_new.clamp_min(0), u_new, out

    # ------------------------------------------------------------------ 3 simplified Betts–Miller convection
    @staticmethod
    def parcel_temperature(h0, q0, phi, p, n_iter: int = 4):
        """T with c_pT + L·min(q0, q_s(T, p)) = h0 − Φ on every layer (moist static energy of the lifted parcel;
        dry adiabat below the LCL, pseudo-adiabat above). h0, q0 broadcast against phi, p."""
        target = h0 - phi
        t = (target / CP_DRY).clamp_min(150.0)  # dry estimate (a parcel lifted into the stratosphere is very cold)
        for _ in range(n_iter):
            qs = q_sat(t, p)
            sat = qs < q0
            qv = torch.where(sat, qs, q0)
            # dq_s/dT = q_s L / (R_v T²)
            dqs = torch.where(sat, qs * LATENT_HEAT / (461.5 * t**2), torch.zeros_like(t))
            f = CP_DRY * t + LATENT_HEAT * qv - target
            t = (t - f / (CP_DRY + LATENT_HEAT * dqs)).clamp_min(150.0)
        return t

    def convection(self, temp, q, lnps, dt):
        o = self.opt
        ps, ph, p, m, phi = self._layers(temp, q, lnps)
        L = temp.shape[1]
        h_env = CP_DRY * temp + phi + LATENT_HEAT * q
        z = (phi - self.core.orography.unsqueeze(-2)) / GRAVITY
        # entraining, precipitating plume from the surface layer: its moist static energy and vapour relax to the
        # environment with height; condensate falls out (vapour carried up is at most q_s of the plume)
        hk, qk = h_env[:, -1], q[:, -1]
        tps, qps, q0s = [], [], []
        for k in range(L - 1, -1, -1):
            if k < L - 1:
                mix = torch.exp(-o.entrainment * (z[:, k] - z[:, k + 1]).clamp_min(0))
                hk = h_env[:, k] + (hk - h_env[:, k]) * mix
                qk = q[:, k] + (qk - q[:, k]) * mix
            t_k = self.parcel_temperature(hk, qk, phi[:, k], p[:, k])
            q0s.append(qk)
            qk = torch.minimum(qk, q_sat(t_k, p[:, k]))
            tps.append(t_k)
            qps.append(qk)
        tp = torch.stack(tps[::-1], 1)
        qp = torch.stack(qps[::-1], 1)
        q0 = torch.stack(q0s[::-1], 1)  # plume vapour before condensation on each layer
        buoy = tp * (1 + 0.6078 * qp) - temp * (1 + 0.6078 * q)  # T_v excess of the parcel
        # cloud top: highest layer of the buoyant region connected to the lowest layer through layers that
        # are buoyant or below the LFC; take the topmost buoyant layer above which the parcel stays negative
        pos = buoy > 0
        idx = torch.arange(L, device=temp.device)[None, :, None]
        top = torch.where(pos, idx, torch.full_like(idx, L)).min(1).values  # highest buoyant layer index
        cape = (R_DRY * buoy.clamp_min(0) * (m * GRAVITY / p)).sum(1)  # ∫ R T_v' dln p
        active = (cape > 0) & (top < L - 1)
        # convective region: from the cloud top down to the surface layer (conv_subcloud, Frierson 2007), or only
        # the cloud layer above the LCL
        cloudy = (q_sat(tp, p) < q0) | torch.full_like(buoy, o.conv_subcloud, dtype=torch.bool)
        region = (idx >= top.unsqueeze(1)) & cloudy & active.unsqueeze(1)
        f = 1 - math.exp(-dt / (o.tau_conv_h * 3600))
        q_ref = o.rh_conv * q_sat(tp, p)
        dT0 = -f * (temp - tp)
        dq = -f * (q - q_ref)
        rf = region.to(temp.dtype)
        Pq = -(m * dq * rf).sum(1)  # kg/m² of condensate removed
        deep = active & (Pq > 0)
        # enthalpy conservation: shift T_ref uniformly so that ∫c_p δT dm = L P
        msum = (m * rf).sum(1).clamp_min(1e-9)
        shift = (LATENT_HEAT * Pq - CP_DRY * (m * dT0 * rf).sum(1)) / (CP_DRY * msum)
        dT = dT0 + shift.unsqueeze(1)
        use = (region & deep.unsqueeze(1)).to(temp.dtype)
        precip = torch.where(deep, Pq, torch.zeros_like(Pq)) / dt
        return temp + use * dT, (q + use * dq).clamp_min(0), {"conv_precip": precip, "cape": cape}

    # ------------------------------------------------------------------ rain process (Gay-Balmaz 2019)
    def rain_process(self, temp, q_pre, t_pre, q, lnps, dt):
        """Frictional heating by the falling condensate and the entropy production of the phase change.

        The condensate c_k = m_k (q_pre − q) formed in layer k falls at its terminal velocity (no acceleration), so
        the drag it exerts on each layer j it passes does the work g F_j Δz_j, F_j the condensate flux through the
        layer (counted from the middle of the layer where it forms). The sum is the potential energy of the
        condensate above the surface, Σ_k c_k g z_k; it reappears as heat of the air instead of leaving with the
        precipitation (first law). Re-evaporation (c < 0, the moistening of convection) reduces F.

        Phase-change entropy production: (μ_v − μ_l)/T per kg condensed is R_v ln(e/e_s) ≈ R_v ln(q/q_s), ≥ 0 for
        condensation from supersaturated air. Where the grid-box mean is subsaturated the condensation is sub-grid
        (convective plumes) and the grid-mean affinity is negative; the diagnostic reports both parts.
        """
        ps = torch.exp(lnps)
        p = self.core.layer_pressure(ps)
        m = self.core.layer_dp(ps) / GRAVITY
        c = m * (q_pre - q)  # kg/m² condensed per layer this step
        f_bot = torch.cumsum(c, 1).clamp_min(0)  # flux through the bottom of each layer (index 0 = top)
        f_top = torch.cat([torch.zeros_like(f_bot[:, :1]), f_bot[:, :-1]], 1)
        # g Δz_j / (c_p m_j) with Δz_j = m_j R T_j / p_j: heating per kg of condensate passing through the layer
        dtemp = GRAVITY * R_DRY * temp / (CP_DRY * p) * 0.5 * (f_top + f_bot)
        heat = CP_DRY * m * dtemp  # J/m²
        aff = R_VAPOR * torch.log(q_pre.clamp_min(1e-12) / q_sat(t_pre, p))  # J/kg/K
        sig = c * aff
        return temp + dtemp, {
            "rain_dissipation": heat.sum(1) / dt,  # W/m²
            "entropy_production_rain": (heat / temp).sum(1) / dt,  # W/m²/K
            "entropy_production_phase": sig.clamp_min(0).sum(1) / dt,  # grid-resolved condensation
            "entropy_production_phase_subgrid": sig.clamp_max(0).sum(1) / dt,  # condensation in subsaturated boxes
        }

    # ------------------------------------------------------------------ 5 gray radiation
    def radiation(self, temp, q, lnps, dt, ts, insolation):
        o = self.opt
        ps, ph, p, m, phi = self._layers(temp, q, lnps)
        L = temp.shape[1]
        dtau = (o.lw_a + o.lw_b * q.clamp_min(0)) * (ph[:, 1:] - ph[:, :-1]) / o.lw_p0  # [B, L, V]
        trans = torch.exp(-dtau)
        B = STEFAN_BOLTZMANN * temp**4
        # downward from the top (D = 0), upward from the surface (U = σT_s⁴)
        D = [torch.zeros_like(ps)]
        for k in range(L):
            D.append(D[-1] * trans[:, k] + B[:, k] * (1 - trans[:, k]))
        U = [STEFAN_BOLTZMANN * ts**4]
        for k in range(L - 1, -1, -1):
            U.append(U[-1] * trans[:, k] + B[:, k] * (1 - trans[:, k]))
        D = torch.stack(D, 1)  # boundaries 0..L (top → surface)
        U = torch.stack(U[::-1], 1)
        # shortwave: absorbed with τ_sw = τ_s0 (p/pₛ)², no atmospheric reflection
        s_top = (1 - o.albedo) * insolation
        S = s_top.unsqueeze(1) * torch.exp(-o.sw_tau0 * ((ph / ps.unsqueeze(1)) ** 2))  # [B, L+1, V]
        net_up = U - D - S  # net upward flux at the boundaries
        heat = (net_up[:, 1:] - net_up[:, :-1])  # W/m² absorbed by each layer
        dT = heat * dt / (CP_DRY * m)
        return temp + dT, {"olr": U[:, 0], "lw_down_srf": D[:, -1], "sw_abs_atm": s_top - S[:, -1],
                           "rad_atm": heat.sum(1)}

    # ------------------------------------------------------------------ all
    def held_suarez_teq(self, lnps):
        """T_eq(φ, p) and k_T(φ, σ) of Held & Suarez (1994) on the σ levels, [B, L, V]."""
        o = self.opt
        p = self.core.layer_pressure(torch.exp(lnps))
        sin2 = torch.sin(self.lat) ** 2
        cos2 = 1 - sin2
        teq = (315.0 - o.hs_dty * sin2 - o.hs_dthz * torch.log(p / 1e5) * cos2) * (p / 1e5) ** KAPPA
        teq = teq.clamp_min(200.0)
        ka, ks = 1 / (o.hs_ka_days * 86400), 1 / (o.hs_ks_days * 86400)
        sig = self.core.sigma[:, None] if o.kt_sigma == "nominal" else p / torch.exp(lnps).unsqueeze(-2)
        w = ((sig - o.hs_sigma_b) / (1 - o.hs_sigma_b)).clamp_min(0)
        lat_w = cos2**2 if o.hs_lat_power == 4.0 else cos2 ** (0.5 * o.hs_lat_power)
        if o.hs_ocean_only:
            lat_w = lat_w * (1 - self.land)
        kt = ka + (ks - ka) * w * lat_w
        if o.top_relax_days > 0:  # absorbing layer under the lid
            wt = ((o.top_relax_sigma - sig) / o.top_relax_sigma).clamp_min(0)
            kt = kt + wt / (o.top_relax_days * 86400)
        return teq, kt.expand_as(teq)

    def climatology_teq(self, lnps, t_ref_p, ln_p):
        """Day-of-year climatological T on the σ levels: linear in ln p from the pressure levels ln_p (ascending),
        held constant beyond the first and last level; k_T as Held & Suarez."""
        lnp = torch.log(self.core.layer_pressure(torch.exp(lnps)))  # [B, L, V]
        B, L, V = lnp.shape
        lp = ln_p.to(lnp.dtype)
        x = lnp.clamp(lp[0], lp[-1])
        i = torch.searchsorted(lp, x.reshape(-1).contiguous()).clamp(1, len(lp) - 1).reshape(B, L, V)
        w = (x - lp[i - 1]) / (lp[i] - lp[i - 1])
        t0 = t_ref_p.gather(1, i - 1)
        t1 = t_ref_p.gather(1, i)
        _, kt = self.held_suarez_teq(lnps)
        return t0 + w * (t1 - t0), kt

    def newtonian(self, temp, lnps, dt, bc=None):
        if self.opt.newtonian_ref == "climatology":
            teq, kt = self.climatology_teq(lnps, bc["t_ref_p"], bc["ln_p"])
        else:
            teq, kt = self.held_suarez_teq(lnps)
        t1 = (temp + dt * kt * teq) / (1 + dt * kt)  # implicit
        if self.planetary is not None:  # the planetary-scale anomaly, implicit
            ps = torch.exp(lnps)
            sig = self.core.layer_pressure(ps) / ps.unsqueeze(-2)
            r = dt / (self.opt.planetary_damping_days * 86400)
            an = ((t1 - teq) @ self.p_fwd) @ self.p_inv
            t1 = t1 - (r / (1 + r)) * an * (sig > 0.15).to(t1.dtype)
        m = self.core.layer_dp(torch.exp(lnps)) / GRAVITY
        return t1, {"newtonian_heating": (CP_DRY * (t1 - temp) * m).sum(1) / dt}

    def dry_adjustment(self, temp):
        """Mix statically unstable adjacent layers to a common potential temperature.

        θ = T σ^{-κ} up to the pₛ factor of the column; a pair with θ_upper < θ_lower gets θ* with
        T_u Δσ_u + T_l Δσ_l unchanged (enthalpy; in a hydrostatic column that is internal + potential energy).
        Even and odd pairs alternate, ``dry_adjustment_sweeps`` times; a stable column is returned unchanged, and so are
        the layers below ``dry_adjustment_above``.
        """
        if getattr(self.core, "hybrid", None) is not None:
            raise NotImplementedError("the dry adjustment is written for σ layers")
        pik = self.core.sigma**KAPPA
        ds = self.core.dsigma
        n = int((self.core.sigma <= self.opt.dry_adjustment_above).sum())
        for _ in range(self.opt.dry_adjustment_sweeps):
            for start in (0, 1):
                up, lo = slice(start, n - 1, 2), slice(start + 1, n, 2)
                tu, tl = temp[..., up, :], temp[..., lo, :]
                pu, pl, du, dl = pik[up, None], pik[lo, None], ds[up, None], ds[lo, None]
                unstable = tu * pl < tl * pu
                if not bool(unstable.any()):
                    continue
                th = (tu * du + tl * dl) / (pu * du + pl * dl)
                temp = temp.clone()
                temp[..., up, :] = torch.where(unstable, th * pu, tu)
                temp[..., lo, :] = torch.where(unstable, th * pl, tl)
        return temp

    def forward(self, s, dt: float, bc: dict):
        o = self.opt
        core = self.core
        temp, q, lnps = s.temp, s.q, s.lnps
        fluxes = {}
        du = None
        if o.surface:
            u = core.column_winds(s)  # [B, L, V, 3]
            temp, q, u_new, fl = self.boundary_layer(temp, q, u, lnps, dt, bc["ts"])
            du = u_new - u
            fluxes.update(fl)
        if self.oro is not None:
            u = core.column_winds(s)
            if du is not None:
                u = u + du
            ps, ph, p, m, phi = self._layers(temp, q, lnps)
            z = (phi - core.orography) / GRAVITY
            du_o, fl = self.oro(u, temp, p, ph, z, dt)
            if o.dissipative_heating:
                temp = temp - 0.5 * (((u + du_o) ** 2).sum(-1) - (u**2).sum(-1)) / CP_DRY
            du = du_o if du is None else du + du_o
            fluxes.update(fl)
        q_pre, t_pre = q, temp
        if o.convection:
            temp, q, fl = self.convection(temp, q, lnps, dt)
            fluxes.update(fl)
        if o.condensation:
            p = core.layer_pressure(torch.exp(lnps))
            q1, t1 = saturation_adjustment(q, temp, p)
            m = self.core.layer_dp(torch.exp(lnps)) / GRAVITY
            fluxes["ls_precip"] = ((q - q1) * m).sum(1) / dt
            q, temp = q1, t1
        if o.rain_friction and (o.convection or o.condensation):
            temp, fl = self.rain_process(temp, q_pre, t_pre, q, lnps, dt)
            fluxes.update(fl)
        if o.radiation:
            temp, fl = self.radiation(temp, q, lnps, dt, bc["ts"], bc["insolation"])
            fluxes.update(fl)
        if o.newtonian:
            temp, fl = self.newtonian(temp, lnps, dt, bc)
            fluxes.update(fl)
        if o.dry_adjustment:
            temp = self.dry_adjustment(temp)
        if o.rayleigh_kf_days > 0:  # Held–Suarez boundary-layer friction, implicit
            u = core.column_winds(s)
            if du is not None:
                u = u + du
            kv = ((core.sigma - o.hs_sigma_b) / (1 - o.hs_sigma_b)).clamp_min(0) / (o.rayleigh_kf_days * 86400)
            dr = -u * (dt * kv / (1 + dt * kv))[:, None, None]
            if o.dissipative_heating:  # each layer damps itself: the local kinetic-energy loss is ≥ 0
                temp = temp - 0.5 * (((u + dr) ** 2).sum(-1) - (u**2).sum(-1)) / CP_DRY
            du = dr if du is None else du + dr
        return core.column_state(s, du, temp, q, lnps), fluxes
