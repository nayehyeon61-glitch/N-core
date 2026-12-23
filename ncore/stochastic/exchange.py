"""Itô energy exchange between the resolved flow and a sub-grid reservoir (design.md §21).

The deterministic core holds one energy equation: what its ∇⁴ terms remove is gone (kinetic energy) or is no longer
visible in it (available potential energy: an enthalpy-conserving diffusion of T keeps ∫c_pT dm and destroys the
part of it that could have become motion, Lorenz 1955). Here the state is augmented by a sub-grid energy
k ≥ 0 (J/kg, one value per layer and vertex), and the loss, the noise and the generation are three faces of one
exchange:

    loss         dk = (c_v ε_K + c_a ε_A) dt            ε_K: kinetic energy the (Δ+μ₁)² viscosity removes from ζ, δ
                                                         ε_A: available potential energy the ∇⁴ diffusion of T removes
    noise        dψ = P(b dW),   b ∝ √k                  a random stream function: the velocity kick ⋆d(dψ) is an
                                                         exact, divergence-free 1-form (∫dζ dA = 0 by Stokes)
    generation   dK = ⟨u, ⋆d(dψ)⟩ + ½|d(dψ)|²            Itô's formula for the quadratic K: a martingale, plus the
                 ∫½|d(dψ)|² dm = (1 − c) ∫k dm dt/τ_b     quadratic-variation 2-form dW·dW = Q dt (the Itô correction),
                                                         which is the kinetic-energy generation

W is a Q-Wiener process on the Laplace–Beltrami eigenmodes of the mesh, band-limited to total wavenumbers
``band`` (P projects the modulated increment back onto the band); b is evaluated before the increment is drawn
(non-anticipating, Euler–Maruyama), so the cross term has zero mean and the Itô term alone carries the generation.
On every layer the increment is scaled to its quadratic variation (the discrete form of dW·dW = Q dt; the scale is
even in dW, so the martingale stays one). The reservoir pays for the kick that was actually realised, martingale
part included, so along every path

    ∫∫ (K + c_p T) dm + ∫ Φₛ pₛ/g dA + ∫∫ k dm      changes only through the core's own ports,

not only in the mean (Egger 2001, "Constrained stochastic forcing": the unresolved energy E_u ≥ 0 limits what the
forcing may give; Bagaeva et al. 2024 and Jansen & Held 2014 for the prognostic sub-grid energy of ocean models).
The available-energy part of the loss is taken out of the enthalpy when it is booked (a uniform cooling of the layer,
~10⁻³ K/day), which is Lorenz's statement that a conversion to motion lowers the total potential energy.

``coherent`` = c sends that fraction of the release through a drift instead: dψ = α P_band ψ dt amplifies the band
of the flow that is there (a scale-selective negative viscosity, the deterministic backscatter of Jansen & Held), with
α solved per layer so that it adds exactly c k/τ_b dt. c = 1 is the deterministic control of the experiment: the
same energy, no noise.

``transport_h`` > 0 lets the same increment also displace the fluid (``lie``, ``transport``): the Stratonovich flow of
diffeomorphisms of Elworthy (1998) and Ikeda & Watanabe (ch. V), which carries the advected forms.

The numerics of the increments follow the model-error sampling of ensemble data assimilation (Evensen 2009):
``q = σ √Δt ω`` per step (eq. 8.10); ``memory_h`` > 0 makes the increments red in time, z_k = ρ z_{k−1} +
√(1 − ρ²) w_k (eq. 11.33, ρ from the decorrelation time as in eq. 12.3), with the per-step quadratic variation
lowered by (1 − ρ)/(1 + ρ) so that the variance a persistent flow accumulates stays that of the white case (the
long-run limit of eqs. 12.11–12.13; the rest of the generation is then carried by the cross term, which is no
longer a martingale: coloured noise is the Wong–Zakai road to the Stratonovich integral); ``members`` = M > 1
centres the increments over the M members of each initial state (Σ_members ΔW = 0, variance kept by
√(M/(M−1))), so that the ensemble mean is not kicked by the sampling error of a small ensemble.

Over orography the loss of A is not a cascade loss: a σ layer leaves its pressure surface there, the T contrast
along it is geometric, and the ∇⁴ diffusion works on it all the time (ERA5: 41 % of ε_A came from the 2.5 % of the
sphere above 2000 m, a third of it from the lowest layer; ε_K shows nothing of the kind). That part is not fed to
the reservoir: the booked ε_A is weighted by exp(−(zₛ/H)²), H = ``terrain_km``. What is not booked stays where the
deterministic core leaves it, in the enthalpy.

The reservoir is not advected, but it spreads: κ_e Δk with κ_e = ℓ²/4τ_b (``spread_km`` = ℓ, the rms distance in
the time τ_b the energy stays), the transport term of a sub-grid energy budget. Without it the reservoir sits where
the ∇⁴ terms work hardest, a few cells of the lowest layers over steep orography (1 % of the cells held a third of
it), and the noise is released there.

The reservoir is state: it lives on the module between calls (``reset()`` before a new forecast).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ncore.dynamics.primitive import CP_DRY, GRAVITY, KAPPA
from ncore.dynamics.moisture import LATENT_HEAT
from ncore.stochastic import rng

__all__ = ["ItoEnergyExchange", "DualItoExchange"]



def layer_dp(core, ps: torch.Tensor) -> torch.Tensor:
    """Δp of the layers [..., L, V]: pₛΔσ on σ layers, ΔA + ΔB pₛ on the hybrid layers (design.md §48, §51)."""
    if getattr(core, "hybrid_a", None) is None:
        return ps.unsqueeze(-2) * core.dsigma.to(ps.dtype)[:, None]
    return core.layer_dp(ps)

class ItoEnergyExchange(nn.Module):
    path_kappa: float = 0.0  # the path structure of dW is the dual core's (``DualItoExchange``)

    def __init__(self, core, tau_b_h: float = 24.0, band: tuple[int, int] = (6, 24), slope: float = 0.0,
                 coherent: float = 0.0, vertical_coherence: float = 0.75, c_visc: float = 1.0, c_ape: float = 1.0,
                 c_drag: float = 0.0, tau_heat_h: float | None = None, init: str = "equilibrium",
                 max_draw: float = 0.5, max_alpha: float = 0.1, transport_h: float = 0.0,
                 max_disp_km: float = 25.0, members: int = 1, memory_h: float = 0.0, spread_km: float = 1000.0,
                 terrain_km: float = 1.0, stability: str = "reference", release_profile: str = "layer",
                 fixed_specific: float | None = None, route: str = "kick", prefill_wm2: float = 0.0,
                 ledger: str = "rate", ape_return: str = "wind"):
        """``tau_b_h``: time the reservoir takes to give its energy back (h). ``band``: total wavenumbers of the
        noise; the energy it injects per wavenumber n is ∝ n^(−slope). ``coherent``: fraction of the release that
        amplifies the existing flow instead of kicking it at random. ``vertical_coherence``: share of the noise
        variance that is the same pattern on every layer. ``c_visc``, ``c_ape``, ``c_drag``: fractions of the
        kinetic energy lost to the ∇⁴ viscosity, of the available potential energy lost to the ∇⁴ diffusion of T,
        and of the kinetic energy lost in the column physics (surface drag) that go to the reservoir.
        ``transport_h``: τ_t (h); > 0 lets the same increment also displace the fluid, x ↦ x + τ_t ξ, a Stratonovich
        flow of diffeomorphisms that carries the advected forms (potential vorticity, θ, q; see ``lie``);
        ``max_disp_km`` caps the rms displacement of a layer in one sub-step. ``members``: number of adjacent
        batch entries that are members of one initial state; their increments are centred. ``memory_h``:
        decorrelation time of the increments (h; 0 = white in time). ``spread_km``: rms distance ℓ over which the
        reservoir spreads on its layer during τ_b (0 = it stays in the cell that fed it). ``terrain_km``: height
        scale H of the weight exp(−(zₛ/H)²) on the booked ε_A (0 = no weight: all of the loss of A is booked).
        ``tau_heat_h``: time scale of the reservoir's own dissipation to heat (None = none). ``init``:
        "equilibrium" (k = τ_b × the feed of the first state, no spin-up) or "zero". ``max_draw``: the largest
        fraction of the reservoir one kick may take (the kick is scaled down beyond it, as Egger's clipping).
        ``stability``: the static stability in Lorenz's γ = κ/(κT − ∂T/∂ln σ): "reference" = the core's reference
        profile, one γ per layer; "local" = each column's own profile at the time of the loss (design.md §42: a
        polar surface inversion is far more stable than the near-neutral lowest layer of the global mean, and its
        T contrast holds that much less available energy). Both floored at a fifth of the isothermal stability.
        ``release_profile``: how a column's reservoir is given back over its layers: "layer" = each layer its own
        (k of the layer sets the kick), "mass" = the column's reservoir by the layers' mass (the column mean of k
        sets the kick of every layer; dual core only, design.md §42). ``fixed_specific``: a control without the
        reservoir (design.md §52): every column releases as if it held this many J/kg, everywhere and always, and
        nothing is debited (with c_visc = c_ape = 0 nothing is booked either: additive noise of fixed amplitude in
        the same band, SKEB-like; dual core only). ``route``: where the release goes: "kick" = the rotational kick in
        ``band`` (as above); "pi" = no kick of its own: the reservoir is debited by its release R = k Δt/τ_b and the
        release rate (``rate``, W/m² per batch entry) drives the reservoir share of the Π field's random force
        (PiField(noise_drive=...), design.md §54: the Itô part becomes part of the law; dual core only).
        ``prefill_wm2`` (route "pi"): the reservoir starts with its climatological content, released at this rate at
        the start and decaying with τ_b (exp(−t/τ_b)) while the reservoir fed by the state fills; the reported
        ``rate`` is the sum (0 = start empty, as "zero").
        ``ledger`` (route "pi"): how the reservoir pays for the random force it drives. "rate": it is debited by its
        release R = k Δt/τ_b, the release rate sets the amplitude, and what the force actually injects is not booked
        (the energy closes only on average). "pathwise" (design.md §55): the Π field books, every sub-step and for
        every member, the energy its reservoir share of the random force puts into the flow, ⟨x, W δ⟩ + ½⟨δ, W δ⟩ in
        the law's energy metric (``debit``), and the reservoir pays exactly that (a negative injection is paid back):
        flow + reservoir is conserved by the noise on every path (stochastic GENERIC, Bᵀ∇E_total = 0). The rate is
        then the content over τ_b (no debit of its own), and ``prefill_wm2`` is real content: the reservoir starts
        with τ_b × prefill_wm2 (J/m²) spread by mass.
        ``ape_return`` (dual core, route "kick"; design.md §65.27): what the reservoir gives back for the available
        potential energy it took from the ∇⁴ diffusion of T. "wind": the rotational kick, as for the viscous loss
        (the temperature's loss becomes wind: with c_ape = c_visc = 1 two thirds of the kick). "temperature": in
        kind. The reservoir keeps count of the share of its content that the temperature fed; that share of every
        release is a band-limited temperature increment of zero layer mean (variance per total wavenumber as the
        kick's energy), its quadratic form ½ c_p γ δT′² the release; the reservoir pays the available energy the
        increment actually adds, cross term included, and the layer gets back, as uniform heat, the enthalpy the
        feed took from it. Kinetic and available energy are then each created from what each lost (WRF's SKEBS
        perturbs streamfunction and potential temperature with a backscatter rate each, Berner et al. 2011)."""
        super().__init__()
        if route not in ("kick", "pi"):
            raise ValueError(f"route must be 'kick' or 'pi', got {route!r}")
        if route == "pi" and fixed_specific is not None:
            raise ValueError("route='pi' releases the reservoir itself; fixed_specific has no reservoir")
        if ledger not in ("rate", "pathwise"):
            raise ValueError(f"ledger must be 'rate' or 'pathwise', got {ledger!r}")
        if ledger == "pathwise" and route != "pi":
            raise ValueError("ledger='pathwise' is for route='pi' (the kick already pays its own energy on every path)")
        self.route, self.ledger = route, ledger
        if ape_return not in ("wind", "temperature"):
            raise ValueError(f"ape_return must be 'wind' or 'temperature', got {ape_return!r}")
        if ape_return == "temperature" and (route != "kick" or fixed_specific is not None):
            raise ValueError("ape_return='temperature' is for route='kick' with a reservoir")
        self.ape_return = ape_return
        self._pool_a: torch.Tensor | None = None  # J per batch entry of the reservoir that the temperature fed
        self._zt: torch.Tensor | None = None  # the red-noise state of the temperature's own increment
        self._gen_t: torch.Generator | None = None  # its generator, derived from ``generator`` (whose stream is
        self._gen_t_of = None  # left as it is: the wind kick draws the same numbers with and without it)
        self._pending: torch.Tensor | None = None  # J per batch entry the Π field has injected since the last release
        self.prefill = float(prefill_wm2)
        self._prefill_left = self.prefill  # W/m² of the climatological content still being released (route "pi")
        self.rate: torch.Tensor | None = None  # the last release rate (W/m²) for route = "pi"
        self.fixed_k = None if fixed_specific is None else float(fixed_specific)
        # the attractor's controller (design.md §65.23; set by the model, dual core only): an object whose
        # ``kick_gate(n_lo, n_hi)`` gives the factor g [B, L, V] on the release of every layer and cell (None: 1).
        # What is not released stays in the reservoir.
        self.gate = None
        if stability not in ("reference", "local"):
            raise ValueError(f"stability must be 'reference' or 'local', got {stability!r}")
        if release_profile not in ("layer", "mass"):
            raise ValueError(f"release_profile must be 'layer' or 'mass', got {release_profile!r}")
        self.stability, self.release_profile = stability, release_profile
        if not 0.0 <= coherent <= 1.0 or not 0.0 <= vertical_coherence <= 1.0:
            raise ValueError("coherent and vertical_coherence must lie in [0, 1]")
        if init not in ("equilibrium", "zero"):
            raise ValueError(f"init must be 'equilibrium' or 'zero', got {init!r}")
        self.tau_b = float(tau_b_h) * 3600.0
        self.tau_heat = None if tau_heat_h is None else float(tau_heat_h) * 3600.0
        self.coherent, self.rho = float(coherent), float(vertical_coherence)
        self.c_visc, self.c_ape, self.c_drag = float(c_visc), float(c_ape), float(c_drag)
        self.init, self.max_draw, self.max_alpha = init, float(max_draw), float(max_alpha)
        self.tau_t = float(transport_h) * 3600.0
        self.max_disp = float(max_disp_km) * 1e3
        self.members, self.tau_mem = int(members), float(memory_h) * 3600.0
        if self.members < 1 or self.tau_mem < 0:
            raise ValueError("members must be ≥ 1 and memory_h ≥ 0")
        self.spread = float(spread_km) * 1e3
        zs = core.orography.double() / GRAVITY
        wt = torch.exp(-((zs / (float(terrain_km) * 1e3)) ** 2)) if terrain_km > 0 else torch.ones_like(zs)
        self.register_buffer("terrain", wt.to(core.hm_inv.dtype), persistent=False)
        self._lam: float | None = None  # largest eigenvalue of −Δ on the mesh (power iteration on first use)
        self.band = (int(band[0]), int(band[1]))
        ops = core.ops
        mu = core.hm_mu.double()
        a = float(ops.mesh.radius)
        n = torch.round((-1 + torch.sqrt(1 + 4 * mu * a * a)) / 2)
        sel = (n >= self.band[0]) & (n <= self.band[1])
        if not bool(sel.any()):
            raise ValueError(f"no Laplace–Beltrami mode in the band {band}")
        nb, mub = n[sel], mu[sel]
        # energy per total wavenumber ∝ n^(−slope): each of its 2n+1 modes gets ½ q μ ∝ n^(−slope)/(2n+1);
        # E[area-mean ½|∇W_dt|²] = ½ Σ q μ dt/|M| = dt
        q = nb ** (-float(slope)) / ((2 * nb + 1) * mub)
        q = q * 2 * float(ops.mass.double().sum()) / (q * mub).sum()
        dtype = core.hm_inv.dtype
        self.register_buffer("sqrt_q", q.sqrt().to(dtype), persistent=False)
        # a scalar with the kick's energy spectrum: the streamfunction's modes times √μ (``ape_return``)
        self.register_buffer("sqrt_mu", (mub / mub.mean()).sqrt().to(dtype), persistent=False)
        self.register_buffer("inv_band", core.hm_inv[sel].clone(), persistent=False)  # [modes, V]
        self.register_buffer("fwd_band", core.hm_fwd[:, sel].clone(), persistent=False)  # [V, modes]
        # Lorenz's quadratic available potential energy per unit mass, ½ c_p γ T'², γ = κ/(κT̄ − ∂T̄/∂ln σ)
        # (Boer & Shepherd 1983 eq. 13 on the reference profile; the stability is floored at a fifth of isothermal)
        t_ref = core.t_ref.double()
        dT = core.sigma.double() * (core.Ds.double() @ t_ref)
        gam = KAPPA / torch.maximum(KAPPA * t_ref - dT, 0.2 * KAPPA * t_ref)
        self.register_buffer("gamma", gam.to(dtype), persistent=False)
        self.register_buffer("_area", ops.mass.double().clone(), persistent=False)
        self.generator: torch.Generator | None = None
        # the reservoir: sub-grid energy of each (layer, vertex) cell per unit area, J/m² (= k pₛΔσ/g). Kept per
        # area, not per mass, so that the mass the flow moves through a cell does not change what the cell holds
        # (the reservoir is not advected; its transport by the flow is left out)
        self.pool: torch.Tensor | None = None
        self.book: dict[str, torch.Tensor] = {}
        self._z: torch.Tensor | None = None  # the red-noise state (mode coefficients of the last increment)

    # ------------------------------------------------------------------ state
    def reset(self):
        """Forget the reservoir and the budget (call before a new forecast)."""
        self.pool = None
        self.book = {}
        self._z = None
        self._pool_a, self._zt = None, None
        self.rate = None
        self._prefill_left = self.prefill
        self._pending = None
        self._zp = None
        self._mfast = None
        self._eps_col = None

    def debit(self, e: torch.Tensor):
        """Book energy (J per batch entry, float64) the Π field's reservoir share of the random force has put into the
        flow (ledger "pathwise"); the reservoir pays it at the next ``release``."""
        e = e.double()
        self._pending = e if self._pending is None or self._pending.shape != e.shape else self._pending + e

    def _note(self, name: str, val: torch.Tensor):
        self.book[name] = self.book.get(name, torch.zeros_like(val)) + val

    @staticmethod
    def _dm(core, s) -> torch.Tensor:
        """Mass of each (layer, vertex) cell, kg, float64."""
        return layer_dp(core, torch.exp(s.lnps.double())) * core.ops.mass.double() / GRAVITY

    @staticmethod
    def _mpa(core, s) -> torch.Tensor:
        """Mass per unit area of each layer, pₛΔσ/g (kg/m²), [B, L, V]."""
        return layer_dp(core, torch.exp(s.lnps)) / GRAVITY

    def energy(self, core=None, s=None) -> torch.Tensor:
        """∫∫ k dm (J), [B]."""
        return (self.pool.double() * self._area).sum((-1, -2))

    def specific(self, core, s) -> torch.Tensor:
        """k (J/kg), [B, L, V]: the reservoir per unit mass of the state ``s``."""
        return self.pool / self._mpa(core, s)

    def gamma_of(self, core, s) -> torch.Tensor:
        """Lorenz's γ = κ/(κT − ∂T/∂ln σ), [L, 1] from the reference profile or [B, L, V] from each column's own T
        (``stability``), floored at a fifth of the isothermal stability."""
        if self.stability == "reference":
            return self.gamma[:, None]
        t = s.temp.double()
        dT = core.sigma.double()[:, None] * torch.einsum("kl,blv->bkv", core.Ds.double(), t)
        return (KAPPA / torch.maximum(KAPPA * t - dT, 0.2 * KAPPA * t)).to(s.temp.dtype)

    def available_energy(self, core, s) -> torch.Tensor:
        """½ c_p γ (T_bal − layer mean)² per unit mass (J/kg), [B, L, V]: Lorenz's quadratic form on the layers."""
        tb = core.balanced_temperature(s)
        w = torch.exp(s.lnps).unsqueeze(-2) * core.ops.mass
        tp = tb - (w * tb).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        return 0.5 * CP_DRY * self.gamma_of(core, s) * tp**2

    @staticmethod
    def _positive(e: torch.Tensor, w: torch.Tensor, dims) -> torch.Tensor:
        """The positive part of e, rescaled so that Σ_dims w·out = Σ_dims w·e (0 where that total is ≤ 0): a local
        rate that is ≥ 0 everywhere and has the exact integral (e also holds the divergence of an energy flux)."""
        tot = (w * e).sum(dims, keepdim=True)
        pos = e.clamp(min=0)
        norm = (w * pos).sum(dims, keepdim=True)
        ok = (tot > 0) & (norm > 0)
        return torch.where(ok, pos * tot / torch.where(ok, norm, torch.ones_like(norm)), torch.zeros_like(e))

    # The LLM equation's loss (design.md §62.18): a callable that returns the equation's temperature tendency of the
    # last sub-step (K/s, [B, L, V]) or None, and the fraction of the available energy it removes that is booked.
    eq_source = None
    c_eq: float = 0.0

    def equation_loss(self, core, s, w: torch.Tensor):
        """ε_E ≥ 0 in W/kg, [B, L, V], or None: the available potential energy the equation G of §62 removes,
        −c_p γ T′ G in the same quadratic form as ε_A (positive part with the layer's exact net; a layer where the
        equation creates available energy on the whole books nothing). An equation that relaxes or diffuses the
        temperature contrasts is a loss like the ∇⁴ diffusion is: with ``c_eq`` it goes to the reservoir and comes
        back as the noise's generation instead of vanishing (the drift and its diffusion as one exchange)."""
        if self.c_eq <= 0 or self.eq_source is None:
            return None
        g = self.eq_source()
        if g is None or g.shape != s.temp.shape:
            return None
        tb = core.balanced_temperature(s)
        tp = tb - (w * tb).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        return self._positive(-CP_DRY * self.gamma_of(core, s) * tp * g.detach().to(tp.dtype), w, -1) * self.terrain

    def spread_pool(self, core, dt: float):
        """dk = κ_e Δk dt on every layer, κ_e = ℓ²/4τ_b: explicit steps below the positivity limit of the mesh
        Laplacian (an M-matrix on the icosahedral mesh), the energy of each layer kept to round-off."""
        if self.spread <= 0 or self.pool is None:
            return
        lap = self._laplacian(core)
        if self._lam is None:
            x = torch.randn(1, self.pool.shape[-1], generator=torch.Generator().manual_seed(0)).to(self.pool)
            for _ in range(40):
                y = lap(x)
                lam, x = float(y.norm() / x.norm()), y / y.norm()
            self._lam = 1.1 * lam
        kdt = self.spread**2 / (4 * self.tau_b) * dt
        n = max(1, int(np.ceil(kdt * self._lam)))
        tot = (self.pool.double() * self._area).sum(-1, keepdim=True)
        p = self.pool
        for _ in range(n):
            p = p + (kdt / n) * lap(p)
        p = p.clamp_min(0)
        new = (p.double() * self._area).sum(-1, keepdim=True)
        self.pool = p * torch.where(new > 0, tot / new.clamp_min(1e-300), torch.ones_like(new)).to(p.dtype)

    @staticmethod
    def _laplacian(core):
        return core.ops.laplacian

    def dissipation(self, core, s):
        """(ε_K, ε_A) ≥ 0 in W/kg, [B, L, V]: kinetic energy the viscosity of ζ, δ removes and available potential
        energy the ∇⁴ diffusion of T removes, each exact on every layer in the core's own quadratic forms (ε_A
        before the terrain weight of ``feed``)."""
        psi, chi = core.streamfunctions(s)
        f_zeta, f_div, f_temp = core.hyper_forcing(s)
        eps_k = core.viscous_heating(s, psi, chi, f_zeta, f_div).clamp_min(0)
        w = torch.exp(s.lnps).unsqueeze(-2) * core.ops.mass
        tb = core.balanced_temperature(s)
        tp = tb - (w * tb).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        # dA/dt = c_p γ T' ∂T_bal/∂t (the first variation of the quadratic A; T_bal is linear in T); on a layer
        # ∫pₛ T' (p̄/pₛ)∇⁴T dA = p̄ ∫(ΔT)² dA ≥ 0
        dtb = core.balanced_temperature(type(s)(s.zeta, s.div, f_temp, s.q, s.lnps))
        eps_a = self._positive(-CP_DRY * self.gamma_of(core, s) * tp * dtb, w, -1)
        return eps_k, eps_a

    # ------------------------------------------------------------------ loss → reservoir
    def feed(self, core, s, dt: float):
        """Book what the ∇⁴ terms remove during the coming sub-step into the reservoir (rates at its start)."""
        if core.nu <= 0 or (self.c_visc == 0 and self.c_ape == 0):
            if self.pool is None or self.pool.shape != s.zeta.shape:
                self.pool, self.book = torch.zeros_like(s.zeta), {}
            return s
        if core.hyper_heating and self.c_visc > 0:
            raise ValueError("hyper_heating already returns the viscous loss as heat: switch it off with the exchange")
        eps_k, eps_a = self.dissipation(core, s)
        eps_a = eps_a * self.terrain
        rate = self.c_visc * eps_k + self.c_ape * eps_a
        mpa = self._mpa(core, s)
        if self.path_kappa > 0:  # the column's dissipation (W/kg), the input of the path measure's fast memory
            self._eps_col = ((eps_k + eps_a) * mpa).sum(-2).detach() / mpa.sum(-2).detach()
        if self.pool is None or self.pool.shape != s.zeta.shape:
            self.book = {}
            self.pool = self.tau_b * rate * mpa if self.init == "equilibrium" else torch.zeros_like(rate)
            self.spread_pool(core, self.tau_b)  # the stationary reservoir of a steady feed is the spread one
            self._note("initial", self.energy())
        bad = ~torch.isfinite(self.pool).flatten(1).all(1)
        if bad.any():  # a sample that blew up (the forecaster carries it on as climatology): empty reservoir
            self.pool = torch.where(bad[:, None, None], torch.zeros_like(self.pool), self.pool)
        dm = self._dm(core, s)
        self.pool = self.pool + rate * dt * mpa
        self._note("fed_visc", (dm * (self.c_visc * eps_k * dt).double()).sum((-1, -2)))
        if self.c_ape > 0:
            # the available energy is still in the enthalpy (the diffusion conserves ∫c_pT dm): move it out by a
            # uniform cooling of the layer, which leaves the horizontal structure (the remaining A) untouched
            dep = self.c_ape * eps_a * dt
            w = torch.exp(s.lnps).unsqueeze(-2) * core.ops.mass
            cool = (w * dep).sum(-1, keepdim=True) / (CP_DRY * w.sum(-1, keepdim=True))
            s = type(s)(s.zeta, s.div, s.temp - cool, s.q, s.lnps)
            self._note("fed_ape", (dm * dep.double()).sum((-1, -2)))
        self.spread_pool(core, dt)
        return s

    def feed_column(self, core, s_pre, s_post):
        """Book a fraction ``c_drag`` of the kinetic energy the column physics removed (surface drag, mixing)."""
        if self.c_drag <= 0 or self.pool is None:
            return
        ke = core.ops.kinetic_energy
        e = ke(*core.streamfunctions(s_pre)) - ke(*core.streamfunctions(s_post))  # J/kg lost, either sign locally
        dm = self._dm(core, s_post)
        dep = self.c_drag * self._positive(e.double(), dm, (-1, -2))
        self.pool = self.pool + dep.to(self.pool.dtype) * self._mpa(core, s_post)
        self._note("fed_drag", (dm * dep).sum((-1, -2)))

    # ------------------------------------------------------------------ reservoir → noise → generation
    def memory_rho(self, dt: float) -> float:
        """AR(1) coefficient of the increments over a sub-step, exp(−Δt/τ) (to first order the ρ = 1 − Δt/τ of
        Evensen 2009 eq. 12.3); 0 for white noise."""
        return float(np.exp(-dt / self.tau_mem)) if self.tau_mem > 0 else 0.0

    def pattern(self, batch: int, layers: int, dt: float, step: float | None = None) -> torch.Tensor:
        """ΔW [batch, layers, V]: band-limited Q-Wiener increment with E[area-mean ½|∇ΔW|²] = dt on every layer;
        a share ``vertical_coherence`` of its variance is common to the layers. With ``members`` = M > 1 the
        increments of the M adjacent members of an initial state sum to zero. ``step`` (s): advance the red-noise
        state by that time and return it (unit variance at every step) instead of a fresh draw."""
        dtype, dev = self.inv_band.dtype, self.inv_band.device
        m = self.sqrt_q.shape[0]
        zc = rng.randn(batch, 1, m, generator=self.generator, dtype=dtype, device=dev)
        zl = rng.randn(batch, layers, m, generator=self.generator, dtype=dtype, device=dev)
        z = self.rho**0.5 * zc + (1 - self.rho) ** 0.5 * zl
        M = self.members
        if M > 1 and batch % M == 0:
            z = z.view(batch // M, M, layers, m)
            z = ((z - z.mean(1, keepdim=True)) * (M / (M - 1)) ** 0.5).reshape(batch, layers, m)
        if step is not None and self.tau_mem > 0:
            r = self.memory_rho(step)
            if self._z is not None and self._z.shape == z.shape:
                z = r * self._z + (1 - r * r) ** 0.5 * z
            self._z = z
        return (z * (self.sqrt_q * dt**0.5)) @ self.inv_band

    def release(self, core, s, dt: float):
        """Give the reservoir's share back: dψ = α P_band ψ + b ΔW, and debit the kinetic energy actually added."""
        if self.release_profile != "layer":
            raise ValueError("release_profile 'mass' is implemented for the dual core (DualItoExchange)")
        if self.fixed_k is not None:
            raise ValueError("fixed_specific is implemented for the dual core (DualItoExchange)")
        if self.route != "kick":
            raise ValueError("route='pi' is implemented for the dual core (DualItoExchange)")
        if self.ape_return != "wind":
            raise ValueError("ape_return='temperature' is implemented for the dual core (DualItoExchange)")
        if self.pool is None:
            return s
        k = self.specific(core, s)  # J/kg
        temp = s.temp
        dm = self._dm(core, s)
        if self.tau_heat is not None:  # the reservoir's own dissipation: sub-grid energy → heat, where it is
            h = k * min(dt / self.tau_heat, 1.0)
            temp, k = temp + h / CP_DRY, k - h
            self._note("heat", (dm * h.double()).sum((-1, -2)))
        frac = min(dt / self.tau_b, 1.0)
        R = k * frac  # J/kg due back in this sub-step
        ke = core.ops.kinetic_energy
        psi, chi = core.streamfunctions(s)
        k0 = ke(psi, chi)
        zero = torch.zeros_like(psi)
        dpsi = zero
        if self.coherent > 0:
            pb = (psi @ self.fwd_band) @ self.inv_band
            kb = ke(pb, zero)
            lin = ke(psi + pb, chi) - k0 - kb
            Kp, B2 = (dm * kb.double()).sum(-1), (dm * lin.double()).sum(-1)  # per layer: α²Kp + αB2 = target
            tgt = self.coherent * (dm * R.double()).sum(-1)
            disc = torch.sqrt(B2**2 + 4 * Kp * tgt)
            alpha = torch.where(B2 >= 0, 2 * tgt / (B2 + disc).clamp_min(1e-300),
                                (disc - B2) / (2 * Kp).clamp_min(1e-300))
            alpha = torch.nan_to_num(alpha).clamp(0.0, self.max_alpha)
            dpsi = dpsi + alpha[..., None].to(psi.dtype) * pb
        if self.coherent < 1:
            # b ∝ √k is known before ΔW is drawn (Itô). The modulated increment is projected back onto the band
            # (a rough b would put the kick at the grid scale, where the viscosity takes it straight back), and each
            # layer is scaled so that its quadratic variation ½|d(dψ)|² is exactly its share of the release: dW·dW
            # = Q dt holds on every step, not only in the limit. The scale is even in ΔW, so the cross term
            # ⟨u, ⋆d(dψ)⟩ keeps its zero mean.
            w = ((torch.sqrt(k.clamp_min(0)) * self.pattern(psi.shape[0], psi.shape[1], 1.0, step=dt))
                 @ self.fwd_band) @ self.inv_band
            Qw = (dm * ke(w, zero).double()).sum(-1)
            # red increments add up coherently: a persistent flow gains (1 + ρ)/(1 − ρ) times their quadratic
            # variation, so that is lowered to keep the generation at the release (Evensen 2009 eq. 12.11–12.13)
            rho_t = self.memory_rho(dt)
            tgt = (1 - self.coherent) * (1 - rho_t) / (1 + rho_t) * (dm * R.double()).sum(-1)
            scale = torch.sqrt(tgt / Qw.clamp_min(1e-300))
            dpsi = dpsi + torch.nan_to_num(scale)[..., None].to(psi.dtype) * w
        kq = ke(dpsi, zero)  # ½|d(dψ)|²: the quadratic variation
        lin = ke(psi + dpsi, chi) - k0 - kq  # ⟨u, ⋆d(dψ)⟩
        Q, Lm = (dm * kq.double()).sum((-1, -2)), (dm * lin.double()).sum((-1, -2))
        e_pool = (dm * k.double()).sum((-1, -2))
        cap = self.max_draw * e_pool
        over = (Lm + Q) > cap
        if over.any():  # the kick may not take more than the reservoir can pay: scale it, a²Q + a Lm = cap
            disc = torch.sqrt(Lm**2 + 4 * Q * cap)
            a = torch.where(Lm >= 0, 2 * cap / (Lm + disc).clamp_min(1e-300), (disc - Lm) / (2 * Q).clamp_min(1e-300))
            a = torch.where(over, torch.nan_to_num(a).clamp(0.0, 1.0), torch.ones_like(a))
            dpsi = dpsi * a[:, None, None].to(psi.dtype)
            Q, Lm = a**2 * Q, a * Lm
            self._note("limited", over.double())
        dK = Lm + Q
        # the reservoir pays what was realised, every cell in proportion to what it holds (k ≥ 0 is kept: dK ≤ cap)
        r = torch.where(e_pool > 0, 1 - dK / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
        self.pool = k * self._mpa(core, s) * r[:, None, None].to(k.dtype)
        self._note("expected", (dm * R.double()).sum((-1, -2)))
        self._note("realised", dK)
        self._note("quadratic", Q)
        out = type(s)(s.zeta + core.ops.laplacian(dpsi), s.div, temp, s.q, s.lnps)
        if self.tau_t > 0:
            out = self.transport(core, out, psi + dpsi, chi, self.tau_t * dpsi, dm)
        return out

    # ------------------------------------------------------------------ dW → TₓM → the advected forms
    def lie(self, core, s, phi):
        """−£_d of the advected quantities for the displacement field d with pₛ d = p̄ k×∇φ (φ in m², [B, L, V]).

        The noise enters the manifold through X(x): Rᵐ → TₓM, X(x)e_k = the Hamiltonian vector field of the k-th
        Laplace–Beltrami mode (Elworthy 1998 eq. 1; Ikeda & Watanabe V.1), made mass-consistent on every σ layer:
        ∇·(pₛ d) = 0. The solution flow is then a diffeomorphism of the layer that keeps its mass 2-form pₛ dA
        (so pₛ, σ̇ and ω are not touched), and the other advected forms are carried by pull-back:
            potential vorticity η/pₛ (0-form; η dA is Kelvin's circulation 2-form):   dζ = −J(p̄φ, η/pₛ)
            potential temperature θ ∝ T pₛ^(−κ) (0-form):                            dT = −pₛ^(κ−1) J(p̄φ, T pₛ^(−κ))
            specific humidity q (0-form):                                             dq = −J(p̄φ, q)/pₛ
        ∫dζ dA = 0 and ∫pₛ dq dA = 0 exactly (∫J dA = 0 by Stokes on every triangle)."""
        J = core.ops.jacobian
        ps = torch.exp(s.lnps).unsqueeze(-2)
        Psi = (core.ops.mean(ps[..., 0, :])[..., None, None]) * phi
        return (-J(Psi, (s.zeta + core.f) / ps), -(ps ** (KAPPA - 1)) * J(Psi, s.temp * ps ** (-KAPPA)),
                -J(Psi, s.q) / ps)

    def transport(self, core, s, psi, chi, phi, dm):
        """One Stratonovich step of the stochastic flow, x¹ = x⁰ − ½[£_d x⁰ + £_d(x⁰ − £_d x⁰)] (Heun: the limit of
        the symmetric sums ½(Y_i + Y_{i+1})ΔW that define the Fisk–Stratonovich integral, Ikeda & Watanabe III.1).
        Its Itô form holds the correction ½£_d£_d: for the isotropic band noise that is the eddy diffusion
        ¼E|d|²Δ of the carried forms, balanced on every path by the martingale part (∫pₛq² dA is kept to
        O(|d|⁴), where an Itô–Euler step would raise it).

        Energy: the rearranged potential vorticity has another kinetic energy; ΔK is exchanged with the reservoir
        like the kick's (stirring mostly lowers K, so the reservoir mostly receives). θ is carried at fixed pₛ, so
        no work is done and the enthalpy of a layer must not change: what the pull-back of T leaves is put back by
        a uniform shift of the layer. The rms displacement of a layer is capped at ``max_disp_km``: the energy
        the stirring sends to the reservoir comes back as a larger displacement, a loop with gain ~½(ζτ_t)²."""
        ke = core.ops.kinetic_energy
        rms = torch.sqrt(2 * core.ops.mean(ke(phi, torch.zeros_like(phi))))  # [B, L] m
        phi = phi * (self.max_disp / rms.clamp_min(self.max_disp)).unsqueeze(-1)
        a = self.lie(core, s, phi)
        pred = type(s)(s.zeta + a[0], s.div, s.temp + a[1], s.q + a[2], s.lnps)
        b = self.lie(core, pred, phi)
        dz, dT, dq = (0.5 * (x + y) for x, y in zip(a, b))
        w = torch.exp(s.lnps).unsqueeze(-2) * core.ops.mass
        dT = dT - (w * dT).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        dK = (dm * (ke(psi + core.ops.inverse_laplacian(dz), chi) - ke(psi, chi)).double()).sum((-1, -2))
        e_pool = self.energy()
        ok = dK <= self.max_draw * e_pool  # the reservoir must be able to pay; otherwise the step is not taken
        r = torch.where(ok & (e_pool > 0), 1 - dK / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
        self.pool = self.pool * r[:, None, None].to(self.pool.dtype)
        self._note("transport_k", torch.where(ok, dK, torch.zeros_like(dK)))
        self._note("transport_skipped", (~ok).double())
        m = ok[:, None, None]
        return type(s)(torch.where(m, s.zeta + dz, s.zeta), s.div, torch.where(m, s.temp + dT, s.temp),
                       torch.where(m, s.q + dq, s.q), s.lnps)

    def budget(self, core, s) -> dict[str, np.ndarray]:
        """The reservoir's ledger since ``reset`` in J/m² (global means), per sample: initial + fed_* − realised −
        transport_k − heat = pool. ``expected`` is the release k/τ_b summed over the steps, ``quadratic`` the
        realised quadratic variation (the Itô term; equal to ``expected`` for white increments), and realised −
        quadratic the cross term (a martingale for white increments)."""
        area = float(core.ops.mass.double().sum())
        counts = {"limited": "limited_steps", "transport_skipped": "transport_skipped_steps",
                  "path_limited": "path_limited_steps"}
        out = {n: (v / area).cpu().numpy() for n, v in self.book.items() if n not in counts}
        for n, name in counts.items():
            if n in self.book and float(self.book[n].sum()) > 0:
                out[name] = self.book[n].cpu().numpy()
        if self.pool is not None:
            out["pool"] = (self.energy() / area).cpu().numpy()
        return out


class PathAmplitude(nn.Module):
    """g(features) of the path structure's local amplitude (design.md §60.2): a small MLP of the memory variables of a
    column (Zwanzig's projection onto nonlinear functions of the resolved history), bounded within ±3."""

    def __init__(self, n_feat: int = 8, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, 1)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return 3.0 * torch.tanh(self.net(f.double())[..., 0] / 3.0)


class ParcelFlux(nn.Module):
    """The non-advective flux j_b through the surface of an air parcel (design.md §61; Frisius & Fraedrich, Weather
    Dynamics, eqs. 1.7–1.8 and Bjerknes' theorem 1.275): of the parcel = A's cell, its surface = A's edges, its
    material loop = B's triangle. The parcel features (the path's 9) → two diffusivities (m²/s) per column,
    K = k_max · sigmoid(out − 4) ≥ 0 (second law: a flux down the gradient; zero output ≈ 0.018 k_max): K_s for θ and q
    (a flux across the parcel surface, antisymmetric per edge so Gauss' theorem keeps ∫pₛθ and ∫pₛq exactly) and ν for
    the circulation of the loops (Bjerknes' friction ∮ f_T·dr: rotational only, the divergence is not touched)."""

    def __init__(self, n_feat: int = 9, hidden: int = 16, k_max: float = 2.0e5, energy: bool = False,
                 n_layers: int = 13, moist: bool = False, replace: bool = False, biharmonic: bool = False):
        """``energy``: the parcels are partitioned by energy intervals (design.md §61.3): three outputs K_∥ (mixing of
        q within an interval of the Lorenz reference energy, i.e. along the isentropes: it leaves the available
        potential energy alone), K_⊥ (the flux across the intervals, the only one that moves θ: diabatic, it destroys
        APE) and ν; the interval width δ_l per layer = ``dtheta_ref`` (the layer's median |Δθ| across A's edges, set at
        the first call) × exp(``log_delta``) (learned). ``moist``: the intervals of the moist energy, θ_e ≈ θ exp(L q /
        (c_p T)) (the latent part of the parcel's energy counted, the conserved variable of moist adiabatic motion), in
        place of θ; θ still moves only across them with K_⊥."""
        super().__init__()
        self.k_max, self.energy = float(k_max), bool(energy)
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, 3 if energy else 2)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if self.energy:
            self.log_delta = nn.Parameter(torch.zeros(n_layers, dtype=torch.float64))
            self.register_buffer("dtheta_ref", torch.zeros(n_layers, dtype=torch.float64))
            if moist:
                self.register_buffer("moist", torch.ones((), dtype=torch.float64))
        if biharmonic:  # §61.7: K_∥, K_⊥ in m⁴/s, flux −∇(K Δx) (Griffies–Hallberg form): scale-selective like the ∇⁴
            self.register_buffer("biharmonic", torch.ones((), dtype=torch.float64))
        if replace:  # §61.6: the share s = sigmoid(hyper_logit) of the core's ∇⁴ on T and q that stays; the rest is the parcels'
            self.hyper_logit = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.k_max * torch.sigmoid(self.net(f.double()) - 4.0)  # [..., 2 or 3]: K_s (or K_∥, K_⊥), ν (m²/s)


class DualItoExchange(ItoEnergyExchange):
    """The Itô exchange on the dual core (``ncore.dynamics.sigma_dual``, design.md §41): the reservoir sits on A's vertices
    (= B's cells, ``area_cell``), the losses are read where the dual core removes them
    and the kick is a wind on the rhombi.

        ε_K   the work of the wind's ∇⁴ on the rhombi in the core's own kinetic energy Σ_e dm_e u_e² A_e, each edge's
              share split between its two cells (the KE stencil), positive part with the exact layer integral
        ε_A   as the vertex core, with the dual core's ∇⁴ of T_bal and the cell areas of A
        kick  du = SKEW(C2V dψ): exactly divergence-free on the rhombi (DIV∘SKEW = 0), dψ the band-limited increment
              on A's cell modes; the quadratic variation and the cross term are the edge sums Σ dm_e A_e du² and
              Σ 2 dm_e A_e u du, so the reservoir pays the kinetic energy the rhombi actually gain, on every path.

    The coherent part, the transport (``transport_h``), the reservoir's own heating and the partner exchange of §40 are
    not ported (ValueError)."""

    dual = True

    def __init__(self, core, path_kappa: float = 0.0, path_band: tuple[int, int] = (1, 30), path_slope: float = 0.0,
                 path_state: str = "reservoir", path_max_disp_km: float = 50.0, path_memory_h: float = 0.0,
                 path_spectrum: str | None = None, path_taus_h: tuple = (0.0,), path_fast_h: float = 6.0,
                 parcel_flux: str | None = None, **kw):
        """``path_kappa`` (m²/s, 0 = off): the path structure of dW (design.md §60). After the kick, every sub-step
        carries the whole primitive-equation state along a random, mass-preserving displacement d = ξ∘dW: the
        stochastic flow of diffeomorphisms dX = u dt + Σ_k ξ_k∘dW_k (location uncertainty, Mémin 2014; SALT, Holm 2015)
        whose generator is the Lie derivative of the advected forms (``path_step``). ξ is barotropic (one horizontal
        field for every σ layer, the condition under which the primitive equations with transport noise are
        well posed, Agresti et al. arXiv:2512.19541) and isotropic: a streamfunction with variance per degree n set by
        ``path_band``, ``path_slope`` (displacement energy per degree ∝ n^(−slope)) and the learned log spectrum
        ``path_log_spec`` [n_max + 1] (None = flat); E[area-mean |d|²] = 4 κ dt with κ = ``path_kappa`` before the
        spectrum. ``path_state``: "reservoir" = the amplitude of a column ∝ √(k_col / k̄), the column's sub-grid energy
        against the global mean (the Itô reservoir sets where the path is rough: dW and the Itô exchange in one
        structure); "none" = the same everywhere. The kinetic energy the transport changes is paid by the reservoir
        on every path (as the kick's). ``path_max_disp_km`` caps the rms displacement of a sub-step;
        ``path_memory_h``: decorrelation time of ξ's coefficients (0 = white, the Stratonovich limit; the same as
        ``path_taus_h`` = (path_memory_h,)).
        ``path_spectrum``: a file with the learned measure (scripts/ftc/dwpinn.py: "log_spec" [n_max + 1], and
        optionally "mem_logits" [n_max + 1, K] and "amp_net", the state of a ``PathAmplitude``).

        Memory and nonlinear structure of the measure (design.md §60.2, Mori–Zwanzig: resolved dynamics = Markov term
        + memory + orthogonal noise, the memory kernel tied to the noise's covariance):
        ``path_taus_h``: the time scales of ξ's coefficients, a sum of K independent unit-variance AR(1) components
        (0 = white) mixed per degree by w = softmax(``path_mem_logits``) (None = equal weights). Each component's step
        is scaled by √((1 − r)/(1 + r)) so that every one has the same long-time eddy diffusivity κ: the memory kernel
        Σ_k w_k e^(−|t|/τ_k) is positive definite by construction and only the path's roughness changes (the
        auxiliary-variable form of a rational GLE kernel, Lei, Baker & Li 2016 PNAS).
        ``path_amp_net``: a ``PathAmplitude`` g; with it the local amplitude² is (k_col/k̄)·exp(2g(f)), normalised to an
        area mean of 1. f (``path_features``) = the memory variables (log k_col/k̄: the slow memory of the dissipation
        through the reservoir, log m/m̄: its fast memory over ``path_fast_h``, log K_col/K̄: the column's kinetic
        energy now) and the manifold's connection and the time structure of its parts (§60.3): |sin φ| = |Γ^x_ty|/2Ω,
        the rotating frame's Christoffel symbol (the Coriolis term is the connection between t and the horizontal);
        log Ro = log |ζ|/|f| at B's triangles (vorticity time against inertial time); log C = log |u| Δt/Δx at A's
        cells (the advective time of the cell against the step); log A_i/Ā (the metric of A's cell); and the nearness
        of the 12 pentagon cells, where the angle defect (the holonomy of the mesh's discrete connection, the five
        missing sixths of 2π) is concentrated."""
        super().__init__(core, **kw)
        if self.coherent > 0 or self.tau_t > 0 or self.tau_heat is not None:
            raise ValueError("DualItoExchange: coherent, transport_h and tau_heat_h are not ported")
        if path_state not in ("reservoir", "none"):
            raise ValueError(f"path_state must be 'reservoir' or 'none', got {path_state!r}")
        self.path_kappa, self.path_state = float(path_kappa), path_state
        self.path_max_disp, self.path_tau = float(path_max_disp_km) * 1e3, float(path_memory_h) * 3600.0
        self.path_log_spec: torch.Tensor | None = None
        self.path_mem_logits: torch.Tensor | None = None
        self.__dict__["path_amp_net"] = None  # not a submodule: it is learned and swapped from outside
        self.__dict__["parcel_net"] = None  # the parcel surface's non-advective flux (§61), learned outside
        if parcel_flux:
            f = torch.load(parcel_flux, weights_only=False)
            w0 = f["state"]["net.0.weight"]
            ld = f["state"].get("log_delta")
            pn = ParcelFlux(n_feat=w0.shape[1], hidden=w0.shape[0], k_max=f.get("k_max", 2.0e5), energy=ld is not None,
                            n_layers=13 if ld is None else ld.shape[0], moist="moist" in f["state"],
                            replace="hyper_logit" in f["state"], biharmonic="biharmonic" in f["state"])
            pn.load_state_dict(f["state"])
            self.set_parcel_net(pn)
        self._eady_k = None  # the two layers (~850, ~500 hPa) of the Eady feature
        if path_memory_h > 0 and tuple(path_taus_h) == (0.0,):  # one red component (the older option)
            path_taus_h = (path_memory_h,)
        self.path_taus = [float(t) * 3600.0 for t in path_taus_h]
        self.path_fast = float(path_fast_h) * 3600.0
        self._zp: list | None = None
        self._mfast: torch.Tensor | None = None
        self._eps_col: torch.Tensor | None = None
        if self.path_kappa > 0:
            if getattr(core, "hybrid", None) is not None:
                raise ValueError("path_kappa: the mass-preserving displacement is written for σ layers")
            mu = core.hm_mu.double()
            a = float(core.radius) if hasattr(core, "radius") else float(core.ops.mesh.radius)
            n = torch.round((-1 + torch.sqrt(1 + 4 * mu * a * a)) / 2)
            sel = (n >= path_band[0]) & (n <= path_band[1])
            nb, mub = n[sel], mu[sel]
            # displacement energy per degree ∝ n^(−slope), each of its 2n + 1 modes alike; Σ q μ = 4 κ |S|
            q = nb ** (-float(path_slope)) / ((2 * nb + 1) * mub)
            q = q * 4 * self.path_kappa * float(core.area_cell.double().sum()) / (q * mub).sum()
            dtype = core.hm_inv.dtype
            self.register_buffer("path_sqrt_q", q.sqrt().to(dtype), persistent=False)
            self.register_buffer("path_inv", core.hm_inv[sel].clone(), persistent=False)
            self.register_buffer("path_deg", nb.long(), persistent=False)
            if path_spectrum:
                f = torch.load(path_spectrum, weights_only=False)
                self.path_log_spec = torch.as_tensor(f["log_spec"]).to(dtype)
                if f.get("mem_logits") is not None:
                    self.path_mem_logits = torch.as_tensor(f["mem_logits"]).double()
                if f.get("amp_net") is not None:
                    w0 = f["amp_net"]["net.0.weight"]
                    net = PathAmplitude(n_feat=w0.shape[1], hidden=w0.shape[0])
                    net.load_state_dict(f["amp_net"])
                    self.set_path_amp(net)
        if getattr(core, "partner_gamma", None) is not None:
            raise ValueError("DualItoExchange: the partner exchange of §40 and the reservoir both take the ∇⁴ loss")
        self._area = core.area_cell.double().clone()

    @staticmethod
    def _laplacian(core):
        return core.lap_cells

    def _dm(self, core, s) -> torch.Tensor:
        return layer_dp(core, torch.exp(s.lnps.double())) * self._area / GRAVITY

    @staticmethod
    def _mpa_edge(core, s) -> torch.Tensor:
        """Mass per unit area of each layer on the rhombi, pₛ,e Δσ/g [B, L, E] (the dual core's kinetic energy)."""
        if getattr(core, "hybrid_a", None) is None:
            return core.C2E(torch.exp(s.lnps)).unsqueeze(-2) * core.dsigma[:, None] / GRAVITY
        return core.C2E(core.layer_dp(torch.exp(s.lnps))) / GRAVITY

    def available_energy(self, core, s) -> torch.Tensor:
        tb = core.balanced_temperature(s)
        w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell
        tp = tb - (w * tb).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        return 0.5 * CP_DRY * self.gamma_of(core, s) * tp**2

    def _edge_to_cell(self, core, s, p: torch.Tensor) -> torch.Tensor:
        """An edge density in W/m² (or J/m²) → W/kg (J/kg) on A's cells: Σ_i A_i KE(p)_i = Σ_e A_e p_e."""
        return core.KE(p) / self._mpa(core, s)

    def dissipation(self, core, s):
        f_u, f_temp = core.hyper_forcing(s)
        dm = self._dm(core, s)
        eps_k = self._edge_to_cell(core, s, -2 * self._mpa_edge(core, s) * s.u * f_u)
        eps_k = self._positive(eps_k.double(), dm, -1).to(s.u.dtype)
        w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell
        tb = core.balanced_temperature(s)
        tp = tb - (w * tb).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        dtb = core.balanced_temperature(type(s)(s.u, f_temp, s.q, s.lnps))
        eps_a = self._positive(-CP_DRY * self.gamma_of(core, s) * tp * dtb, w, -1)
        return eps_k, eps_a

    def feed(self, core, s, dt: float):
        if core.nu <= 0 or (self.c_visc == 0 and self.c_ape == 0):
            if self.pool is None or self.pool.shape != s.temp.shape:
                self.pool, self.book = torch.zeros_like(s.temp), {}
            return s
        if core.hyper_heating and self.c_visc > 0:
            raise ValueError("hyper_heating already returns the viscous loss as heat: switch it off with the exchange")
        eps_k, eps_a = self.dissipation(core, s)
        eps_a = eps_a * self.terrain
        rate = self.c_visc * eps_k + self.c_ape * eps_a
        eps_e = self.equation_loss(core, s, torch.exp(s.lnps).unsqueeze(-2) * core.area_cell)
        if eps_e is not None:
            rate = rate + self.c_eq * eps_e
        mpa = self._mpa(core, s)
        if self.path_kappa > 0:  # the column's dissipation (W/kg), the input of the path measure's fast memory
            self._eps_col = ((eps_k + eps_a) * mpa).sum(-2).detach() / mpa.sum(-2).detach()
        if self.pool is None or self.pool.shape != s.temp.shape:
            self.book = {}
            self.pool = self.tau_b * rate * mpa if self.init == "equilibrium" else torch.zeros_like(rate)
            fed_a = self.c_ape * eps_a if eps_e is None else self.c_ape * eps_a + self.c_eq * eps_e
            self._pool_a = ((self.tau_b if self.init == "equilibrium" else 0.0)
                            * (self._dm(core, s) * fed_a.double()).sum((-1, -2)))
            self.spread_pool(core, self.tau_b)
            if self.ledger == "pathwise" and self.prefill > 0:  # the climatological content, spread by mass
                w = mpa.double() / (mpa.double() * self._area).sum((-1, -2), keepdim=True)
                self.pool = self.pool + (self.tau_b * self.prefill * float(self._area.sum()) * w).to(self.pool.dtype)
            self._note("initial", self.energy())
        bad = ~torch.isfinite(self.pool).flatten(1).all(1)
        if bad.any():
            self.pool = torch.where(bad[:, None, None], torch.zeros_like(self.pool), self.pool)
            self._pool_a = torch.where(bad, torch.zeros_like(self._pool_a), self._pool_a)
        dm = self._dm(core, s)
        self.pool = self.pool + rate * dt * mpa
        self._note("fed_visc", (dm * (self.c_visc * eps_k * dt).double()).sum((-1, -2)))
        if self.c_ape > 0:
            dep = self.c_ape * eps_a * dt
            w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell
            cool = (w * dep).sum(-1, keepdim=True) / (CP_DRY * w.sum(-1, keepdim=True))
            s = type(s)(s.u, s.temp - cool, s.q, s.lnps)
            self._note("fed_ape", (dm * dep.double()).sum((-1, -2)))
            self._pool_a = self._pool_a + (dm * dep.double()).sum((-1, -2))
        if eps_e is not None:  # the equation keeps the layer's enthalpy too (its layer mean is removed): the same
            dep = self.c_eq * eps_e * dt  # booking as the diffusion's loss, a uniform cooling of the layer
            w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell
            cool = (w * dep).sum(-1, keepdim=True) / (CP_DRY * w.sum(-1, keepdim=True))
            s = type(s)(s.u, s.temp - cool, s.q, s.lnps)
            self._note("fed_eq", (dm * dep.double()).sum((-1, -2)))
            self._pool_a = self._pool_a + (dm * dep.double()).sum((-1, -2))
        self.spread_pool(core, dt)
        return s

    def feed_column(self, core, s_pre, s_post):
        if self.c_drag <= 0 or self.pool is None:
            return
        me = self._mpa_edge(core, s_post)
        e = self._edge_to_cell(core, s_post, me * (s_pre.u**2 - s_post.u**2))
        dm = self._dm(core, s_post)
        dep = self.c_drag * self._positive(e.double(), dm, (-1, -2))
        self.pool = self.pool + dep.to(self.pool.dtype) * self._mpa(core, s_post)
        self._note("fed_drag", (dm * dep).sum((-1, -2)))

    def release(self, core, s, dt: float):
        if self.pool is None:
            return s
        if self.route == "pi" and self.ledger == "pathwise":  # pay what the Π field's force injected (§55)
            e_pool = self.energy()
            paid = self._pending if self._pending is not None else torch.zeros_like(e_pool)
            self._pending = None
            r = torch.where(e_pool > 0, 1 - paid / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
            self._note("overdraft", (paid - e_pool).clamp_min(0) * (paid > 0))
            self.pool = self.pool * r.clamp_min(0)[:, None, None].to(self.pool.dtype)
            self.rate = self.energy() / (self.tau_b * float(self._area.sum()))  # W/m²: content / τ_b
            self._note("expected", self.rate * dt * float(self._area.sum()))
            self._note("realised", paid)
            self._note("quadratic", torch.zeros_like(paid))
            return self.path_step(core, s, dt)
        k_own = k = self.specific(core, s)  # J/kg on A's cells
        dm = self._dm(core, s)
        if self.release_profile == "mass":  # the column's reservoir, given back by the layers' mass
            mpa = self._mpa(core, s)
            k = (self.pool.sum(-2, keepdim=True) / mpa.sum(-2, keepdim=True)).expand_as(mpa)
        if self.fixed_k is not None:  # the control without the reservoir: the same kick everywhere, nothing debited
            k = torch.full_like(self.pool, self.fixed_k)
        R = k * min(dt / self.tau_b, 1.0)
        if self.route == "pi":  # the release goes to the Π field's random force (design.md §54): debit, no kick
            e_pool = (dm * k.double()).sum((-1, -2))
            rel = (dm * R.double()).sum((-1, -2))  # J per batch entry
            r = torch.where(e_pool > 0, 1 - rel / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
            self.pool = k_own * self._mpa(core, s) * r[:, None, None].to(k.dtype)
            self.rate = rel / (dt * float(self._area.sum())) + self._prefill_left  # W/m²
            self._prefill_left *= 1.0 - min(dt / self.tau_b, 1.0)
            self._note("expected", rel)
            self._note("realised", rel)
            self._note("quadratic", torch.zeros_like(rel))
            return self.path_step(core, s, dt)
        me = (self._mpa_edge(core, s) * core.area_edge).double()  # kg per rhombus and layer
        u = s.u
        share = None  # the share of the release that goes back as temperature [B]
        if self.ape_return == "temperature":
            e_now = (dm * k.double()).sum((-1, -2))
            fed = self._pool_a if self._pool_a is not None and self._pool_a.shape == e_now.shape else torch.zeros_like(e_now)
            share = torch.where(e_now > 0, fed / e_now.clamp_min(1e-300), torch.zeros_like(e_now)).clamp(0.0, 1.0)
        g = self.gate.kick_gate(*self.band) if self.gate is not None else None
        if g is not None:  # creation held at the attractor's level: less is released where a member holds too much
            if g.shape != k.shape:
                raise ValueError(f"kick gate of shape {tuple(g.shape)} for a reservoir of shape {tuple(k.shape)}")
            R = R * g.to(R.dtype)
        w = ((torch.sqrt((k if g is None else k * g.to(k.dtype)).clamp_min(0))
              * self.pattern(u.shape[0], u.shape[1], 1.0, step=dt)) @ self.fwd_band) @ self.inv_band
        du = core.SKEW(core.C2V(w))
        Qw = (me * du.double() ** 2).sum(-1)
        rho_t = self.memory_rho(dt)
        tgt = (1 - rho_t) / (1 + rho_t) * (dm * R.double()).sum(-1)
        tgt_t = None
        if share is not None:
            tgt, tgt_t = tgt * (1 - share)[:, None], tgt * share[:, None]
        scale = torch.nan_to_num(torch.sqrt(tgt / Qw.clamp_min(1e-300)))
        du = scale[..., None].to(u.dtype) * du
        Q = (me * du.double() ** 2).sum((-1, -2))
        Lm = (2 * me * u.double() * du.double()).sum((-1, -2))
        e_pool = (dm * k.double()).sum((-1, -2))
        cap = self.max_draw * e_pool
        if share is not None:
            cap = cap * (1 - share)
        over = (Lm + Q) > cap
        if over.any():
            disc = torch.sqrt(Lm**2 + 4 * Q * cap)
            a = torch.where(Lm >= 0, 2 * cap / (Lm + disc).clamp_min(1e-300), (disc - Lm) / (2 * Q).clamp_min(1e-300))
            a = torch.where(over, torch.nan_to_num(a).clamp(0.0, 1.0), torch.ones_like(a))
            du = du * a[:, None, None].to(u.dtype)
            Q, Lm = a**2 * Q, a * Lm
            self._note("limited", over.double())
        dK = Lm + Q
        temp, dA = s.temp, torch.zeros_like(dK)
        if share is not None:
            temp, dA = self._temperature_kick(core, s, k if g is None else k * g.to(k.dtype), dm, tgt_t,
                                              self.max_draw * e_pool * share, dt)
        if self.fixed_k is None:
            r = torch.where(e_pool > 0, 1 - (dK + dA) / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
            self.pool = k_own * self._mpa(core, s) * r[:, None, None].to(k.dtype)
            if share is not None:  # the temperature's share pays for its own return
                self._pool_a = (self._pool_a - dA).clamp_min(0.0)
        self._note("expected", (dm * R.double()).sum((-1, -2)))
        self._note("realised", dK)
        self._note("quadratic", Q)
        return self.path_step(core, type(s)(u + du, temp, s.q, s.lnps), dt)

    def _pattern_t(self, batch: int, layers: int, step: float) -> torch.Tensor:
        """The temperature's own increment [batch, layers, V] (``ape_return``): as ``pattern``, from a generator of
        its own (derived from ``generator`` once), with the kick's energy spectrum as its variance spectrum."""
        if self.generator is not None and (self._gen_t is None or self._gen_t_of is not self.generator):
            self._gen_t = torch.Generator(device=self.generator.device).manual_seed(self.generator.initial_seed() + 7919)
            self._gen_t_of = self.generator
        gen, z = self.generator, self._z
        self.generator, self._z = (self._gen_t if gen is not None else None), self._zt
        try:
            w = self.pattern(batch, layers, 1.0, step=step)
        finally:
            self._zt, self._z, self.generator = self._z, z, gen
        return ((w @ self.fwd_band) * self.sqrt_mu) @ self.inv_band

    def _temperature_kick(self, core, s, k, dm, tgt, cap, dt: float):
        """The temperature's share of the release (``ape_return`` "temperature"). ``k`` [B, L, V] the reservoir per
        unit mass that sets where the increment is large, ``tgt`` [B, L] the quadratic available energy due on
        every layer (J), ``cap`` [B] the most the reservoir may pay. → (the new temperature, the available energy
        added (J per batch entry, float64): cross term + quadratic term in Lorenz's form with γ as it is now)."""
        w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell  # the weights of the layer mean, as in the feed
        mean = lambda x: (w * x).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)  # noqa: E731
        th = ((torch.sqrt(k.clamp_min(0)) * self._pattern_t(s.temp.shape[0], s.temp.shape[1], dt)) @ self.fwd_band) \
            @ self.inv_band
        th = th - mean(th)
        bal = lambda x: core.balanced_temperature(type(s)(s.u, x, s.q, s.lnps))  # noqa: E731
        dtp = bal(th)
        dtp = (dtp - mean(dtp)).double()
        cg = (CP_DRY * self.gamma_of(core, s)).double() * dm  # J/K² per cell: the quadratic form's weight
        scale = torch.nan_to_num(torch.sqrt(tgt / (0.5 * cg * dtp**2).sum(-1).clamp_min(1e-300)))
        th = scale[..., None].to(th.dtype) * th
        dtp = bal(th)  # again: the balanced part reads the layers above and below, each scaled by its own factor
        dtp = (dtp - mean(dtp)).double()
        tb = core.balanced_temperature(s)
        tp = (tb - mean(tb)).double()
        Lt, Qt = (cg * tp * dtp).sum(-1), (0.5 * cg * dtp**2).sum(-1)  # [B, L]
        over = (Lt + Qt).sum(-1) > cap
        if over.any():  # as the kick: scaled down to what the reservoir may pay
            L1, Q1 = Lt.sum(-1), Qt.sum(-1)
            disc = torch.sqrt(L1**2 + 4 * Q1 * cap)
            a = torch.where(L1 >= 0, 2 * cap / (L1 + disc).clamp_min(1e-300), (disc - L1) / (2 * Q1).clamp_min(1e-300))
            a = torch.where(over, torch.nan_to_num(a).clamp(0.0, 1.0), torch.ones_like(a))
            th = th * a[:, None, None].to(th.dtype)
            Lt, Qt = a[:, None] * Lt, a[:, None] ** 2 * Qt
            self._note("limited_ape", over.double())
        dA = Lt + Qt  # [B, L]
        warm = dA / (CP_DRY * dm.sum(-1))  # K: the enthalpy the feed took from the layer, given back as it was taken
        self._note("realised_ape", dA.sum(-1))
        self._note("quadratic_ape", Qt.sum(-1))
        return s.temp + th + warm[..., None].to(th.dtype), dA.sum(-1)

    # ------------------------------------------------------------------ the path structure of dW (design.md §60)
    def path_pattern(self, batch: int, dt: float) -> torch.Tensor:
        """φ [batch, 1, V] (m²): the displacement streamfunction of one sub-step, ξ ΔW with E[area-mean |k×∇φ|²] = 4κ dt
        before the learned spectrum; centred over the members of an initial state as the kick's increments."""
        dtype, dev = self.path_inv.dtype, self.path_inv.device
        m = self.path_sqrt_q.shape[0]
        M = self.members
        K = len(self.path_taus)
        if self._zp is None or len(self._zp) != K:
            self._zp = [None] * K
        comps = []
        for k, tau in enumerate(self.path_taus):
            z = rng.randn(batch, 1, m, generator=self.generator, dtype=dtype, device=dev)
            if M > 1 and batch % M == 0:
                z = z.view(batch // M, M, 1, m)
                z = ((z - z.mean(1, keepdim=True)) * (M / (M - 1)) ** 0.5).reshape(batch, 1, m)
            r = float(np.exp(-dt / tau)) if tau > 0 else 0.0
            prev = self._zp[k]
            if r > 0 and prev is not None and prev.shape == z.shape:
                z = r * prev + (1 - r * r) ** 0.5 * z
            self._zp[k] = z
            comps.append(z * ((1 - r) / (1 + r)) ** 0.5)  # the same long-time diffusivity for every component
        if K == 1:
            z = comps[0]
        else:
            if self.path_mem_logits is not None:
                w = torch.softmax(self.path_mem_logits[self.path_deg], -1).to(dtype)  # [m, K]
            else:
                w = torch.full((m, K), 1.0 / K, dtype=dtype, device=dev)
            z = sum(torch.sqrt(w[:, k]) * comps[k] for k in range(K))
        amp = self.path_sqrt_q
        if self.path_log_spec is not None:
            amp = amp * torch.exp(self.path_log_spec[self.path_deg]).to(dtype)
        return (z * (amp * dt**0.5)) @ self.path_inv

    def path_geometry(self, core) -> torch.Tensor:
        """The static part of the features [V, 3]: |sin φ| (the rotating frame's connection), log A_i/Ā (the cell's
        metric) and the nearness exp(−(r/1000 km)²) of the nearest pentagon cell (the mesh's angle defect)."""
        g = getattr(self, "_geo", None)
        if g is not None:
            return g
        x = core.unit_cell.double()
        area = core.area_cell.double()
        nb = np.diff(core.dual.DIV.tocsr().indptr)  # edges per A cell: 5 at the 12 pentagons
        pent = x[torch.as_tensor(np.nonzero(nb == 5)[0], dtype=torch.long)]
        a = float(core.ops.mesh.radius)
        r = a * torch.arccos((x @ pent.T).clamp(-1.0, 1.0)).min(-1).values
        g = torch.stack([x[:, 2].abs(), torch.log(area / area.mean()), torch.exp(-((r / 1e6) ** 2))], -1)
        self.__dict__["_geo"] = g
        return g

    def path_features(self, core, s, kc, mf, dt: float) -> torch.Tensor:
        """f [B, V, 8] of the nonlinear measure (see ``__init__``), cut from the graph."""
        mpa = self._mpa(core, s)
        amean = lambda x: (x * self._area).sum(-1, keepdim=True) / self._area.sum()  # noqa: E731
        lg = lambda x: torch.log((x / amean(x).clamp_min(1e-300)).clamp_min(1e-3)).clamp(-5, 5)  # noqa: E731
        col = lambda x: (x * mpa).sum(-2) / mpa.sum(-2)  # noqa: E731
        kin = col(core.KE(s.u * s.u)).double()
        zeta = core.V2C(core.CURL(s.u).abs()).double()  # |ζ| from B's triangles to A's cells
        f = core.V2C(core.f_v.abs()).double().clamp_min(2 * 7.292e-5 * np.sin(np.radians(5.0)))
        ro = torch.log(col(zeta) / f).clamp(-5, 5)
        spd = torch.sqrt(2 * kin.clamp_min(0))
        cour = torch.log((spd * dt / torch.sqrt(core.area_cell.double())).clamp_min(1e-3)).clamp(-5, 5)
        geo = self.path_geometry(core).to(kin.dtype).expand(kin.shape[0], -1, -1)
        dyn = torch.stack([lg(kc.double()), lg(mf.double()), lg(kin), ro, cour], -1)
        return torch.cat([dyn, geo, self.path_eady(core, s, f).unsqueeze(-1)], -1)

    def path_eady(self, core, s, f) -> torch.Tensor:
        """log of the Eady growth rate σ_E = 0.31 |f| |∂u/∂z| / N between ~850 and ~500 hPa over its area mean (§60.6):
        the inverse time of baroclinic error growth, where ensemble spread grows (z500 spread growth follows it,
        r ≈ 0.9 in arXiv:2611.01614); the 9th feature of g (an 8-feature g reads only the first 8)."""
        if self._eady_k is None:
            sig = (core.layer_pressure(torch.full_like(s.lnps[:1], 1e5)) / 1e5).mean(-1)[0]  # [L] (σ, or hybrid mean)
            self._eady_k = (int(torch.argmin((sig - 0.85).abs())), int(torch.argmin((sig - 0.5).abs())))
        k1, k2 = self._eady_k
        p = core.layer_pressure(torch.exp(s.lnps)).double()
        p1, p2 = p[:, k1], p[:, k2]
        t1, t2 = s.temp[:, k1].double(), s.temp[:, k2].double()
        du = (s.u[:, k2] - s.u[:, k1]).unsqueeze(-2)
        shear = torch.sqrt((2 * core.KE(du * du)[:, 0]).double().clamp_min(0))  # |Δu| on A's cells
        dz = 287.04 * 0.5 * (t1 + t2) / 9.80665 * torch.log(p1 / p2)
        th1, th2 = t1 * (1e5 / p1) ** KAPPA, t2 * (1e5 / p2) ** KAPPA
        n2 = (9.80665 * 2 * (th2 - th1) / (th1 + th2) / dz).clamp_min(1e-6)
        se = 0.31 * f * shear / dz / torch.sqrt(n2)
        amean = (se * self._area).sum(-1, keepdim=True) / self._area.sum()
        return torch.log((se / amean.clamp_min(1e-300)).clamp_min(1e-3)).clamp(-5, 5)

    def set_path_amp(self, net):
        """Install the nonlinear measure's g (a ``PathAmplitude``, learned outside: not registered as a submodule)."""
        self.__dict__["path_amp_net"] = net

    def set_parcel_net(self, net):
        """Install the parcel surface's non-advective flux (a ``ParcelFlux``, learned outside)."""
        self.__dict__["parcel_net"] = net

    def parcel_step(self, core, s, feats, dt: float):
        """The budget of each air parcel over a sub-step, the terms the core and the path do not hold (design.md §61):
        dB/dt = ∫ρḃ dV − ∮ j_b·n da (Frisius & Fraedrich 1.7). The resolved transport of the parcel is the core's flux
        form, the random displacement of its surface the path (stochastic Reynolds transport, Mémin 2014), the source
        ḃ the Π field; here the non-advective flux through the surface: j_θ = −K_s pₛ ∇θ, j_q = −K_s pₛ ∇q on A's edges
        (DIV of an edge flux: ∫pₛθ, ∫pₛq kept exactly) and Bjerknes' friction on B's loops, du = −dt SKEW(ν CURL u)
        (the rotational Laplacian with a variable ν; DIV∘SKEW = 0). K_s, ν ≥ 0: every term dissipates; the kinetic
        energy the friction removes goes to the reservoir on every path (the GENERIC ledger stays closed)."""
        net = self.parcel_net
        if net is None:
            return s
        k = net(feats[..., : net.net[0].in_features])  # [B, V, 2]
        if hasattr(net, "hyper_logit"):  # the fixed ∇⁴ on T, q handed over in part to the parcel flux (§61.6)
            core.scalar_tq_scale = torch.sigmoid(net.hyper_logit)
            self._note("parcel_hyper_share", core.scalar_tq_scale.detach().double().expand(k.shape[0]))
        dtype = s.u.dtype
        ps = torch.exp(s.lnps - core.ln_p0)
        ps_c = ps.unsqueeze(-2)
        pe = core.C2E(ps_c)
        th = s.temp * ps_c ** (-KAPPA)
        if getattr(net, "energy", False):
            # energy intervals (§61.3): an edge inside one interval of θ (the Lorenz reference energy of a parcel is
            # monotone in θ) lies inside one parcel, w = exp(−(Δθ/δ)²); q mixes along the parcel with K_∥ w + K_⊥ (1 − w),
            # θ moves only across the intervals (K_⊥): the isentropic/diabatic split of the parcel's surface flux
            gth = core.GRAD(th)  # [B, L, E] K/m
            if hasattr(net, "moist"):  # moist energy intervals: θ_e = θ exp(L q / (c_p T))
                the = th * torch.exp(LATENT_HEAT * s.q.clamp_min(0) / (CP_DRY * s.temp))
                dth = (core.GRAD(the) * core.dc_edge).abs()
            else:
                dth = (gth * core.dc_edge).abs()  # |Δθ| across the edge (K)
            if bool((net.dtheta_ref == 0).all()):
                with torch.no_grad():
                    net.dtheta_ref.copy_(dth.detach().double().flatten(-1).transpose(0, 1).reshape(dth.shape[1], -1)
                                         .median(-1).values.clamp_min(1e-3))
            delta = (net.dtheta_ref * torch.exp(net.log_delta)).to(dtype)[None, :, None]
            wgt = torch.exp(-((dth / delta) ** 2))
            if hasattr(net, "biharmonic"):  # §61.7: d(pₛx) = −DIV(pₑ GRAD(K Δx)), K at the cells (between the two Δ)
                kpar_c = k[..., 0].unsqueeze(-2).to(dtype) * dt  # [B, 1, V] m⁴
                kperp_c = k[..., 1].unsqueeze(-2).to(dtype) * dt
                w_c = core.KE(wgt)  # the cell's share of edges inside one interval (rhombus-area mean)
                kq_c = kpar_c * w_c + kperp_c * (1 - w_c)
                # T on the core's own diffusion field (balanced T, the pressure-surface reading the ∇⁴ uses): θ along a
                # σ surface over a mountain is not one energy interval, its ∇⁴ would carry heat up and down the slopes
                tb = core.diffused_temperature(s)
                dT = -core.DIV(pe * core.GRAD(kperp_c * core.lap_cells(tb))) / ps_c
                dq = -core.DIV(pe * core.GRAD(kq_c * core.lap_cells(s.q))) / ps_c
            else:
                kpar = core.C2E(k[..., 0].unsqueeze(-2).to(dtype)) * dt
                kperp = core.C2E(k[..., 1].unsqueeze(-2).to(dtype)) * dt
                kq = kpar * wgt + kperp * (1 - wgt)
                dT = (ps_c**KAPPA) * core.DIV(kperp * pe * gth) / ps_c
                dq = core.DIV(kq * pe * core.GRAD(s.q)) / ps_c
            self._note("parcel_inside", wgt.detach().double().mean((-1, -2)))
            self._note("parcel_kperp", k[..., 1].detach().double().mean(-1))
            knu = k[..., 2]
        else:
            ks = core.C2E(k[..., 0].unsqueeze(-2).to(dtype)) * dt  # [B, 1, E] (m²)
            dT = (ps_c**KAPPA) * core.DIV(ks * pe * core.GRAD(th)) / ps_c
            dq = core.DIV(ks * pe * core.GRAD(s.q)) / ps_c
            knu = k[..., 1]
        w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell
        dT = dT - (w * dT).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)  # θ at fixed pₛ: the enthalpy put back
        nu = core.C2V(knu.unsqueeze(-2).to(dtype)) * dt  # [B, 1, F] (m²)
        du = -core.SKEW(nu * core.CURL(s.u))
        self._note("parcel_ks", k[..., 0].detach().double().mean(-1))
        self._note("parcel_nu", knu.detach().double().mean(-1))
        if self.pool is not None:
            me = (self._mpa_edge(core, s) * core.area_edge).double()
            dK = (me * (2 * s.u.double() * du.double() + du.double() ** 2)).sum((-1, -2))  # ≤ 0
            e_pool = self.energy()
            r = torch.where(e_pool > 0, 1 - dK.detach() / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
            self.pool = self.pool * r[:, None, None].to(self.pool.dtype)
            self._note("parcel_k", dK.detach())
        return type(s)(s.u + du, s.temp + dT, s.q + dq, s.lnps)

    @staticmethod
    def path_lie(core, s, D):
        """−£_d of the advected forms on the dual mesh for the mass-flux displacement D = p̄ SKEW(C2V φ) on A's edges
        (DIV D = 0 exactly, so pₛ, σ̇ and ω are not touched): the potential vorticity η/pₛ through the PV flux of the
        rhombi (the Coriolis/PV term of the core with D in place of pₛu, its rotational part: the curl of the carried
        circulation, as the vertex core's dζ = −J(p̄φ, η/pₛ); the divergence is left alone), θ = T pₛ^(−κ)
        and q in flux form with the core's own edge reconstruction (∫pₛq dA and ∫pₛθ dA kept exactly)."""
        ps = torch.exp(s.lnps - core.ln_p0)
        ps_c = ps.unsqueeze(-2)
        du = core.coriolis(s.u, D, ps)
        # keep the PV flux's curl (the carried circulation) and drop its divergent part: f k×d is a gradient for
        # constant f, a random pressure-like push that the balanced flow would not feel (it radiates gravity waves);
        # du − GRAD χ with Δ_A χ = DIV du keeps CURL du exactly (CURL∘GRAD = 0) and leaves the divergence alone
        du = du - core.wind_increment(ddiv=core.DIV(du))
        th = s.temp * ps_c ** (-KAPPA)
        dT = -(ps_c**KAPPA) * core.DIV(D * core.scalar_edge(th)) / ps_c
        dq = -core.DIV(D * core.scalar_edge(s.q)) / ps_c
        return du, dT, dq

    def path_step(self, core, s, dt: float):
        """One Stratonovich (Heun) step of the stochastic flow, x¹ = x⁰ − ½[£_d x⁰ + £_d(x⁰ − £_d x⁰)]: its Itô form
        holds the correction ½£_d£_d, the eddy diffusion ½∇·(a∇·) of location uncertainty (a = E[d dᵀ]/dt), balanced
        on every path by the martingale part. The rearranged PV has another kinetic energy: the reservoir pays ΔK (or
        receives it) on every path; a step the reservoir cannot pay is shortened. θ is carried at fixed pₛ, so the
        enthalpy of a layer is put back by a uniform shift (no work is done)."""
        if self.path_kappa <= 0:
            return s
        feats_all = None
        phi = self.path_pattern(s.u.shape[0], dt)
        if self.path_state == "reservoir" and self.pool is not None:
            mpa = self._mpa(core, s)
            amean = lambda x: (x * self._area).sum(-1, keepdim=True) / self._area.sum()  # noqa: E731
            kc = self.pool.sum(-2) / mpa.sum(-2)  # J/kg, column mean [B, V]
            base = (kc / amean(kc).clamp_min(1e-300)).clamp(0.0, 9.0)
            net = self.path_amp_net
            if net is not None or self.parcel_net is not None:  # the column's memory variables (§60.2)
                with torch.no_grad():
                    eps = self._eps_col if self._eps_col is not None else torch.zeros_like(kc)
                    rf = float(np.exp(-dt / self.path_fast)) if self.path_fast > 0 else 0.0
                    mf = eps if self._mfast is None or self._mfast.shape != eps.shape else rf * self._mfast + (1 - rf) * eps
                    self._mfast = mf
                    feats_all = self.path_features(core, s, kc, mf, dt)
            if net is not None:  # the nonlinear measure: g of the memory variables
                feats = feats_all[..., : net.net[0].in_features]
                a2 = base.double() * torch.exp(2 * net(feats))
                base = a2 / amean(a2).clamp_min(1e-300)
            phi = phi * torch.sqrt(base).unsqueeze(-2).to(phi.dtype)
        dn = core.SKEW(core.C2V(phi))  # normal displacement on A's edges (m) [B, 1, E]
        ae = core.area_edge
        rms = torch.sqrt(2 * (ae * dn.double() ** 2).sum(-1) / ae.double().sum())  # [B, 1]
        dn = dn * (self.path_max_disp / rms.clamp_min(self.path_max_disp)).unsqueeze(-1).to(dn.dtype)
        pbar = core.cell_mean(torch.exp(s.lnps - core.ln_p0))  # [B]
        D = pbar[:, None, None] * dn
        a = self.path_lie(core, s, D)
        pred = type(s)(s.u + a[0], s.temp + a[1], s.q + a[2], s.lnps)
        b = self.path_lie(core, pred, D)
        du, dT, dq = (0.5 * (x + y) for x, y in zip(a, b))
        w = torch.exp(s.lnps).unsqueeze(-2) * core.area_cell
        dT = dT - (w * dT).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        me = (self._mpa_edge(core, s) * core.area_edge).double()
        Q = (me * du.double() ** 2).sum((-1, -2))
        Lm = (2 * me * s.u.double() * du.double()).sum((-1, -2))
        self._note("path_disp_km", rms.squeeze(-1).detach() / 1e3)
        if self.pool is None:
            out = type(s)(s.u + du, s.temp + dT, s.q + dq, s.lnps)
            return out if feats_all is None else self.parcel_step(core, out, feats_all, dt)
        e_pool = self.energy()
        cap = self.max_draw * e_pool
        over = (Lm + Q) > cap
        if bool(over.any()):  # the reservoir cannot pay: the step is shortened (a d, as the kick's limiter)
            disc = torch.sqrt(Lm**2 + 4 * Q * cap)
            a = torch.where(Lm >= 0, 2 * cap / (Lm + disc).clamp_min(1e-300), (disc - Lm) / (2 * Q).clamp_min(1e-300))
            a = torch.where(over, torch.nan_to_num(a).clamp(0.0, 1.0), torch.ones_like(a))
            a3 = a[:, None, None]
            du, dT, dq = du * a3.to(du.dtype), dT * a3.to(dT.dtype), dq * a3.to(dq.dtype)
            Q, Lm = a**2 * Q, a * Lm
            self._note("path_limited", over.double())
        dK = Lm + Q
        r = torch.where(e_pool > 0, 1 - dK / e_pool.clamp_min(1e-300), torch.ones_like(e_pool))
        self.pool = self.pool * r[:, None, None].to(self.pool.dtype)
        self._note("path_k", dK)
        self._note("path_quadratic", Q)
        out = type(s)(s.u + du, s.temp + dT, s.q + dq, s.lnps)
        return out if feats_all is None else self.parcel_step(core, out, feats_all, dt)
