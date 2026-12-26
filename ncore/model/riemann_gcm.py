"""The hybrid model: ERA5 lat-lon ⇄ manifold encoder/decoder around the Riemannian dynamical core,
plus learned physics tendencies (NeuralGCM-style), one 6-hour step at a time.

    x_t (lat-lon, ERA5 pressure levels: u, v, t, z, q)
      │ encode: remap to mesh, (u,v) → (ζ, δ) by the weak exterior derivative
      ▼
    S_t ── core: IMEX-integrate ∂S/∂t = Dyn(S) + Phys_θ(S, forcings) over 6 h ──▶ S_{t+6h}
      │ decode: (ψ,χ) = Δ⁻¹(ζ,δ), u = k×∇ψ + ∇χ, Φ hydrostatic
      ▼
    x_{t+6h} = x_t + R[ decode(S_{t+6h}) − decode(S_t) ]

Only increments are remapped back, so the smoothing of the lat-lon → mesh → lat-lon round trip
does not enter the prediction (it would otherwise dominate a 6-hour error).

``initialization="nnmi"`` projects S_t onto the slow manifold (Machenhauer iteration, see
``ncore.dynamics.initialization``) before integrating; the increment is then taken from the balanced
state, decode(S_{t+6h}) − decode(S_t^bal), so the removed gravity-wave noise is not added to x_t.

Two vertical coordinates:

* ``vertical="isobaric"`` (v1): the ERA5 pressure levels themselves, flat lower boundary at 1000 hPa.
  Input/output: u, v, t, z, q.
* ``vertical="sigma"`` (v2): terrain-following σ = p/pₛ with orography Φₛ as the lower boundary and
  prognostic surface pressure. ERA5 pressure-level columns are interpolated (in ln p) to σ levels on
  encode and back on decode. Input/output: u, v, t, z, q **and sp** (surface pressure, Pa, [B, H, W]);
  ``orography`` (surface geopotential, m²/s², [H, W]) is required at construction.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

from ncore.dynamics import CoreState, PressurePrimitiveEquations
from ncore.dynamics.initialization import machenhauer
from ncore.dynamics.moisture import saturation_adjustment
from ncore.dynamics.primitive import GRAVITY, R_DRY
from ncore.dynamics.sigma import DEFAULT_BOUNDARIES, DEFAULT_SIGMA, SigmaPrimitiveEquations, SigmaState
from ncore.dynamics.vertical import interp_column_source, interp_fixed_source
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.manifold.remap import LatLonRemap
from ncore.manifold.symmetry import orientation_matrix
from ncore.physics import ColumnPhysics, daily_insolation

VARS = ("u", "v", "t", "z", "q")
LAPSE = 0.0065  # K/m, standard-atmosphere extrapolation below the lowest level
_EXP = R_DRY * LAPSE / GRAVITY


class RiemannianGCM(nn.Module):
    def __init__(
        self,
        levels_hpa,
        lat_deg,
        lon_deg,
        mesh_level: int = 4,
        step_hours: float = 6.0,
        n_substeps: int = 8,
        t_ref=None,
        hyperdiffusion_tau_h: float = 3.0,
        physics: nn.Module | None = None,
        stochastic: bool = False,
        vertical: str = "isobaric",
        orography=None,
        sigma_levels=DEFAULT_SIGMA,
        vertical_scheme: str = "sb81",
        sigma_boundaries=DEFAULT_BOUNDARIES,
        initialization: str | None = None,
        init_iters: int = 3,
        init_cutoff_h: float | None = None,
        init_method: str = "auto",
        noise_fields: tuple[str, ...] | None = None,
        saturation_adjustment: bool = False,
        q_max=None,
        conservation: tuple[str, ...] = (),
        mesh_orientation: str | list = "default",
        column_physics: dict | None = None,
        lsm=None,
        casimir_tau_s: float = 0.0,
        casimir_grid_tau_h: float | None = 3.0,
        zeta_hyper_scale: float = 1.0,
        init_diabatic: str | None = None,
        t_clim=None,
        hyper_heating: bool = False,
        structure_preserving: bool = False,
        time_scheme: str = "imex",
        energy_exchange: dict | None = None,
        pi_field: dict | None = None,
        heat_field: dict | None = None,
        commutator: dict | None = None,
        condensation: dict | None = None,
        inferred_heating: dict | None = None,
        panel: dict | None = None,
        end_panel: dict | None = None,
        fine: dict | None = None,
        operator: dict | None = None,
        partition: str | None = None,
        partition_nu: str = "physical",
        continuous_mesh: bool = False,
        transport_correction: float = 0.0,
        reference_state: str | None = None,
        poisson_correction: float = 0.0,
        output_remap: str = "p1",
        remap_nmax: int = 30,
        input_remap: str = "p1",
        spectral_cover: int = 0,
        cover_poisson: bool = False,
        cover_dissipation: float = 0.0,
        cover_eta: bool = False,
        dual_variables: bool | dict = False,
        day_means: int = 0,
        first_day: dict | None = None,
    ):
        super().__init__()
        # day_means = k (design.md §65.30): the output of a step is the mean of the k equally spaced states it passes
        # through, the last one its end; the next step goes on from that end (kept beside the output in ``_last``).
        # With starts at 18 UTC and k = 4 the outputs are the means of 00, 06, 12, 18 UTC: the daily means of the data.
        # 0: the output is the end of the step
        self.day_means = int(day_means)
        if self.day_means and (not continuous_mesh or n_substeps % self.day_means):
            raise ValueError("day_means needs continuous_mesh and must divide the sub-steps of a step")
        # continuous_mesh (design.md §32): a forecast keeps its state on the mesh from day to day; only the output
        # goes to the grid (y_k = x_0 + R[diagnose(s_k) − diagnose(s_0)], the increments telescope). Default: every
        # day starts from the grid state again (encode, balance), so the grid ↔ mesh maps act on every increment.
        self.continuous_mesh = bool(continuous_mesh)
        self._last = None
        self.lead = 0  # the day of the forecast that is under way, from 0
        self.passed = []
        self.offset = None
        # output_remap="face" (design.md §32): the mesh increments go to the grid through a cubic inside every face
        # (in the face's own plane) and the winds as ζ, δ (2-forms) through the grid's spherical harmonics, instead of
        # the P1 (barycentric) map and vertex wind vectors. Static fields and the encoding keep the bilinear map.
        if output_remap not in ("p1", "face"):
            raise ValueError(f"output_remap must be 'p1' or 'face', got {output_remap!r}")
        self.output_remap = output_remap
        # input_remap (design.md §33.7): how the grid state reaches the mesh. "p1": bilinear values, wind vectors at the
        # vertices and the mesh curl (the analysed vorticity keeps 0.90/0.80/0.68 of its amplitude at n = 8/12/16).
        # "stokes": the winds as a 1-form on the rhombi of the triangulation and its dual (circulation along and flux
        # across every dual edge, from the grid's harmonics), ζ and δ by Stokes and Gauss on the dual cells
        # (0.99/0.97/0.95); scalars as "p1". "face": the same winds, and scalars and orography through the harmonics.
        if input_remap not in ("p1", "stokes", "face"):
            raise ValueError(f"input_remap must be 'p1', 'stokes' or 'face', got {input_remap!r}")
        self.input_remap = input_remap
        if initialization not in (None, "none", "nnmi"):
            raise ValueError(f"initialization must be None or 'nnmi', got {initialization!r}")
        self.initialization = None if initialization == "none" else initialization
        self.init_iters = init_iters
        self.init_cutoff_h = init_cutoff_h
        self.init_method = init_method
        # diabatic (moist) NNMI (design.md §17, Smith & Stechmann 2017): None = adiabatic; "column" = the slow
        # manifold of the core forced by the column physics (latent heating); "all" = also the learned physics
        if init_diabatic not in (None, "none", "column", "all"):
            raise ValueError(f"init_diabatic must be None, 'column' or 'all', got {init_diabatic!r}")
        self.init_diabatic = None if init_diabatic == "none" else init_diabatic
        # "pole_vertex": an icosahedron vertex on the Earth's axis, so the mesh keeps the 5-fold subgroup C5 of the
        # SO(2) that the Coriolis term leaves (the default orientation keeps only C2; design.md §13). Any other
        # rotation (a rotation vector or a 3×3 matrix): one point of the orientation space SO(3)/I (design.md §51)
        rot = orientation_matrix(mesh_orientation)
        self.mesh_rotation = rot
        if partition is None:
            self.mesh = SphereMesh.icosahedral(mesh_level, rotation=rot)
        else:
            # a non-uniform partition of the same sphere (design.md §29): unit vertices and faces from an .npz of
            # ``ncore.manifold.partition``. Every operator below is built from this complex, so nothing else changes
            from ncore.manifold.partition import load_partition

            self.mesh = load_partition(partition)
        self.partition = partition
        self.ops = ManifoldOperators(self.mesh)
        if partition_nu not in ("physical", "grid"):
            raise ValueError(f"partition_nu must be 'physical' or 'grid', got {partition_nu!r}")
        if partition is not None and partition_nu == "physical":
            # ν = 1/(τ λ_max²) falls when the smallest cells shrink, so two partitions would differ in dissipation and
            # not only in accuracy: keep the ∇⁴ coefficient (m⁴/s) of the icosahedral partition of `mesh_level`.
            # The explicit ∇⁴ step then needs Δt/τ_eff < 2 on the partition (design.md §29).
            ref = ManifoldOperators(SphereMesh.icosahedral(mesh_level, rotation=rot), poisson=False).lambda_max
            hyperdiffusion_tau_h = hyperdiffusion_tau_h * (ref / self.ops.lambda_max) ** 2
        self.hyperdiffusion_tau_h = float(hyperdiffusion_tau_h)
        self.remap = LatLonRemap(self.mesh, np.asarray(lat_deg), np.asarray(lon_deg))
        self.remap_out = None
        self.remap_in = None
        if self.output_remap == "face" or self.input_remap != "p1":
            from ncore.manifold.face_spectral import FaceSpectralRemap

            fs = FaceSpectralRemap(self.mesh, np.asarray(lat_deg), np.asarray(lon_deg), nmax=int(remap_nmax),
                                   stokes=self.input_remap != "p1")
            self.remap_out = fs if self.output_remap == "face" else None
            self.remap_in = fs if self.input_remap != "p1" else None
        if self.input_remap != "p1" and vertical != "sigma":
            raise ValueError("input_remap is implemented for the σ core")
        self.vertical = vertical
        if vertical == "isobaric":
            self.core = PressurePrimitiveEquations(
                self.ops, np.asarray(levels_hpa), hyperdiffusion_tau_s=hyperdiffusion_tau_h * 3600, t_ref=t_ref
            )
        elif vertical == "sigma":
            if orography is None:
                raise ValueError("vertical='sigma' needs the surface geopotential `orography` [H, W]")
            # the surface geopotential goes through the same map as pₛ (their small scales must agree on the mesh)
            oro = (self.remap_in if self.input_remap == "face" else self.remap).scalar_to_mesh(
                torch.as_tensor(np.asarray(orography), dtype=torch.float32))
            n_sigma = len(sigma_boundaries) - 1 if vertical_scheme == "sb81" else len(sigma_levels)
            if t_ref is not None and len(t_ref) != n_sigma:
                # other layers than one per pressure level (design.md §34): the reference profile of the levels,
                # linear in ln p at the layer centres (σ × 1000 hPa), held constant beyond the first and last level
                sb = np.asarray(sigma_boundaries, dtype=np.float64)
                sc = 0.5 * (sb[1:] + sb[:-1]) if vertical_scheme == "sb81" else np.asarray(sigma_levels, dtype=np.float64)
                t_ref = np.interp(np.log(sc * 1000.0), np.log(np.asarray(levels_hpa, dtype=np.float64)),
                                  np.asarray(t_ref, dtype=np.float64))
            core_cls = SigmaPrimitiveEquations
            if dual_variables:
                # both manifolds carry variables (design.md §38): the wind on the rhombi, T, q, pₛ on A's cells,
                # the vorticity on B's vertices (TRiSK C-grid)
                from ncore.dynamics.sigma_dual import SigmaDualCore

                core_cls = SigmaDualCore
            dual_kw = dict(dual_variables) if isinstance(dual_variables, dict) else {}
            apvm_scale = float(dual_kw.pop("apvm_scale", 1.0))
            self.core = core_cls(
                self.ops, oro, sigma=np.asarray(sigma_levels), hyperdiffusion_tau_s=hyperdiffusion_tau_h * 3600,
                t_ref=t_ref, vertical_scheme=vertical_scheme, boundaries=np.asarray(sigma_boundaries), **dual_kw,
            )
            self.register_buffer("ln_p_levels", torch.log(torch.as_tensor(np.asarray(levels_hpa) * 100.0,
                                                                          dtype=torch.float32)), persistent=False)
            self.register_buffer("ln_sigma", torch.log(self.core.sigma), persistent=False)
        else:
            raise ValueError(vertical)
        # Noether fixers of the σ core ("mass", "dry_mass", "energy"; ncore.dynamics.sigma.integrate). "mass" keeps
        # the global mass change of the forcing, "dry_mass" lets the forcing only redistribute mass.
        unknown = set(conservation) - {"mass", "dry_mass", "energy"}
        if unknown or (conservation and vertical != "sigma") or {"mass", "dry_mass"} <= set(conservation):
            raise ValueError(f"conservation must be a subset of ('mass' | 'dry_mass', 'energy') for the σ core, "
                             f"got {conservation}")
        self.conservation = tuple(conservation)
        if vertical == "sigma":
            self.core.mass_fixer = "dry" if "dry_mass" in conservation else ("mass" in conservation)
            self.core.energy_fixer = "energy" in conservation
        if casimir_tau_s > 0 or zeta_hyper_scale != 1.0:
            if vertical != "sigma":
                raise ValueError("Casimir dissipation is implemented for the σ core")
            self.core.casimir_tau = float(casimir_tau_s)
            # K_max: the along-stream diffusivity whose damping time at the grid scale (λ_max) is casimir_grid_tau_h
            self.core.casimir_kmax = (None if casimir_grid_tau_h is None
                                      else 1.0 / (casimir_grid_tau_h * 3600 * self.ops.lambda_max))
            self.core.zeta_hyper_scale = float(zeta_hyper_scale)
        if hyper_heating:
            if vertical != "sigma":
                raise ValueError("hyper_heating is implemented for the σ core")
            self.core.hyper_heating = True  # ∇⁴ viscosity's kinetic-energy loss returned as heat (design.md §18.5)
        # structure-preserving discretisation (design.md §20): DEC operators in coboundary form (exact on constants),
        # continuity in mass-flux form, exact harmonic part of δ; the σ core then conserves mass to round-off and
        # energy to the viscous loss without fixers
        self.structure_preserving = bool(structure_preserving)
        if structure_preserving:
            if vertical != "sigma":
                raise ValueError("structure_preserving is implemented for the σ core")
            self.ops.coboundary_form = True
            self.core.flux_continuity = True
            self.core.exact_harmonic = True
        if reference_state is not None:
            if vertical != "sigma":
                raise ValueError("reference_state is implemented for the σ cores")
            # pressure-gradient force and ∇⁴ of T, ln pₛ on the departures from the US standard atmosphere (§46)
            self.core.set_reference_state(reference_state)
        if transport_correction:
            if vertical != "sigma":
                raise ValueError("transport_correction is implemented for the σ core")
            # J(ψ, x) → J(ψ, x + cKx): 1/(4√3) ≈ 0.1443 gives fourth-order phase speed on the same vertices (§33.6)
            self.core.transport_correction = float(transport_correction)
        if spectral_cover:
            if vertical != "sigma":
                raise ValueError("spectral_cover is implemented for the σ core")
            if transport_correction:
                raise ValueError("spectral_cover replaces transport_correction: give one of them")
            # the harmonics n ≤ spectral_cover over the two manifolds carry the rotational transport (design.md §36)
            from ncore.manifold.spectral_cover import SpectralCover

            self.core.set_cover(SpectralCover(self.mesh, int(spectral_cover), quad=2))
            self.core.cover_poisson = bool(cover_poisson)
            self.core.cover_dissipation = float(cover_dissipation)
            if cover_eta and poisson_correction:
                raise ValueError("cover_eta takes the advecting ψ as it is: poisson_correction must be 0")
            self.core.cover_eta = bool(cover_eta)
        if poisson_correction:
            if vertical != "sigma":
                raise ValueError("poisson_correction is implemented for the σ core")
            # the advecting ψ of the Jacobians at fourth order (ψ − p Kψ, p = 1/(8√3) ≈ 0.0722; design.md §34.3)
            self.core.poisson_correction = float(poisson_correction)
        if time_scheme not in ("imex", "midpoint", "rk4"):
            raise ValueError(f"time_scheme must be 'imex', 'midpoint' or 'rk4', got {time_scheme!r}")
        if time_scheme == "midpoint" and vertical != "sigma":
            raise ValueError("time_scheme='midpoint' is implemented for the σ core")
        self.time_scheme = time_scheme
        # Itô energy exchange with a sub-grid reservoir (design.md §21): the energy the ∇⁴ terms remove is stored and
        # given back as a random rotational kick (kwargs of ncore.stochastic.exchange.ItoEnergyExchange). The
        # reservoir is state of the module: call ``self.exchange.reset()`` before a new forecast.
        self.exchange = None
        nd = (pi_field or {}).get("noise_drive") if isinstance(pi_field, dict) else None
        if energy_exchange is None and nd is not None and nd.get("reservoir", True) is not False and dual_variables:
            # design.md §54: a Π law whose random force carries the Itô part brings its own reservoir (route "pi"),
            # so the Itô exchange no longer has to be built into the world by hand
            energy_exchange = {"tau_b_h": 24.0, "init": "zero", "c_visc": 1.0, "c_ape": 1.0, "stability": "local",
                               "release_profile": "mass", "members": int(pi_field.get("members", 1)),
                               "prefill_wm2": "rbar",
                               # design.md §55: the full closure pays every exchange on the path
                               **({"ledger": "pathwise"} if nd.get("closure") == "full" else {}),
                               **dict(nd.get("reservoir") or {}), "route": "pi"}
        if energy_exchange is not None:
            if vertical != "sigma":
                raise ValueError("energy_exchange is implemented for the σ core")
            from ncore.stochastic.exchange import DualItoExchange, ItoEnergyExchange

            # the dual core (design.md §41): losses read on the rhombi, the kick a wind on the rhombi
            exchange_cls = DualItoExchange if dual_variables else ItoEnergyExchange
            ex_kw = dict(energy_exchange)
            if ex_kw.get("prefill_wm2") == "rbar":  # §54: start with the climatological reservoir of the Π law
                ex_kw["prefill_wm2"] = 0.0
                self._prefill_from_pi = True
            self.exchange = exchange_cls(self.core, **ex_kw)
        # Π field (design.md §22): creation and annihilation of ζ, T, ln pₛ anomalies as a Gaussian transition law
        # fitted to the core's past one-day residuals (kwargs of ncore.stochastic.pifield.PiField, ``tables`` = the
        # file written by scripts/pi_field_fit.py). It is part of the core (``self.core.pi``, core v5 of §22.7): the
        # core integrates dx = [Dyn(x) + Π(x, t)] dt. Needs forcings["time"].
        if pi_field is not None:
            if vertical != "sigma":
                raise ValueError("pi_field is implemented for the σ core")
            from ncore.stochastic.pifield import PiField

            self.core.mesh_rotation = rot  # the Π tables hold fields on the vertices of the default mesh
            self.core.pi = PiField(self.core, **dict(pi_field))
            att = getattr(self.core.pi, "attractor", None)
            if att is not None and att.kicks:  # design.md §65.23: the Itô kicks follow the controller's creation factor
                if self.exchange is None or not dual_variables or getattr(self.exchange, "route", "kick") != "kick":
                    raise ValueError("attractor kicks=True needs the dual core's Itô exchange with route='kick'")
                if rot is not None:
                    raise ValueError("attractor kicks=True needs the default mesh (the gate lives on the Π field's vertices)")
                self.exchange.gate = att
            if self.core.pi.drive is not None:  # design.md §54: the Itô reservoir's release drives the random force
                if self.exchange is not None and getattr(self.exchange, "route", "kick") == "pi":
                    self.core.pi.set_exchange(self.exchange)
                    if getattr(self, "_prefill_from_pi", False):
                        self.exchange.prefill = self.exchange._prefill_left = self.core.pi.drive["rbar"]
                elif self.exchange is not None:
                    raise ValueError("pi_field noise_drive with an Itô exchange needs energy_exchange route='pi' "
                                     "(the kick and the random force would both give the reservoir back)")
        # textbook column physics on the fibres (ncore.physics, design.md §14); needs the land–sea mask and, at
        # run time, the surface temperature x["t2m"] (held as a boundary condition) and forcings["time"]
        self.column = None
        if column_physics is not None:
            if vertical != "sigma" or vertical_scheme != "sb81":
                raise ValueError("column_physics needs vertical='sigma' with vertical_scheme='sb81'")
            if lsm is None:
                raise ValueError("column_physics needs the land–sea mask `lsm` [H, W]")
            lsm_m = self.remap.scalar_to_mesh(torch.as_tensor(np.asarray(lsm), dtype=torch.float32))
            self.column = ColumnPhysics(self.core, lsm_m, column_physics)
            # day-of-year climatological temperature [365, Lp, H, W] of the training years for the open
            # thermodynamic port ColumnOptions(newtonian_ref="climatology"), kept on the mesh
            # a buffer, so that Module.to moves it with the rest (design.md §64)
            self.register_buffer("t_clim_mesh", None, persistent=False)
            if t_clim is not None:
                tc = torch.as_tensor(np.asarray(t_clim), dtype=torch.float32)
                self.t_clim_mesh = torch.cat([self.remap.scalar_to_mesh(tc[i:i + 32]) for i in range(0, len(tc), 32)])
            elif self.column.opt.newtonian and self.column.opt.newtonian_ref == "climatology":
                raise ValueError("newtonian_ref='climatology' needs t_clim [365, levels, H, W]")
            self.register_buffer("mesh_lat", torch.as_tensor(self.mesh.lat, dtype=torch.float32), persistent=False)
        # heat field (design.md §23): the eddies' diabatic heating that rides on their vertical motion, applied after
        # every sub-step with the column physics
        self.heat = None
        if heat_field is not None:
            if vertical != "sigma":
                raise ValueError("heat_field is implemented for the σ core")
            from ncore.physics.heat import HeatField
            if self.column is not None:
                land = self.column.land
            elif lsm is not None:
                land = self.remap.scalar_to_mesh(torch.as_tensor(np.asarray(lsm), dtype=torch.float32))
            else:
                raise ValueError("heat_field needs the land–sea mask `lsm` [H, W]")
            self.heat = HeatField(self.core, self.mesh.lat, land, remap=self.remap, **dict(heat_field))
        # commutator neural operator (design.md §23.4): the eddies' transport J(ψ*, T) and mixing ∇·(K∇T) of heat
        self.commutator = None
        if commutator is not None:
            if vertical != "sigma":
                raise ValueError("commutator is implemented for the σ core")
            from ncore.physics.commutator import CommutatorClosure
            self.commutator = CommutatorClosure(self.core, self.mesh.lat, **dict(commutator))
        # state-dependent condensation q → T (design.md §24): the phase operator G_phase = (0, 0, L C/c_p, −C, 0)
        self.condensation = None
        if condensation is not None:
            if vertical != "sigma":
                raise ValueError("condensation is implemented for the σ core")
            from ncore.physics.moist import CondensationField
            ckw = dict(condensation)
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            if ckw.get("heat_clim") == "era5":
                ckw["heat_clim"] = os.path.join(root, "docs", "results", "moist", "heating_clim.npz")
            elif ckw.get("heat_clim") == "model":  # the model's own conditional mean (design.md §25)
                ckw["heat_clim"] = os.path.join(root, "docs", "results", "moist", "heating_clim_model.npz")
            elif ckw.get("heat_clim") and not os.path.isabs(ckw["heat_clim"]) and not os.path.exists(ckw["heat_clim"]):
                ckw["heat_clim"] = os.path.join(root, ckw["heat_clim"])
            if ckw.get("omega_sd") == "era5":
                ckw["omega_sd"] = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                               "docs", "results", "moist", "sigma_omega_2017.npz")
            self.condensation = CondensationField(self.core, mesh_lat=self.mesh.lat, **ckw)
        # panel 1's heating (design.md §65.29): the anomaly of the fine grid's latent and sensible heating that a
        # network infers from the coarse state at the start of every forecast day, held over the day as a temperature
        # rate with the vapour the rain takes (kwargs of ncore.physics.inferred_heating.InferredHeating)
        self.inferred = None
        if inferred_heating is not None:
            if vertical != "sigma":
                raise ValueError("inferred_heating is implemented for the σ core")
            from ncore.physics.inferred_heating import InferredHeating
            ikw = dict(inferred_heating)
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            for k in ("file", "reference"):  # paths of a world's arg are given from the repository's root
                if ikw.get(k) and not os.path.isabs(ikw[k]) and not os.path.exists(ikw[k]):
                    ikw[k] = os.path.join(root, ikw[k])
            self.inferred = InferredHeating(self.core, self.mesh.lat, self.mesh.lon, levels_hpa, lat_deg, lon_deg, **ikw)
            pi = getattr(self.core, "pi", None)
            if pi is not None:  # the mesh's harmonics, for min_degree and the random part
                self.inferred.set_modes(pi.fwd, pi.inv, pi.deg)
        # panel 1 as a network (design.md §65.31): the day's model error inferred from the state every forecast day starts
        # from, as the day's own sources of the Π field and of the vapour (kwargs of ncore.stochastic.panel.DayPanel)
        # and the operator of the day (§65.32): the flow-matching draw of the rest of that error, for every member, from
        # the state and the topology of the refined field, which it carries on (kwargs of ncore.stochastic.day_operator)
        # ``end_panel``: panel 1 at the day's end instead (kwargs of ncore.stochastic.panel.end_panel), what the annihilation leaves;
        # "later": the file of another one for the days that set out from a day of the forecast (§65.54)
        # ``fine``: what the grid's fields hold beyond the mesh's state (kwargs of ncore.stochastic.fine.FinePart), inferred and
        # drawn at the end of every day instead of carried along from the start; with "known" panel 1 and the operator are shown
        # a start of a later day without the draws in its fine part, which are noise to them
        self.panel = self.end_panel = self.later_panel = self.operator = self.fine = None
        if panel is not None or end_panel is not None or operator is not None or fine is not None:
            from ncore.stochastic.day_operator import DayOperator
            from ncore.stochastic.fine import FinePart
            from ncore.stochastic.panel import DayPanel, end_panel as panel_at_the_end
            pi = getattr(self.core, "pi", None)
            if pi is None or pi.evolution != "flow":
                raise ValueError("panel and operator give sources to a Π field of the flow form")
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

            def rooted(kw):
                away = {k: kw[k] for k in ("file", "later", "refined", "level", "radial", "matched", "net") if kw.get(k) and not os.path.isabs(kw[k]) and not os.path.exists(kw[k])}
                return {**kw, **{k: os.path.join(root, v) for k, v in away.items()}}

            if panel is not None:
                self.panel = DayPanel(pi, levels_hpa=levels_hpa, **rooted(panel))
            if end_panel is not None:
                if pi.annihilation is None:
                    raise ValueError("end_panel reads what the annihilation leaves: the tables of the Π field have none")
                kw = rooted(end_panel)
                later = kw.pop("later", None)
                self.end_panel = panel_at_the_end(pi, levels_hpa=levels_hpa, **kw)
                if later is not None:
                    self.later_panel = panel_at_the_end(pi, levels_hpa=levels_hpa, **{**kw, "file": later})
            if operator is not None:
                self.operator = DayOperator(pi, levels_hpa=levels_hpa, **rooted(operator))
                if self.operator.at_end and pi.annihilation is None:
                    raise ValueError("what the operator draws belongs to the day's end, after an annihilation: the tables have none")
                if self.operator.matched is not None and self.end_panel is None:
                    raise ValueError("the flow is shown what panel 1 knows of the day: there is none")
            if fine is not None:
                if pi.annihilation is None:
                    raise ValueError("the fine part is renewed at the end of a day that closes with an annihilation: the tables have none")
                self.fine = FinePart(pi, levels_hpa=levels_hpa, **rooted(fine))
                if self.fine.net is not None and self.end_panel is None:
                    raise ValueError("the network of the fine part is shown what the day needed: there is no panel 1 to say it")
        self.restarts = getattr(getattr(self.core, "pi", None), "annihilation", None) is not None  # every day like the first
        if self.restarts and not self.day_means:
            raise ValueError("the annihilation of the day's end belongs to a core that hands out the mean of the day (day_means)")
        self.yesterday = None  # what the day before a forecast needed [B, P, V] (``Forecaster.pi_warm_start``), read by the annihilation
        self.dual_variables = bool(dual_variables)
        if dual_variables:
            bad = {"transport_correction": transport_correction, "poisson_correction": poisson_correction,
                   "spectral_cover": spectral_cover, "hyper_heating": hyper_heating,
                   "heat_field": heat_field, "commutator": commutator,
                   "condensation": condensation, "stochastic": stochastic, "physics": physics}
            bad = [k for k, v in bad.items() if v]
            if bad or vertical != "sigma" or time_scheme != "imex" or self.remap_in is None:
                raise ValueError(f"dual_variables needs the σ core, time_scheme='imex', input_remap 'stokes' or 'face' "
                                 f"and none of {bad}")
            # the vertex core's Casimir dissipation of the absolute vorticity becomes the anticipated potential
            # vorticity of the C-grid (both diffuse q along the stream, K = τ|u|² vs ½τ|u|²)
            self.core.apvm_tau = float(casimir_tau_s) * apvm_scale
            self.core.casimir_tau = 0.0
            self.remap_in.add_dual_edges(self.core.dual)
        # first_day (design.md §65.70): {"ke_corners": 0.0, "cfl_total": None, "dry_adjustment": False}, what of the core is
        # not so on the first day of a forecast. A panel answers for the core on whose days it was taught: what a mended core
        # moves in the day from the analysis (10 m²/s² of z500) it leaves in the forecast, where it grows with the error.
        # The mendings are for the later days, whose jets are the forecast's own
        self.first_day = dict(first_day or {})
        if self.first_day:
            if set(self.first_day) - {"ke_corners", "cfl_total", "dry_adjustment"} or self.first_day.get("ke_corners"):
                raise ValueError(f"first_day knows ke_corners (only 0), cfl_total and dry_adjustment, not {first_day}")
            if not dual_variables or self.column is None or not continuous_mesh:
                raise ValueError("first_day needs dual_variables, column_physics and continuous_mesh")
            if "ke_corners" in self.first_day:
                del self.first_day["ke_corners"]
                self.first_day["KE_drive"] = self.core.KE
        self._later_days = {k: getattr(self.column.opt if k == "dry_adjustment" else self.core, k) for k in self.first_day}
        self.step_seconds = step_hours * 3600.0
        self.n_substeps = n_substeps
        self.physics = physics
        self.levels = np.asarray(levels_hpa)
        # large-scale condensation of supersaturated vapour after each step (see ncore.dynamics.moisture)
        self.saturation_adjustment = saturation_adjustment
        self.register_buffer("p_levels", torch.as_tensor(self.levels * 100.0, dtype=torch.float32)[:, None, None],
                             persistent=False)
        # per pressure level upper bound of q (the training years' maximum): the stratospheric cold trap
        self.register_buffer("q_max", None if q_max is None else
                             torch.as_tensor(np.asarray(q_max), dtype=torch.float32)[:, None, None], persistent=False)
        self.noise = None
        if stochastic:
            from ncore.stochastic import StochasticForcing

            kw = {} if noise_fields is None else {"fields": tuple(noise_fields)}
            self.noise = StochasticForcing(self.core, len(self.levels), **kw)

    @property
    def pi(self):
        """The core's Π field (design.md §22), or None."""
        return getattr(self.core, "pi", None)

    @property
    def variables(self) -> tuple[str, ...]:
        return VARS + (("sp",) if self.vertical == "sigma" else ())

    # ------------------------------------------------------------------ encode / decode
    def device(self) -> torch.device:
        """Where the model's tensors live (``Module.to`` moves them; design.md §64)."""
        for t in self.buffers():
            return t.device
        return torch.device("cpu")

    def on_device(self, d: dict | None) -> dict | None:
        """The tensors of a state or forcing dict on the model's device. The dict itself when nothing has to move, so
        that ``forward`` still recognises yesterday's output as the state it continues (continuous_mesh)."""
        if d is None:
            return None
        dev = self.device()
        if all(not isinstance(v, torch.Tensor) or v.device == dev for v in d.values()):
            return d
        return {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in d.items()}

    def encode(self, x: dict[str, torch.Tensor]):
        x = self.on_device(x)
        if self.vertical == "sigma":
            return self._encode_sigma(x)
        return self._encode_isobaric(x)

    def diagnose(self, s) -> dict[str, torch.Tensor]:
        if self.vertical == "sigma":
            return self._diagnose_sigma(s)
        return self._diagnose_isobaric(s)

    def _encode_sigma(self, x: dict[str, torch.Tensor]) -> SigmaState:
        """Pressure-level columns → σ levels at p = σ pₛ (linear in ln p; lapse-rate T below 1000 hPa)."""
        sc = self.remap_in if self.input_remap == "face" else self.remap  # the map of the scalars
        lnps = torch.log(sc.scalar_to_mesh(x["sp"]))
        tgt = self._ln_layer_pressure(lnps)  # [B, Lσ, V] ln p of the model levels
        src = self.ln_p_levels

        def col(f):  # f: [B, Lp, V]
            val, _, _ = interp_fixed_source(f, src, tgt)
            return val

        t_p = sc.scalar_to_mesh(x["t"])
        temp, _, below = interp_fixed_source(t_p, src, tgt)
        temp = torch.where(below, t_p[..., -1:, :] * torch.exp(_EXP * (tgt - src[-1])), temp)  # p > 1000 hPa
        q = col(sc.scalar_to_mesh(x["q"]))
        if self.input_remap == "face":
            q = q.clamp_min(0.0)  # the harmonic map is not positive
        if getattr(self, "dual_variables", False):
            # u_e along every A edge (line average from the harmonics) on the pressure levels, moved to the σ surfaces
            # of the edge's column (ln pₛ there: the mean of the edge's two cells)
            from ncore.dynamics.sigma_dual import SigmaDualState

            u_p = self.remap_in.winds_to_dual_edges(x["u"], x["v"])  # [B, Lp, E]
            lnps_e = self.core.C2E(lnps)
            u, _, _ = interp_fixed_source(u_p, src, self._ln_layer_pressure(lnps_e))
            return SigmaDualState(u, temp, q, lnps)
        if self.remap_in is not None:
            # winds as a 1-form on the rhombi (design.md §33.7): circulation along and flux across every dual edge on
            # the pressure levels, moved to the σ surfaces in the column of the crossing point (pₛ there: the mean of
            # the A edge's two vertices), then Stokes and Gauss on the dual cells
            rin = self.remap_in
            circ_p, flux_p = rin.winds_to_edges(x["u"], x["v"])  # [B, Lp, E]
            lnps_e = 0.5 * (lnps.index_select(-1, rin.edge_i) + lnps.index_select(-1, rin.edge_j))
            tgt_e = self.ln_sigma[:, None] + lnps_e.unsqueeze(-2)
            circ, _, _ = interp_fixed_source(circ_p, src, tgt_e)
            flux, _, _ = interp_fixed_source(flux_p, src, tgt_e)
            zeta, div = rin.edges_to_vortdiv(circ, flux)
            return SigmaState(zeta, div, temp, q, lnps)
        u_p = self.remap.vector_to_mesh(x["u"], x["v"])  # [B, Lp, V, 3]
        u_xyz = torch.stack([col(u_p[..., i]) for i in range(3)], -1)
        r = self.ops.unit_xyz
        u_xyz = u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r
        zeta, div = self.ops.vort_div(u_xyz)
        return SigmaState(zeta, div, temp, q, lnps)

    def _ln_layer_pressure(self, lnps: torch.Tensor) -> torch.Tensor:
        """ln p of the model levels over a column of surface pressure exp(lnps) [B, N] → [B, L, N]: ln σ + ln pₛ for
        σ layers, ln(a + b pₛ) for hybrid ones (design.md §48)."""
        if getattr(self.core, "hybrid", None) is None:
            return self.ln_sigma[:, None] + lnps.unsqueeze(-2)
        return torch.log(self.core.layer_pressure(torch.exp(lnps)))

    def _diagnose_sigma(self, s: SigmaState) -> dict[str, torch.Tensor]:
        """σ (or hybrid) levels → ERA5 pressure levels (u, v, t, z, q) and sp, on the mesh."""
        u_xyz, zeta_v, div_v = self.core.vertex_kinematics(s)
        hybrid = getattr(self.core, "hybrid", None) is not None
        phi = self.core.geopotential(s.temp, s.q, lnps=s.lnps) if hybrid else self.core.geopotential(s.temp, s.q)
        tv = self.core.virtual_temperature(s.temp, s.q)
        tgt = self.ln_p_levels[:, None] - s.lnps.unsqueeze(-2)  # ln(P/pₛ) of each pressure level, [B, Lp, V]
        if hybrid:  # ln(p_k/pₛ) of the model levels differs between columns
            src = self._ln_layer_pressure(s.lnps) - s.lnps.unsqueeze(-2)
            interp = interp_column_source
            src_top, src_bot = src[..., :1, :], src[..., -1:, :]
        else:
            src = self.ln_sigma
            interp = interp_fixed_source
            src_top, src_bot = src[0], src[-1]

        def col(f):
            val, _, _ = interp(f, src, tgt)
            return val

        t, above, below = interp(s.temp, src, tgt)  # above: P < p_1 ; below: P > p_L
        phi_p = col(phi)
        TL, TvL, phiL = s.temp[..., -1:, :], tv[..., -1:, :], phi[..., -1:, :]
        ratio = torch.exp(_EXP * (tgt - src_bot))  # (P/p_L)^{RΓ/g}
        t = torch.where(below, TL * ratio, t)
        phi_p = torch.where(below, phiL + (GRAVITY * TvL / LAPSE) * (1 - ratio), phi_p)
        phi_p = torch.where(above, phi[..., :1, :] + R_DRY * tv[..., :1, :] * (src_top - tgt), phi_p)
        q = col(s.q)
        u = torch.stack([col(u_xyz[..., i]) for i in range(3)], -1)
        out = {"u_xyz": u, "t": t, "q": q, "z": phi_p, "sp": torch.exp(s.lnps)}
        if self.remap_out is not None:  # ζ, δ on the pressure levels (vertex columns, linear in ln p)
            out["zeta"], out["div"] = col(zeta_v), col(div_v)
        return out

    def _encode_isobaric(self, x: dict[str, torch.Tensor]) -> CoreState:
        """x: u, v, t, z (geopotential, m²/s²), q, each [B, L, H, W] in physical units."""
        u_xyz = self.remap.vector_to_mesh(x["u"], x["v"])
        r = self.ops.unit_xyz
        u_xyz = u_xyz - (u_xyz * r).sum(-1, keepdim=True) * r  # tangent projection
        zeta, div = self.ops.vort_div(u_xyz)
        temp = self.remap.scalar_to_mesh(x["t"])
        q = self.remap.scalar_to_mesh(x["q"])
        phib = self.remap.scalar_to_mesh(x["z"][:, -1])
        return CoreState(zeta, div, temp, q, phib)

    def _diagnose_isobaric(self, s: CoreState) -> dict[str, torch.Tensor]:
        psi, chi = self.core.streamfunctions(s)
        return {
            "u_xyz": self.ops.velocity_xyz(psi, chi),
            "t": s.temp,
            "q": s.q,
            "z": self.core.geopotential(s.temp, s.phib),
        }

    def to_grid_increment(self, d0: dict, d1: dict) -> dict[str, torch.Tensor]:
        if self.remap_out is not None and "zeta" in d0:
            du, dv = self.remap_out.vortdiv_to_grid(d1["zeta"] - d0["zeta"], d1["div"] - d0["div"])
            rm = self.remap_out
        else:
            du, dv = self.remap.vector_to_grid(d1["u_xyz"] - d0["u_xyz"])
            rm = self.remap
        out = {"u": du, "v": dv}
        for k in ("t", "z", "q", "sp"):
            if k in d0:
                out[k] = rm.scalar_to_grid(d1[k] - d0[k])
        return out

    def own_word(self, s) -> dict[str, torch.Tensor]:
        """What the core's state ``s`` (or the state that fields on the grid are read into) says of the grid's fields."""
        d = self.diagnose(self.encode(s) if isinstance(s, dict) else s)
        return self.to_grid_increment({k: torch.zeros_like(v) for k, v in d.items() if isinstance(v, torch.Tensor)}, d)

    # ------------------------------------------------------------------ one step
    def balance(self, s, forcing=None):
        """Slow-manifold initialisation of a core state (identity unless ``initialization='nnmi'``); ``forcing``
        (s ↦ tendency) makes it diabatic."""
        if self.initialization != "nnmi":
            return s
        if hasattr(self.core, "nnmi"):  # the dual core's own NNMI (δ on A's cells, the wind on the rhombi)
            if forcing is not None:
                return self.core.nnmi(s, n_iter=2 * self.init_iters, period_cutoff_h=self.init_cutoff_h, relax=0.5,
                                      forcing=forcing)
            return self.core.nnmi(s, n_iter=self.init_iters, period_cutoff_h=self.init_cutoff_h)
        if forcing is not None:  # the forced iteration overshoots at full step: half steps, twice as many
            return machenhauer(self.core, s, n_iter=2 * self.init_iters, period_cutoff_h=self.init_cutoff_h,
                               method=self.init_method, relax=0.5, forcing=forcing)
        return machenhauer(self.core, s, n_iter=self.init_iters, period_cutoff_h=self.init_cutoff_h,
                           method=self.init_method)

    def _diabatic_forcing(self, bc, forcings):
        """Tendency s ↦ (column(s, dt) − s)/dt (+ learned physics) for the diabatic NNMI, dt = one sub-step."""
        dt = self.step_seconds / self.n_substeps

        def f(s):
            q = s.map(torch.zeros_like)
            if self.column is not None and bc is not None:
                q = self.column(s, dt, bc)[0].map(lambda a, b: (a - b) / dt, s)
            if self.init_diabatic == "all" and self.physics is not None:
                q = q + self.physics(s, self, forcings)
            return q

        return f

    def shifted(self, s, b: torch.Tensor, doy=None):
        """The core state ``s`` moved by the rows ``b`` [B, P, V] of the Π field: ζ and T of the layers, ln pₛ, and by those
        of the vapour after them (``annihilation.Vapour``, on the days ``doy``)."""
        r = self.pi.rows
        z, t, p = (b[:, r[k]].to(s.temp) for k in ("zeta", "temp", "lnps"))
        q = s.q if b.shape[1] == self.pi.P else self.pi.annihilation.vapour.added(s.q, b[:, self.pi.P:], doy)
        if hasattr(s, "u"):
            return type(s)(s.u + self.core.wind_increment(z), s.temp + t, q, s.lnps + p[:, 0])
        return type(s)(s.zeta + z, s.div, s.temp + t, q, s.lnps + p[:, 0])

    def _as_taught(self, first: bool):
        """Puts the core of a forecast's first day in place (``first_day``), or that of the later ones."""
        for name, value in self.first_day.items():
            box = self.column.opt if name == "dry_adjustment" else self.core
            setattr(box, name, value if first else self._later_days[name])

    def forward(self, x: dict[str, torch.Tensor], forcings: dict[str, torch.Tensor] | None = None) -> dict:
        x, forcings = self.on_device(x), self.on_device(forcings)
        self.offset = drawn = None  # the day's own: from panel 1's network, and the operator's random part
        bc = None
        if self.column is not None:
            if "t2m" not in x or forcings is None or "time" not in forcings:
                raise ValueError("column physics needs x['t2m'] (surface temperature) and forcings['time']")
            bc = {"ts": self.column.surface_temperature(self.remap.scalar_to_mesh(x["t2m"])),
                  "insolation": daily_insolation(self.mesh_lat, forcings["time"])}
            if self.t_clim_mesh is not None:
                bc["t_ref_p"] = self.t_clim_mesh[day_of_year(forcings["time"]).to(self.t_clim_mesh.device)]
                bc["ln_p"] = self.ln_p_levels
        follows = self.continuous_mesh and self._last is not None and x is self._last[0]
        self.lead = self.lead + 1 if follows else 0
        self._as_taught(self.lead == 0)
        if follows and not self.restarts:
            s0 = seen = self._last[1]  # the mesh state where yesterday ended (no encode, no balance)
            if self.day_means:  # what was handed out is the mean of the day: that end on the grid, and what of the
                x, seen = self._last[2:]  # mesh it was read off (the state with its offset)
        else:
            if follows:  # the day's end as it was handed out, on the grid and on the mesh: a start like an analysis
                x, e0 = self._last[2:]
            else:
                e0 = self.encode(x)
                if hasattr(self.core, "reset_partner"):
                    self.core.reset_partner()  # a new forecast: the partners start empty
                if self.inferred is not None:
                    self.inferred.reset()
                for part in (self.panel, self.operator):
                    if part is not None:
                        part.reset()
            s0 = seen = self.balance(e0, self._diabatic_forcing(bc, forcings) if self.init_diabatic else None)
            if not follows:
                self.began = (e0, s0)  # the forecast's analysis on the mesh and what the balance made of it
        tend = None
        if self.physics is not None:
            tend = self.physics(s0, self, forcings)
        if self.inferred is not None:
            if forcings is None or "time" not in forcings:
                raise ValueError("inferred_heating needs forcings['time'] (the season of its climate)")
            extra = self.inferred(x, s0, day_of_year(forcings["time"]))
            tend = extra if tend is None else tend + extra
        doy = None
        if self.pi is not None:
            if forcings is None or "time" not in forcings:
                raise ValueError("pi_field needs forcings['time'] (the season of its source)")
            doy = day_of_year(forcings["time"])
            if self.panel is not None:
                self.pi.push, self.pi.push_q, self.offset = self.panel(x, doy)
            if self.operator is not None and not self.operator.at_end:
                g, drawn = (None, None) if self.operator.silent else self.operator(x, doy)
                plus = lambda p, q: q if p is None else p if q is None else p + q  # noqa: E731
                self.pi.push = plus(self.pi.push if self.panel is not None else None, g)
        noise = None
        if self.noise is not None and self.physics is not None:
            tscale = {f: getattr(self.physics, f"{f}_tscale") for f in ("zeta", "div", "temp", "q", "phib")}
            tscale["surface"] = tscale.pop("phib")
            noise = lambda s, dt: self.noise.increment(s, dt, self.step_seconds, tscale)  # noqa: E731
        column = None
        if self.column is not None:
            column = lambda s, dt: self.column(s, dt, bc)[0]  # noqa: E731
        if self.heat is not None:
            if forcings is not None and "time" in forcings:
                self.heat.set_day(day_of_year(forcings["time"]))
            base = column
            column = lambda s, dt: self.heat(self.core, base(s, dt) if base is not None else s, dt)  # noqa: E731
        if self.commutator is not None:
            base2 = column
            column = lambda s, dt: self.commutator(self.core, base2(s, dt) if base2 is not None else s, dt)  # noqa: E731
        if self.condensation is not None:
            if forcings is not None and "time" in forcings:
                self.condensation.set_day(day_of_year(forcings["time"]))
            base3 = column
            column = lambda s, dt: self.condensation(self.core, base3(s, dt) if base3 is not None else s, dt)  # noqa: E731
        kw = {} if self.exchange is None else {"exchange": self.exchange}
        passed = []
        if self.day_means:
            every = self.n_substeps // self.day_means
            kw["tap"] = lambda k, s: passed.append(s) if k % every == 0 else None
        s1 = self.core.integrate(s0, self.step_seconds, self.n_substeps, forcing=tend, noise=noise, column=column,
                                 scheme=self.time_scheme, doy=doy, **kw)
        d0, came = self.diagnose(seen), passed

        def lived(p, h):
            """What becomes of the rows ``p`` [B, P, V] that enter the state after ``h`` of the day's ``day_means`` parts: the
            rest of the day once more with them, less the day as it was, at its end and in its mean [B, 2P, V]."""
            H, there, pack = self.day_means, [], self.pi.annihilation.pack
            self.core.integrate(self.shifted(came[h - 1] if h else s0, p, doy), self.step_seconds * (H - h) / H, every * (H - h), forcing=tend,
                                column=column, scheme=self.time_scheme, doy=doy, tap=lambda k, s: there.append(s) if k % every == 0 else None)
            d = [pack(a, doy) - pack(b, doy) for a, b in zip(there, came[h:])]
            return torch.cat([d[-1], sum(d) / H], 1)

        def on_grid(s):
            inc = self.to_grid_increment(d0, self.diagnose(s))
            y = {k: x[k] + inc[k] for k in self.variables}
            if "t2m" in x:  # boundary condition, persisted
                y["t2m"] = x["t2m"]
            y["q"] = y["q"].clamp_min(0)
            if self.saturation_adjustment:
                y["q"], y["t"] = saturation_adjustment(y["q"], y["t"], self.p_levels, q_max=self.q_max)
            return y

        if not self.day_means:
            y = on_grid(s1)
            if self.continuous_mesh:
                self._last = (y, s1)
            return y
        # the offset between nature's state and the core's own (truth − core, the same at every hour of the day): what a
        # start from an analysis turns into within hours and what no source removes. It belongs to what is read off the
        # core, not to its state, which goes on as it is.
        off = self.offset
        if self.pi is not None and getattr(self.pi, "offset", None) is not None:
            c = self.pi.seasonal(self.pi.offset, doy)
            off = c if off is None else off + c
        if off is not None:
            passed = [self.shifted(s, off) for s in passed]
        if drawn is not None:
            passed = [self.shifted(s, drawn) for s in passed]
        if not self.restarts:
            self.passed = passed  # the states of the day on the mesh
            states = [on_grid(s) for s in passed]
            y = {k: torch.stack([z[k] for z in states]).mean(0) for k in states[0]}
            self._last = (y, s1, states[-1], passed[-1])
            return y
        # Annihilation, what panel 1 knows of the rest, and creation (design.md §65.32) act on what is handed out: the
        # core's own state with what the balance took from the start put back. The next day starts from that state as from
        # an analysis, balance and all: every day of a forecast is the day that they were fitted on.
        law = self.pi.annihilation
        P, start = law.P, law.pack(e0, doy)
        held = self.held = start - law.pack(s0, doy)
        own = self.handed = [law.pack(s, doy) + held for s in passed]
        before = self.needed if follows else self.yesterday  # what the last day needed at its end
        gone = law(own, start, doy, before)
        passed = self.passed = [self.shifted(s, g + law.yearly(h, doy, self.lead), doy) for h, (s, g) in enumerate(zip(passed, gone))]
        shown = self.fine.told if self.lead > 0 and self.fine is not None and self.fine.known else x
        made = self._made(shown, doy, [s + g for s, g in zip(own, gone)], before, follows, lived)
        end, self.needed = passed[-1], gone[-1]
        if made is not None:
            end, self.needed = self.shifted(end, made[:, :P], doy), gone[-1] + made[:, :P]
            passed = [self.shifted(s, made[:, P:], doy) for s in passed]
        states = [on_grid(s) for s in passed]
        y = {k: torch.stack([z[k] for z in states]).mean(0) for k in states[0]}
        last = states[-1] if made is None else on_grid(end)
        if self.fine is not None:
            random = self.operator is not None and self.operator.at_end and not self.operator.silent
            seen = None if made is None else (shown, doy, self.arrival, torch.zeros_like(start) if before is None else before, made)
            y, last = self.fine(x, self.own_word(e0), y, last, doy, random, seen)
        self._last = (y, s1, last, self.shifted(end, held, doy))
        return y

    def _made(self, x, doy, hours, before, follows=True, lived=None):
        """What the day's end is given beside the annihilation [B, 2P, V], for the rows of the state the next day sets out
        from and of the mean of the day: what panel 1 knows of the rest and the operator's draw of what nobody knows, with
        the size panel 1 gives it (design.md §65.32). ``hours``: the rows of the day's states once the annihilation has acted;
        what they differ by between the members is what an operator with ``lived`` makes a share of its draw of. ``lived(p, h)``:
        what becomes of rows that enter the state inside the day, for an operator with ``inside``."""
        end = hours[-1]
        op = self.operator if self.operator is not None and self.operator.at_end and not self.operator.silent else None
        if self.end_panel is None and op is None:
            return None
        made = size = None
        arrival = self.arrival = end - self.pi.seasonal(self.pi.annihilation.forecast[-1].to(end), doy)
        before = torch.zeros_like(end) if before is None else before
        panel = self.end_panel if self.later_panel is None or self.lead == 0 else self.later_panel
        if panel is not None:
            made, size = panel(x, doy, arrival, before)
        grown = None
        if self.operator is not None and self.operator.lived is not None:
            self.grown = torch.cat([end, torch.stack(hours).mean(0)], 1)
            self.grown = self.grown if made is None else self.grown + made
            grown = self.grown if follows else self.operator.first
            if op is not None and grown is not None:
                grown = op.departures(grown) / (1.0 if size is None else size)
        if op is not None:
            level = later = 1.0 if op.level is None else op.level[min(self.lead, len(op.level) - 1)]
            if op.matched is not None and op.level is not None:
                level = op.level[0]  # the flow is given the draw of a first day, on which it has learnt; what it has made of it grows with the later days
            sized = lambda w: w if size is None else ((w * size) @ self.pi.fwd * level) @ self.pi.inv  # noqa: E731
            if op.inside is None:
                w = sized(torch.cat(op(x, doy, arrival, before, grown), 1))
                if op.matched is not None:  # to where it belongs on that day
                    w = op.matched(x, doy, arrival, before, made, panel.said, size, w)
                    w = w if later is level else (w @ self.pi.fwd * (later / level)) @ self.pi.inv
            else:
                w = None

                def live(u):
                    nonlocal w
                    w = sized(u)
                    w = op.grown_inside(w, lived(w[:, :op.P], round(op.inside * self.day_means)))
                    return w if size is None else w / size

                moved = torch.cat(op(x, doy, arrival, before, grown, live), 1)
                w = w + sized(moved)
            self.known, self.created, made = made, w, w if made is None else made + w
            self.returned = None if op.radial is None else op.radial(arrival + made[:, :arrival.shape[1]], doy)  # the further out, the more of it goes
            if self.returned is not None:
                made = made + self.returned
            op.settle(self._settled(hours, made, doy) if op.by_hours else [arrival + made[:, :arrival.shape[1]]], doy)
        return made

    def _settled(self, hours, made, doy):
        """The rows [B, P, V] of the day's states ``hours`` once ``made`` [B, 2P, V], known for the day's end and for its mean, is in them; departures from
        their yearly cycles."""
        law = self.pi.annihilation
        return [x - self.pi.seasonal(law.forecast[h].to(x), doy) + w for h, (x, w) in enumerate(zip(hours, law.spread(made)))]


def day_of_year(t) -> torch.Tensor:
    """0-based day of year (≤ 364) of UTC unix times, the middle of a daily-mean record."""
    import datetime as _dt

    out = []
    for v in torch.as_tensor(t, dtype=torch.float64).reshape(-1).tolist():
        d = _dt.datetime.fromtimestamp(v + 43200, tz=_dt.timezone.utc)
        out.append(min(d.timetuple().tm_yday - 1, 364))
    return torch.tensor(out, dtype=torch.long)


def z_to_height(z: torch.Tensor) -> torch.Tensor:
    return z / GRAVITY
