"""Π field: creation and annihilation of the resolved fields as a statistical field theory (design.md §22).

A quantum field is built from a canonical pair: the field ϕ and its conjugate momentum Π give the annihilation and
creation operators, a(k) = ∫ e^{−ikx}(iΠ + ωϕ), H = Σ ω a†a (Srednicki eqs. 3.21–3.28). The statistical counterpart of
that pair is the fluctuating quantity x and the random force y conjugate to it (Landau & Lifshitz, Statistical
Physics §121–124):

    ẋ_i = −γ_ik X_k + y_i ,   X_i = −∂S/∂x_i = β_ik x_k ,   ⟨y_i(t) y_k(t+τ)⟩ = (γ_ik + γ_ki) δ(τ)      (124.9–124.11)

The relaxation −γX removes what is there (annihilation: it acts in proportion to the amplitude), the random force y
puts in what is not (creation), and the Gaussian weight exp(−½ β_ik x_i x_k) of §113 is the probability matrix that
ties the two: a relaxation without its random force is only valid for x far above its mean fluctuation (§121).

Here x are the anomalies of the σ core's state from a seasonal mean (ζ and T on the L layers and ln pₛ, P = 2L + 1
numbers per Laplace–Beltrami mode), and the pair is not postulated but fitted to the past: for every initial day of
the training years the core is run one day, and the residual d = analysis − forecast is written as

    d = J(season, vertex) + B_n [x′, ∂_λ x′] + y ,     y ~ N(0, Q_n)                       n = total wavenumber

J is the source (creation that does not depend on the state: the mean generation the core lacks), B_n the part
proportional to the amplitude (annihilation where it damps, stimulated creation where it amplifies; the ∂_λ columns
are the generator of rotations about the Earth's axis, the part of the kinetic coefficients that is odd in Ω for a
rotating body, §122), and Q_n the covariance of the spontaneous creation. By the isotropy of the sphere the matrices
depend on the mode only through its degree n (Schur), so each is estimated from (2n + 1) × days samples. The fit is
the maximum of the Gaussian path probability (the minimum of the Onsager–Machlup action Σ ½ yᵀQ⁻¹y), i.e. a ridge
regression of the residuals and the covariance of what is left.

Time evolution between creation and annihilation. What the Π field has made is part of the state and is carried by
the core's own flow (advection, rotation, adjustment): that is the Hamiltonian between a† and a. The process itself
has two forms here (``evolution``):

  "day"   the one-day transition law: J + B_n[x′, ∂_λx′] + y from the first state of the day, held over the day as
          a constant forcing, one draw of y per day.
  "flow"  the generator of that transition: dx = [core(x) + (J + A_n[x′(t), ∂_λx′(t)] + π(t))/T] dt, T = one day.
          A_n is fitted on the mean state of the day ½(x₀ + x_forecast), so it acts on what is there at every
          sub-step, and the random force is a process with a lifetime: π ← ρ_n π + (1 − ρ_n²)^½ S_n^½ z per sub-step
          (the discrete Ornstein–Uhlenbeck process, correlation e^{−λ|τ|} of Landau 121.14), with ρ_n and S_n set
          so that its one-day mean has the fitted covariance Q_n and the fitted day-to-day correlation.

The work the Π forcing does on the flow is booked along the trajectory, E(x + Δt F) − E(x) per sub-step (the second
order term is the Itô term of the random force), in ``PiField.book`` (J/m²).

With ``members`` = M the random forces of the M adjacent members of an initial state are centred (Σ y = 0), as the
Wiener increments of the Itô exchange (§21.4).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
from torch import nn

from ncore.dynamics.sigma import CP_DRY, GRAVITY
from ncore.stochastic.exchange import layer_dp
from ncore.stochastic import rng

__all__ = ["PiField", "PiForcing", "season_basis", "fit_seasonal", "fit_operator", "degrees", "FIELDS", "ALL_FIELDS",
           "past_momentum", "day_mean_momentum", "LEDGER_BANDS"]

YEAR_DAYS = 365.25
# the components of the state the law reads and writes: layered fields in this order, then ln pₛ (always last)
FIELDS = ("zeta", "temp", "lnps")  # §22: vorticity, temperature, surface pressure
ALL_FIELDS = ("zeta", "div", "temp", "q", "lnps")  # §27: + divergence and water vapour (the Lagrangian law)
LATENT = 2.501e6  # J/kg, latent heat of vaporisation (the ledger's latent energy)


def layout(fields, L: int) -> dict:
    """Row slices of every field in the packed vector [P]: layered fields take L rows each, ln pₛ one row."""
    out, i = {}, 0
    for f in fields:
        n = 1 if f == "lnps" else L
        out[f] = slice(i, i + n)
        i += n
    return out


def season_basis(doy) -> torch.Tensor:
    """[N, 3]: 1, cos, sin of the annual cycle at the 0-based days of year ``doy``."""
    a = 2 * math.pi * torch.as_tensor(doy, dtype=torch.float64).reshape(-1) / YEAR_DAYS
    return torch.stack([torch.ones_like(a), torch.cos(a), torch.sin(a)], -1)


LEDGER_BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13+": (13, 10**6)}  # the scales of the Kähler ledger (§28)
LAT_KINDS = ("mx", "mdx", "mmx", "mmdx")  # the law's latitude part reads μ x′, μ ∂_λx′, μ² x′, μ² ∂_λx′ (μ = sin φ)


def past_momentum(hist, xbar: torch.Tensor, doy, tau_p: float) -> torch.Tensor:
    """The conjugate momentum Π at the start of a day from the analyses before it (design.md §28.3).

    Π is the leaky integral of the tendency, Π(t) = ∫ e^{−(t−s)/τ} ẋ(s) ds. With the state changing at a constant
    rate within each past day, the day from d − j − 1 to d − j gives τ(1 − a) aʲ [x′(d − j) − x′(d − j − 1)],
    a = e^{−1/τ}. ``hist``: the packed states [N, P, V] of the days d, d − 1, d − 2, … (newest first, at least two);
    ``xbar`` [3, P, V] the seasonal mean state (the anomalies are taken about it); ``doy`` [N] the day of year of d;
    ``tau_p`` the lifetime in days."""
    a = math.exp(-1.0 / tau_p)
    doy = torch.as_tensor(doy).reshape(-1)
    g = lambda j: torch.einsum("ns,spv->npv", season_basis((doy - j) % 365).to(xbar), xbar)  # noqa: E731
    anom = [h - g(j).to(h) for j, h in enumerate(hist)]
    out = torch.zeros_like(anom[0])
    for j in range(len(anom) - 1):
        out = out + tau_p * (1 - a) * a**j * (anom[j] - anom[j + 1])
    return out


def day_mean_momentum(v0: torch.Tensor, change: torch.Tensor, tau_p: float) -> torch.Tensor:
    """The mean over a day of Π when it starts from ``v0`` and the core changes the state by ``change`` in that day
    at a constant rate: Π̇ = ẋ_core − Π/τ gives mean = τ[1 − τ(1 − a)] change + τ(1 − a) v0, a = e^{−1/τ} (the
    regressor of the flow form, which is fitted on the mean state of the day)."""
    a = math.exp(-1.0 / tau_p)
    return tau_p * (1 - tau_p * (1 - a)) * change + tau_p * (1 - a) * v0


def fit_seasonal(x: torch.Tensor, doy) -> torch.Tensor:
    """Least-squares annual mean and first harmonic of x [T, ...] → coefficients [3, ...]."""
    g = season_basis(doy)  # [T, 3]
    sol = torch.linalg.solve(g.T @ g, g.T @ x.reshape(x.shape[0], -1).double())
    return sol.reshape(3, *x.shape[1:]).to(x.dtype)


def degrees(mu: torch.Tensor, radius: float) -> torch.Tensor:
    """Total wavenumber n of the Laplace–Beltrami eigenvalues μ = n(n+1)/a²."""
    return torch.round((-1 + torch.sqrt(1 + 4 * mu.double().clamp_min(0) * radius**2)) / 2).long()


_HARMONIC_CACHE: dict = {}


def harmonic_degrees(core, n_cap: int | None = None) -> torch.Tensor:
    """The true total wavenumber of each eigenmode of the mesh Laplacian (design.md §56): the degree of the spherical
    harmonics that hold most of its energy, ∫ mode Y_nm dA with the cells' areas as the quadrature, made
    non-decreasing along the eigenvalue order (so a degree range is a prefix of the modes). The discrete eigenvalues
    fall below n(n+1)/a² as n grows (second-order operators: 0.95 at n = 12, 0.71 at n = 30 on level 4), so
    ``degrees`` puts the true degrees 13 + 14 into one bin, 38–49 into "30", and the per-degree law stops being
    isotropic; on level 4 this map gives exactly 2n + 1 modes for every n ≤ 30."""
    from scipy.special import sph_harm_y

    x = core.ops.unit_xyz.double().cpu().numpy()
    if n_cap is None:  # as many harmonics as cells: (n_cap + 1)² ≈ V
        n_cap = int(np.sqrt(x.shape[0]))
    key = (x.shape[0], round(float(x[:7].sum()), 12), int(n_cap))
    if key not in _HARMONIC_CACHE:
        area = getattr(core, "area_cell", core.ops.mass).double().cpu().numpy()
        modes = core.hm_inv.double().cpu().numpy()  # [M, V]: the mode fields
        lat, lon = np.arcsin(np.clip(x[:, 2], -1, 1)), np.arctan2(x[:, 1], x[:, 0])
        a2 = float(area.sum()) / (4 * np.pi)  # radius² (the modes are orthonormal in the cell areas)
        energy = np.zeros((n_cap + 1, modes.shape[0]))
        for n in range(n_cap + 1):
            Y = []
            for m in range(n + 1):  # real harmonics, orthonormal on the unit sphere
                y = sph_harm_y(n, m, np.pi / 2 - lat, lon)
                Y.append(y.real * (np.sqrt(2) if m > 0 else 1.0))
                if m > 0:
                    Y.append(y.imag * np.sqrt(2))
            c = np.array(Y) @ (area[:, None] * modes.T)  # [2n+1, M] = ∫ Y mode dA
            energy[n] = (c**2).sum(0) / a2  # the share of the mode's energy in degree n
        deg = np.maximum.accumulate(energy.argmax(0))
        _HARMONIC_CACHE[key] = torch.as_tensor(deg, dtype=torch.long)
    return _HARMONIC_CACHE[key].to(core.hm_mu.device)


def mode_degrees(core, degree_map: str = "eigen") -> torch.Tensor:
    """The degree of each mode: "eigen" = from the eigenvalue (``degrees``), "harmonic" = ``harmonic_degrees``."""
    if degree_map == "eigen":
        return degrees(core.hm_mu, float(core.ops.mesh.radius))
    if degree_map == "harmonic":
        return harmonic_degrees(core)
    raise ValueError(f"degree_map must be 'eigen' or 'harmonic', got {degree_map!r}")


def fit_operator(xh: torch.Tensor, dh: torch.Tensor, deg: torch.Tensor, n_max: int, ridge: float = 0.05):
    """Per-degree Gaussian transition law d = B_n x + y, y ~ N(0, Q_n).

    xh [T, R, M] regressors and dh [T, P, M] residuals in mode space, ``deg`` [M] the degree of each mode. Returns
    B [n_max+1, P, R], Q [n_max+1, P, P] and the explained fraction r2 [n_max+1, P] (degree 0 is left zero). The
    ridge is relative to the mean diagonal of XᵀX of each degree."""
    T, R, _ = xh.shape
    P = dh.shape[1]
    B = torch.zeros(n_max + 1, P, R, dtype=torch.float64)
    Q = torch.zeros(n_max + 1, P, P, dtype=torch.float64)
    r2 = torch.zeros(n_max + 1, P, dtype=torch.float64)
    for n in range(1, n_max + 1):
        sel = deg == n
        if not bool(sel.any()):
            continue
        X = xh[:, :, sel].double().permute(0, 2, 1).reshape(-1, R)  # [T(2n+1), R]
        D = dh[:, :, sel].double().permute(0, 2, 1).reshape(-1, P)
        G = X.T @ X
        G = G + ridge * G.diagonal().mean() * torch.eye(R, dtype=torch.float64)
        Bn = torch.linalg.solve(G, X.T @ D).T  # [P, R]
        res = D - X @ Bn.T
        B[n], Q[n] = Bn, res.T @ res / X.shape[0]
        r2[n] = 1 - (res**2).sum(0) / (D**2).sum(0).clamp_min(1e-300)
    return B, Q, r2



def rotate_vertex_tables(tables: dict, xyz: np.ndarray) -> dict:
    """The Π tables' per-vertex fields (``xbar``, ``src``, ``drift`` [..., V], fitted on the default icosahedral mesh)
    read at the vertices ``xyz`` [V, 3] of a turned mesh of the same level."""
    from ncore.manifold.mesh import SphereMesh
    from ncore.manifold.symmetry import interpolate_vertex_field

    V = int(xyz.shape[0])
    level = int(round(np.log((V - 2) / 10) / np.log(4)))
    base = SphereMesh.icosahedral(level)
    if base.n_vertices != V:
        raise ValueError(f"the Π tables need an icosahedral mesh (got {V} vertices)")
    out = dict(tables)
    for k in ("xbar", "src", "src_after", "src_q", "drift"):
        if tables.get(k) is not None:
            v = torch.as_tensor(tables[k])
            r = interpolate_vertex_field(base.xyz, base.faces, v.double().numpy(), xyz)
            out[k] = torch.as_tensor(r, dtype=v.dtype)
    out["mesh_rotation"] = "interpolated"
    return out

def _host(x) -> np.ndarray:
    """A numpy copy of a tensor wherever it lives (a Π field may be built beside a world already on a GPU)."""
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


class PiField(nn.Module):
    def __init__(self, core, tables: dict | str, gain: float = 1.0, noise: float = 1.0, source: float = 1.0,
                 members: int = 1, evolution: str = "day", tau_h: float | None = None, ledger_every: int = 4,
                 write: list | tuple | None = None, latent: str = "remove", metric: str = "full",
                 metric_gain: float = 1.0, metric_fields: list | tuple | None = None,
                 metric_bounds: list | tuple = (0.5, 2.0), law_parts: list | tuple | None = None,
                 noise_q: str = "fitted", noise_drive: dict | None = None, noise_project: list | tuple = (),
                 noise_gain: str | dict | None = None,
                 transfer: str | dict | None = None, topo_gate: str | dict | None = None,
                 creation_map: str | dict | None = None, latitude: float = 1.0, source_q: float = 1.0,
                 attractor: str | dict | None = None, tie: str | dict | None = None,
                 flow_op: str | dict | None = None, drift: str | None = None, within: str | None = None):
        """``tie`` (design.md §65.26, "flow" only): the state tie of the small scales, ``set_tie``.
        ``drift`` (design.md §65.58): what the days of a forecast need beside the yearly offset, for tables with an annihilation (``annihilation.Annihilation``).
        ``within`` (design.md §65.61): how what they are given lies within them, for the same.
        ``flow_op`` (design.md §65.27, "flow" only): the flow-matching operator of the small scales' innovation at
        the end of every forecast day, ``set_flow_op``.
        ``attractor`` (design.md §65.23, "flow" only): the controller that holds the members at the level of
        the attractor, the spec of ``ncore.stochastic.attractor.AttractorControl`` with ``tables`` (the level table
        and reference model of scripts/topo/attractor_level.py): it folds back the bands of ζ and T in which the
        members hold more than ERA5 would after such a start and stretches those in which they hold less, by a
        pair set by hand or by a rule network that learns while the forecast runs, and scales the random force
        with it.
        ``source_q`` scales the standing source of water vapour (design.md §65.22 (13); 0 = off), which the tables
        may hold as ``src_q`` [3, L, V] (mean, cos, sin of the annual cycle; kg/kg per day on the model's layers). It
        is a source alone: the law of these tables neither reads nor writes moisture, so it is added to the water
        vapour tendency beside the law, whatever ``write`` says, and a layer is dried only as far as the water it
        holds (``PiForcing.__call__``). Water is added or taken away as it is (no latent heat: ``latent`` is about
        the law's own water tendency).
        ``latitude`` scales the law's latitude part (design.md §65.22 (12); 0 = off), which the tables' law may
        hold as ``lat`` = {"kinds": some of "mx", "mdx", "mmx", "mmdx", "B": [N+1, P, len(kinds) · P]} (per day, in
        the units of the state): B_n(μ) = B_n + μ B_n⁽¹⁾ + μ² B_n⁽²⁾ with μ = sin φ, as matrices on the anomaly
        ("mx", "mmx") and its rotation ("mdx", "mmdx") multiplied by μ, μ² and projected on the modes of the degree.
        μ Y_nm is a sum of Y_{n±1,m}: these blocks couple the neighbouring degrees of a zonal wavenumber, and the odd
        ones change sign with the hemisphere as the Coriolis parameter does. They are outside the Kähler split
        (``law_parts`` leaves them as they are) and the reservoir closure does not pay them.
        ``creation_map`` (design.md §65.12, "flow" only): the PH creation map of the random force in the small-scale
        bands, the file or dict of ``CreationMap.export`` (``{"gain": g}`` alone: the same gain at every node).
        ``topo_gate`` (design.md §65.4, "flow" only): the PH gate of the law's forcing, the file or dict of
        ``TopoGate.export`` (``{"feats": …}`` alone: a new gate that starts at 1).
        ``tables``: the fitted law (a dict or the path of one saved by scripts/pi_field_fit.py) with ``xbar``,
        ``src`` [3, P, V] (seasonal mean state and source), ``n_max`` and, per form (``tables["day"]``,
        ``tables["flow"]``, or at the top level), ``B`` [N+1, P, R], ``Q`` [N+1, P, P], ``sx`` [R], ``sd`` [P] (the
        scales the regression was done in) and optionally ``lag1`` [N+1] (day-to-day correlation of the random
        force). ``gain``, ``noise``, ``source`` scale the amplitude-proportional part, the random force and the
        source (noise = 0: the deterministic part alone). ``members``: adjacent batch entries that are members of
        one initial state (centred random forces). ``evolution``: "day" or "flow" (module docstring). ``tau_h``:
        lifetime of the random force in hours for "flow" instead of the fitted one (0 = white in time).
        ``ledger_every``: the work is sampled every that many sub-steps (0 = no ledger). ``write``: the fields the
        forcing acts on (default all the law holds; the others are read as regressors only). ``latent``: what the
        law's water tendency does to moist enthalpy m = c_p T + L q: "remove" (as fitted: water is added or taken
        away, m changes) or "convert" (each change of q comes with −(L/c_p) δq of temperature, a move along dm = 0 on
        the contact manifold of moist thermodynamics: the water the law takes away condenses and heats, design.md
        §27.7). ``metric``: how a law with the regressors "c", "dc" (the core's own change of the sub-step and its
        rotation: a deformation of the Kähler metric, design.md §28) is applied: "full" (as fitted), "hermitian"
        (only the Hermitian part M − 1 = sym(K̃) + i m anti(Ẽ)), "kahler" (the Hermitian part made a metric: the
        eigenvalues of 1 + sym(K̃) are kept inside ``metric_bounds`` = (lo, hi) and the rotation part is scaled so
        that M(m) ≥ lo / 2 for every zonal wavenumber m ≤ n; only then is g′ = g M⁻¹ a positive metric, the scaled
        core conserves the deformed energy ⟨x̃, M⁻¹ x̃⟩ and no direction of the core's change is reversed), "trace" (only
        its trace, the u(1) part: every component of a degree moves by the same factor 1 + κ_n, a change of the
        clock rate of the degree that keeps the energy itself) or "off";
        ``metric_gain`` scales it; ``metric_fields`` keeps only the block of K and E on these fields (a principal
        block of a Hermitian deformation is one again: the other fields move by the core alone).
        ``law_parts``: keep only these Kähler parts of the law (``kahler.PARTS``; they add up to the fitted law), e.g.
        ("conversion", "annihilation") for the control without creation of design.md §52 (with source = noise = 0).
        ``noise_q``: the covariance of the random force: "fitted" (``Q``: the residual less the spread the Itô kicks
        of the sampled runs made) or "residual" (``Q_residual``: all of the residual, for a world whose Itô part is
        this random force, ``noise_drive``). ``noise_drive`` (design.md §54, "flow" only): the random force of degree
        n split into its two physical sources, Q_n · [α_n ((1 − κ) + κ A_n(t)/Ā_n) + (1 − α_n) R(t)/R̄]:
        ``split`` = the file of scripts/pi_noise_split.py (α_n = ``share``, the part that gives back what the law's
        annihilation removes, Ā_n = ``abar`` its climatological power), ``kappa`` = κ (how much of that part follows
        the annihilation power A_n(t) of the forecast state), ``rbar`` = R̄ (W/m²), the climatological release of the
        Itô reservoir, whose release R(t) (DualItoExchange(route="pi"), linked by the model) drives the rest;
        ``cap`` bounds both ratios (``kappa`` and ``rbar`` default to the split file's, if it holds them). The factors
        are means over the members of an initial state, so the members' random forces stay centred. On the dual core a
        driven law brings its own reservoir (RiemannianGCM builds DualItoExchange(route="pi") unless the world gives
        one; ``reservoir`` = its kwargs, False = none)."""
        super().__init__()
        if isinstance(tables, str):
            if not os.path.exists(tables):  # a path relative to the repository (as the forecast specs give it)
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                if os.path.exists(os.path.join(root, tables)):
                    tables = os.path.join(root, tables)
            tables = torch.load(tables, map_location="cpu", weights_only=False)
        if evolution not in ("day", "flow"):
            raise ValueError(f"evolution must be 'day' or 'flow', got {evolution!r}")
        rot = getattr(core, "mesh_rotation", None)
        if rot is not None and tables.get("mesh_rotation") is None:
            # tables fitted on the default orientation, used on a turned mesh (design.md §51): the per-vertex
            # fields (seasonal mean, source, drift) are read at the turned vertices by linear interpolation on the
            # default mesh; the per-degree law B_n, Q_n does not depend on the orientation
            tables = rotate_vertex_tables(tables, _host(core.ops.mesh.xyz))
        law = tables.get(evolution, tables)
        if "B" not in law:
            raise ValueError(f"the tables hold no law for evolution={evolution!r}")
        self.gain, self.noise, self.source, self.members = float(gain), float(noise), float(source), int(members)
        self.evolution, self.tau_h, self.ledger_every = evolution, tau_h, int(ledger_every)
        self.n_max = int(tables["n_max"])
        self.fields = tuple(tables.get("fields", FIELDS))
        if self.fields[-1] != "lnps" or not set(self.fields) <= set(ALL_FIELDS):
            raise ValueError(f"unknown field layout {self.fields}")
        dtype = core.hm_inv.dtype
        self.degree_map = str(tables.get("degree_map", "eigen"))  # design.md §56: as the tables were fitted
        deg = mode_degrees(core, self.degree_map)
        sel = deg <= self.n_max
        self.L = core.sigma.shape[0]
        # the dual core (design.md §41): the law reads its states through the vertex view of the rhombus wind
        self.view = getattr(core, "vertex_view", None)
        self.rows = layout(self.fields, self.L)
        self.P = self.rows["lnps"].stop
        self.write = tuple(self.fields if write is None else write)
        if latent not in ("remove", "convert"):
            raise ValueError(f"latent must be 'remove' or 'convert', got {latent!r}")
        if latent == "convert" and not {"q", "temp"} <= set(self.write):
            raise ValueError("latent='convert' needs the law to write both q and temp")
        self.latent = latent
        reg = lambda name, v: self.register_buffer(name, torch.as_tensor(v).to(dtype), persistent=False)  # noqa: E731
        self.register_buffer("deg", deg[sel].clone(), persistent=False)
        reg("fwd", core.hm_fwd[:, sel])  # [V, M]
        reg("inv", core.hm_inv[sel])  # [M, V]
        reg("xbar", tables["xbar"])
        reg("src", tables["src"])
        # a second seasonal source, added after the transfer (design.md §65.22): the standing part of what the world
        # still misses after a day, measured through the core, so the transfer's factors are not applied to it
        if tables.get("src_after") is not None:
            reg("src_after", tables["src_after"])
        else:
            self.src_after = None
        # nature's state less the core's own, [3, P, V] over the year: read off, never put in (``RiemannianGCM.day_means``)
        self.offset = None if tables.get("offset") is None else torch.as_tensor(tables["offset"]).to(dtype)
        # what of the state a day arrives at goes with its error (design.md §65.32)
        self.annihilation = None
        if tables.get("annihilation") is not None:
            from ncore.stochastic.annihilation import Annihilation
            self.annihilation = Annihilation(tables["annihilation"], self, dtype, drift, within)
        # what turns a day's errors into the force that made them (design.md §65.30), for ``Forecaster.pi_warm_start``
        self.response = None
        if tables.get("response") is not None:
            spec = dict(tables["response"])
            if not os.path.isabs(spec["file"]) and not os.path.exists(spec["file"]):
                spec["file"] = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), spec["file"])
            from ncore.stochastic.response import PastForce
            self.response = PastForce(spec)
        # a source of every sample's own for the day, [B, P, V] and [B, L, V] (vapour), per day: ``day_frame.py``'s random
        self.push = self.push_q = None  # pushes, or what panel 1's network infers (``ncore.stochastic.panel.DayPanel``)
        # the standing source of water vapour [3, L, V]: the world's largest standing error is its moisture's, and the
        # law holds no moisture component (design.md §65.22 (13))
        self.source_q = float(source_q)
        if tables.get("src_q") is not None and self.source_q != 0.0:
            reg("src_q", tables["src_q"])
            if self.src_q.shape[1:] != (self.L, self.fwd.shape[0]):
                raise ValueError(f"src_q must be [3, {self.L}, {self.fwd.shape[0]}], got {tuple(self.src_q.shape)}")
        else:
            self.src_q = None
        B = torch.as_tensor(law["B"]).double()
        # what the law is regressed on, in the order of its columns: the anomaly x′, its rotations ∂_λx′, ∂_λ²x′
        # (the law as a polynomial of the generator of the planet's rotation) and the conjugate momentum Π with its
        # rotation ("v", "dv": design.md §28). Older tables: x′ alone or with ∂_λx′.
        kinds = law.get("regressors") or (("x", "dx") if B.shape[-1] == 2 * B.shape[1] else ("x",))
        self.kinds = tuple(kinds)
        if self.kinds[0] != "x" or not set(self.kinds) <= {"x", "dx", "ddx", "v", "dv", "c", "dc"}:
            raise ValueError(f"unknown regressors {self.kinds}")
        if "ddx" in self.kinds and "dx" not in self.kinds:
            raise ValueError("the regressor ddx needs dx")
        self.rotation = "dx" in self.kinds
        self.momentum = "v" in self.kinds or "dv" in self.kinds
        self.tau_p = float(law.get("tau_p") or 1.0)  # lifetime of the conjugate momentum, days
        if metric not in ("full", "hermitian", "kahler", "trace", "off"):
            raise ValueError(f"metric must be 'full', 'hermitian', 'kahler', 'trace' or 'off', got {metric!r}")
        lo, hi = (float(v) for v in metric_bounds)
        if not 0 < lo <= 1 <= hi:
            raise ValueError(f"metric_bounds must satisfy 0 < lo <= 1 <= hi, got {metric_bounds!r}")
        # the metric part: the core's own change of every sub-step, scaled at once (no delay)
        self.metric = ("c" in self.kinds or "dc" in self.kinds) and metric != "off" and metric_gain != 0
        self.metric_mode, self.metric_gain = metric, float(metric_gain)
        if (self.momentum or "c" in self.kinds or "dc" in self.kinds) and evolution != "flow":
            raise ValueError("a law with the conjugate momentum or the metric part needs evolution='flow'")
        if B.shape[1] != self.P or B.shape[-1] != len(self.kinds) * self.P:
            raise ValueError(f"tables are for P = {B.shape[1]} and {B.shape[-1] // max(B.shape[1], 1)} regressor "
                             f"blocks, the core has P = {self.P} and the law {len(self.kinds)}")
        sx, sd = torch.as_tensor(law["sx"]).double(), torch.as_tensor(law["sd"]).double()
        # the law in physical units, one matrix per mode: d = Bm x, y = Cm z
        Bp = sd[None, :, None] * B / sx[None, None, :]
        Bp[0] = 0  # the law has no n = 0 part: no net circulation, no mass, no mean heating from the state
        if noise_q not in ("fitted", "residual"):
            raise ValueError(f"noise_q must be 'fitted' or 'residual', got {noise_q!r}")
        if noise_q == "residual" and "Q_residual" not in law:
            raise ValueError("these tables hold no Q_residual")
        self.noise_q = noise_q
        Qs = torch.as_tensor(law["Q_residual" if noise_q == "residual" else "Q"]).double()
        eye = torch.diag(Qs.new_ones(self.P))  # where the tables are
        chol = torch.stack([torch.linalg.cholesky(q + 1e-10 * (q.diagonal().mean() + 1e-30) * eye) for q in Qs])
        chol[0] = 0
        reg("Bm", Bp[self.deg])  # [M, P, R]
        # the Kähler ledger (design.md §28): the law split, in the energy metric, into conversion (energy-conserving),
        # annihilation, stimulated creation, the wavenumber-odd part and the momentum part; W_n^½ per mode
        from ncore.stochastic.kahler import PARTS, energy_weights, kahler_parts, metric_parts
        hw = torch.zeros(self.n_max + 1, self.P, dtype=torch.float64)
        parts = torch.zeros(len(PARTS), self.n_max + 1, self.P, Bp.shape[-1], dtype=torch.float64)
        Kn = torch.zeros(self.n_max + 1, self.P, self.P, dtype=torch.float64)
        En = torch.zeros_like(Kn)
        keep = None
        self.metric_fields = None if metric_fields is None else tuple(metric_fields)
        if self.metric_fields is not None:
            if not set(self.metric_fields) <= set(self.fields):
                raise ValueError(f"metric_fields {self.metric_fields} are not among the law's fields {self.fields}")
            keep = torch.zeros(self.P, dtype=torch.float64)
            for f in self.metric_fields:
                keep[self.rows[f]] = 1.0
        for n in range(1, self.n_max + 1):
            hw[n] = energy_weights(core, self.rows, n).sqrt()
            kp = kahler_parts(Bp[n], self.kinds, hw[n])
            for i, name in enumerate(PARTS):
                parts[i, n] = kp[name]
            if self.metric:
                mp = metric_parts(Bp[n], self.kinds, hw[n])
                Kn[n], En[n] = mp["hermitian"]
                if metric == "full":
                    Kn[n], En[n] = Kn[n] + mp["rest"][0], En[n] + mp["rest"][1]
                elif metric == "kahler":  # a positive metric: bounded clock rates, bounded rotation part
                    to = lambda g: hw[n][:, None] * g / hw[n][None, :]  # noqa: E731
                    back = lambda g: g / hw[n][:, None] * hw[n][None, :]  # noqa: E731
                    kt, et = to(Kn[n]), to(En[n])
                    ev, U = torch.linalg.eigh((kt + kt.T) / 2)
                    kt = (U * ((1 + ev).clamp(lo, hi) - 1)) @ U.T
                    room = (lo / 2) / max(n * float(torch.linalg.matrix_norm(et, 2)), 1e-30)
                    Kn[n], En[n] = back(kt), back(et) * min(1.0, room)
                elif metric == "trace":  # the u(1) part: one clock rate for all components of the degree
                    Kn[n], En[n] = Kn[n].diagonal().mean() * torch.eye(self.P, dtype=torch.float64), 0 * En[n]
                if keep is not None:
                    Kn[n], En[n] = Kn[n] * keep[:, None] * keep[None, :], En[n] * keep[:, None] * keep[None, :]
        if self.metric:
            reg("Km", self.metric_gain * Kn[self.deg])  # [M, P, P]: the core's own change c ↦ K c + E ∂_λc
            reg("Em", self.metric_gain * En[self.deg])
            self.metric_rotation = "dc" in self.kinds and bool(En.abs().max() > 0)
            # the seasonal mean of the core's own one-day change (its drift): the law reads the anomaly of the change
            reg("cdrift", tables["drift"] if "drift" in tables else torch.zeros_like(torch.as_tensor(tables["xbar"])))
        if law_parts is not None:  # a control: the law reduced to some of its Kähler parts
            bad = set(law_parts) - set(PARTS)
            if bad:
                raise ValueError(f"unknown law parts {sorted(bad)}; the parts are {PARTS}")
            keep_p = torch.stack([parts[PARTS.index(p)] for p in law_parts]).sum(0)  # [N+1, P, R]
            reg("Bm", keep_p[self.deg])
        self.law_parts = None if law_parts is None else tuple(law_parts)
        reg("hm", hw[self.deg].T)  # [P, M]
        reg("Bparts", parts[:, self.deg])  # [parts, M, P, R]
        band = torch.stack([(self.deg >= lo) & (self.deg <= hi) for lo, hi in LEDGER_BANDS.values()], -1)
        reg("band", band)  # [M, bands]
        self.area = float(core.ops.mass.sum())
        # the measure of dW learned through its one-day integral (design.md §59, Itô isometry): a gain per degree and row
        # on the random force, from what the core's one-day ensemble spread realised against its error
        gain = torch.ones(self.n_max + 1, self.P, dtype=torch.float64)
        self.noise_gain = None
        if noise_gain is not None:
            ng = torch.load(noise_gain, weights_only=False) if isinstance(noise_gain, str) else noise_gain
            g = torch.as_tensor(ng["gain"] if isinstance(ng, dict) else ng).double()
            if g.dim() == 1:
                g = g[:, None].expand(-1, self.P)
            k = min(g.shape[0], self.n_max + 1)
            gain[:k] = g[:k]
            self.noise_gain = {kk: v for kk, v in ng.items() if kk != "gain"} if isinstance(ng, dict) else {}
        reg("Cm", (gain[:, :, None] * sd[None, :, None] * chol)[self.deg])  # [M, P, P]
        reg("lam", (float(core.ops.mesh.radius) ** 2) * core.ops.unit_xyz[:, 2])  # a² sin φ
        # the law's latitude part (design.md §65.22 (12)): what the planet's rotation couples has the sign of f = 2Ω μ
        self.lat_kinds: tuple = ()
        lat = law.get("lat")
        if lat is not None and latitude != 0:
            lk = tuple(lat["kinds"])
            if not lk or not set(lk) <= set(LAT_KINDS) or len(set(lk)) != len(lk):
                raise ValueError(f"the law's latitude blocks are some of {LAT_KINDS}, got {lk}")
            if any(k.endswith("dx") for k in lk) and not self.rotation:
                raise ValueError("latitude blocks on the rotation need a law with the regressor dx")
            Bl = torch.as_tensor(lat["B"]).double()
            if Bl.dim() != 3 or Bl.shape[0] <= self.n_max or Bl.shape[1] != self.P or Bl.shape[2] != len(lk) * self.P:
                raise ValueError(f"the latitude blocks have shape {tuple(Bl.shape)}, expected "
                                 f"{(self.n_max + 1, self.P, len(lk) * self.P)}")
            Bl = Bl[: self.n_max + 1].clone()
            Bl[0] = 0
            self.lat_kinds = lk
            reg("Lm", float(latitude) * Bl[self.deg])  # [M, P, R_l]
            reg("mu", core.ops.unit_xyz[:, 2])  # sin φ
        # a second law, applied after the transfer (design.md §65.30): fitted through the core's measured response to a
        # constant force, so the transfer's factors are not applied to it. Blocks on x′, ∂_λx′ and on both times μ, μ²
        self.after_kinds: tuple = ()
        after = tables.get("after")
        if after is not None:
            ak = tuple(after["kinds"])
            if not ak or not set(ak) <= {"x", "dx", *LAT_KINDS} or len(set(ak)) != len(ak):
                raise ValueError(f"the blocks of the law after the transfer are some of x, dx, {LAT_KINDS}, got {ak}")
            if any(k.endswith("dx") for k in ak) and not self.rotation:
                raise ValueError("blocks on the rotation need a law with the regressor dx")
            Ba = torch.as_tensor(after["B"]).double()
            if Ba.dim() != 3 or Ba.shape[0] <= self.n_max or Ba.shape[1] != self.P or Ba.shape[2] != len(ak) * self.P:
                raise ValueError(f"the law after the transfer has shape {tuple(Ba.shape)}, expected "
                                 f"{(self.n_max + 1, self.P, len(ak) * self.P)}")
            Ba = Ba[: self.n_max + 1].clone()
            Ba[0] = 0
            self.after_kinds = ak
            reg("Am", Ba[self.deg])  # [M, P, R_a]
            if not self.lat_kinds:
                reg("mu", core.ops.unit_xyz[:, 2])  # sin φ
        lag1 = torch.as_tensor(law["lag1"]).double() if "lag1" in law else torch.zeros(self.n_max + 1, dtype=torch.float64)
        self.register_buffer("lag1", lag1.clamp(0.0, 0.95), persistent=False)
        # projection of the random force onto the manifold of the conservation laws (design.md §56.6, after Valente et
        # al. 2025): "l1" = no vorticity in the l = 1 modes (the three rigid rotations, ⋆ of dx, dy, dz: the angular
        # momentum L_x, L_y, L_z stays), "energy" = no first-order work on the anomaly in the law's energy metric
        # (⟨x̃, W δ⟩ = 0: the GENERIC condition Bᵀ∇E = 0; only the Itô term ½⟨δ, W δ⟩ remains to be paid)
        self.noise_project = tuple(noise_project or ())
        if not set(self.noise_project) <= {"l1", "energy"}:
            raise ValueError(f"noise_project must be in ('l1', 'energy'), got {self.noise_project}")
        if self.noise_project and evolution != "flow":
            raise ValueError("noise_project needs evolution='flow'")
        # the inverse of the core's one-day transfer of the forcing in the zonal group SO(2) (design.md §58): a complex
        # factor h per (n, m) and row of the true harmonics Y_nm, applied to the deterministic forcing (law + source)
        # at every refresh; its phase moves the forcing so that the pattern the core carries over the day lands where
        # the law meant it, its modulus makes up for what the core damps or radiates away
        self.topo_gate = None
        self._topo_gate_spec = topo_gate  # built at the end of __init__ (it needs fwd, inv, deg)
        self.creation_map = None
        self._creation_map_spec = creation_map
        self.attractor = None
        self._attractor_spec = attractor
        self.tie_rate: torch.Tensor | None = None  # [P, M] per day (``set_tie``)
        self.tie_left: torch.Tensor | None = None  # [P, M] the innovation's share of the random force's amplitude
        self.tie_about = "anomaly"  # what the tie takes back: the anomaly, or the members' deviation from their mean
        self.tie_gate: dict | None = None  # the level gate of the tie (``set_tie``): what it reads, where it opens
        self._gate_state: dict | None = None  # its memory of a forecast: the level at the start, the days, the factors
        self._tie_spec = tie
        self.flow_op = None  # the operator of the small scales' innovation (``set_flow_op``)
        self._flow_op_spec = flow_op
        self.transfer = None
        if transfer is not None:
            if evolution != "flow":
                raise ValueError("transfer needs evolution='flow'")
            tr = torch.load(transfer, weights_only=False) if isinstance(transfer, str) else transfer
            from scipy.special import sph_harm_y

            xyz = _host(core.ops.mesh.xyz)
            xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
            theta, phi = np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0])
            nm = _host(tr["nm"])
            Y = np.stack([sph_harm_y(int(n), int(m), theta, phi) for n, m in nm], -1)  # [V, K]
            w = _host(core.ops.mass).astype(np.float64)
            Yw = np.conj(Y) * (w / w.sum() * 4 * np.pi)[:, None]
            Yr = Y * np.where(nm[:, 1] > 0, 2.0, 1.0)[None, :]  # a real field: m > 0 stands for ±m
            h = torch.as_tensor(tr["h"]).to(torch.complex128)  # [K, P]
            if h.shape != (len(nm), self.P):
                raise ValueError(f"transfer h has shape {tuple(h.shape)}, expected {(len(nm), self.P)}")
            self.register_buffer("tr_w_re", torch.as_tensor(Yw.real), persistent=False)
            self.register_buffer("tr_w_im", torch.as_tensor(Yw.imag), persistent=False)
            self.register_buffer("tr_y_re", torch.as_tensor(Yr.real).T.contiguous(), persistent=False)
            self.register_buffer("tr_y_im", torch.as_tensor(Yr.imag).T.contiguous(), persistent=False)
            self.register_buffer("tr_h_re", (h.real - 1).T.contiguous(), persistent=False)  # [P, K]: h − 1
            self.register_buffer("tr_h_im", h.imag.T.contiguous(), persistent=False)
            # the rotation axis: the group left by Ω is generated by ∇² (n), L_z (m) and multiplication by μ = sin φ,
            # which couples n to n ± 1 at the same m (Legendre recurrence) and flips the equatorial parity; with a
            # row-mixing factor A_nm = U Vᴴ (low rank) this is where balance ties mass rows to vorticity rows
            # (design.md §59): d += μ · Re Σ_nm (A_nm ⟨d, Y_nm⟩) Y_nm
            if not (isinstance(tr, dict) and tr.get("mu_u") is not None):
                self.tr_mu_u = None
            else:
                mu_u = torch.as_tensor(tr["mu_u"]).to(torch.complex128)  # [K, P, r]
                mu_v = torch.as_tensor(tr["mu_v"]).to(torch.complex128)
                if mu_u.shape[:2] != (len(nm), self.P) or mu_v.shape != mu_u.shape:
                    raise ValueError(f"transfer mu_u/mu_v have shapes {tuple(mu_u.shape)}, {tuple(mu_v.shape)}")
                self.register_buffer("tr_mu_u", mu_u, persistent=False)
                self.register_buffer("tr_mu_v", mu_v, persistent=False)
            self.register_buffer("tr_mu", torch.as_tensor(xyz[:, 2].copy()), persistent=False)  # [V] sin φ
            # the balance generator (design.md §59.7): a mass forcing smaller than the deformation radius is radiated
            # away unless it comes with its balanced wind, f ζ ≈ ∇²Φ, so the vorticity forcing gets a term through 1/f,
            # regularised at the equator: μ/(μ² + μ₀²), μ₀ = sin 15°; with a row-mixing factor A = U Vᴴ (low rank) that
            # carries the hydrostatic sum over the layers and ∇² per degree
            mu0 = math.sin(math.radians(15.0))
            self.register_buffer("tr_finv", torch.as_tensor(xyz[:, 2] / (xyz[:, 2] ** 2 + mu0 ** 2)), persistent=False)
            if not (isinstance(tr, dict) and tr.get("finv_u") is not None):
                self.tr_finv_u = None
            else:
                fu = torch.as_tensor(tr["finv_u"]).to(torch.complex128)
                fv = torch.as_tensor(tr["finv_v"]).to(torch.complex128)
                if fu.shape[:2] != (len(nm), self.P) or fv.shape != fu.shape:
                    raise ValueError(f"transfer finv_u/finv_v have shapes {tuple(fu.shape)}, {tuple(fv.shape)}")
                self.register_buffer("tr_finv_u", fu, persistent=False)
                self.register_buffer("tr_finv_v", fv, persistent=False)
            self.transfer = ({k: v for k, v in tr.items() if k not in ("h", "mu_u", "mu_v", "finv_u", "finv_v")}
                             if isinstance(tr, dict) else {})
        # the random force split into annihilation and reservoir parts (design.md §54)
        self.drive = None
        self._exchange: list = []  # the Itô exchange whose release drives the reservoir part (not a submodule)
        self.drive_log: list = []
        if noise_drive is not None:
            if evolution != "flow":
                raise ValueError("noise_drive is implemented for evolution='flow'")
            nd = dict(noise_drive)
            sp = nd["split"]
            if isinstance(sp, str):
                if not os.path.exists(sp):
                    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                    sp = os.path.join(root, sp)
                sp = torch.load(sp, map_location="cpu", weights_only=False)
            share = torch.as_tensor(sp["share"]).double()
            abar = torch.as_tensor(sp["abar"]).double()
            if share.shape[0] != self.n_max + 1:
                raise ValueError(f"the split is for n_max = {share.shape[0] - 1}, the law has {self.n_max}")
            self.register_buffer("drive_share", share, persistent=False)
            self.register_buffer("drive_abar", abar.clamp_min(1e-300), persistent=False)
            self.drive = {"kappa": float(nd.get("kappa", sp.get("kappa", 0.0))),
                          "rbar": float(nd.get("rbar", sp.get("rbar", 1.0))), "cap": float(nd.get("cap", 4.0))}
            closure = nd.get("closure", "noise")
            if closure not in ("noise", "full"):
                raise ValueError(f"noise_drive closure must be 'noise' or 'full', got {closure!r}")
            if closure == "full":  # design.md §55: the law's non-conservative parts also go through the reservoir
                if self.law_parts is not None:
                    raise ValueError("noise_drive closure 'full' needs the whole law (law_parts=None)")
                if self.lat_kinds:
                    raise ValueError("noise_drive closure 'full' does not pay the law's latitude part (latitude=0)")
                self.drive["closure"] = "full"
        self.generator: torch.Generator | None = None
        self.book: dict = {}
        self.ar: torch.Tensor | None = None  # the random force of "flow" in mode space [B, P, M], a state of the module
        self._warm: torch.Tensor | None = None  # yesterday's day mean of it, if known (``warm_start``)
        # the conjugate momentum Π in mode space [B, P, M], a state of the module: Π̇ = ẋ_core − Π/τ_p
        self.mom: torch.Tensor | None = None
        self._mom0: torch.Tensor | None = None  # its value at the start of the forecast, if known (``momentum_start``)
        self._c_last: torch.Tensor | None = None  # the state (modes) at the last sub-step and what the Π field itself
        self._d_last: torch.Tensor | None = None  # was doing to it then (the core's own change is the difference)
        self._ar_par: dict = {}
        if self._topo_gate_spec is not None:
            if evolution != "flow":
                raise ValueError("topo_gate is implemented for evolution='flow'")
            self.set_topo_gate(core, self._topo_gate_spec)
        if self._creation_map_spec is not None:
            if evolution != "flow":
                raise ValueError("creation_map is implemented for evolution='flow'")
            self.set_creation_map(core, self._creation_map_spec)
        if self._attractor_spec is not None:
            if evolution != "flow":
                raise ValueError("attractor is implemented for evolution='flow'")
            self.set_attractor(core, self._attractor_spec)
        if self._tie_spec is not None:
            if evolution != "flow":
                raise ValueError("tie is implemented for evolution='flow'")
            self.set_tie(self._tie_spec)
        if self._flow_op_spec is not None:
            if evolution != "flow":
                raise ValueError("flow_op is implemented for evolution='flow'")
            self.set_flow_op(core, self._flow_op_spec)
        self.to(core.ops.mass.device)  # built beside a world already on a GPU (design.md §64): follow its device

    # ------------------------------------------------------------------ the state as the fit sees it
    def set_topo_gate(self, core, spec):
        """Attach (or with None remove) the PH gate (``ncore.stochastic.topogate.TopoGate``)."""
        if spec is None:
            self.topo_gate = None
            return None
        from ncore.stochastic.topogate import TopoGate
        if isinstance(spec, str):
            spec = torch.load(spec, map_location="cpu", weights_only=False)
        self.topo_gate = TopoGate(core, self, feats=spec.get("feats", "both"), hidden=int(spec.get("hidden", 16)),
                                  every=int(spec.get("every", 4)), state=spec.get("state"),
                                  noise_seed=float(spec.get("noise_seed", 0.0)),
                                  seed_max=float(spec.get("seed_max", 0.3)))
        return self.topo_gate

    def set_creation_map(self, core, spec):
        """Attach (or with None remove) the PH creation map (``ncore.stochastic.creation_map.CreationMap``)."""
        if spec is None:
            self.creation_map = None
            return None
        from ncore.stochastic.creation_map import CreationMap
        if isinstance(spec, str):
            spec = torch.load(spec, map_location="cpu", weights_only=False) if spec.endswith(".pt") else \
                json.load(open(spec))
        self.creation_map = CreationMap(core, self, spec)
        return self.creation_map

    def set_flow_op(self, core, spec):
        """Attach (or with None remove) the flow-matching operator of the small scales' innovation
        (``ncore.stochastic.flow_operator.FlowOperator``, design.md §65.27): at the end of every forecast day it
        draws, member by member and given the member's state, what the day creates in its degrees, takes back the
        share of the member's own structure the day annihilates, and the Π field's random force of those degrees
        is off."""
        if spec is None:
            self.flow_op = None
            return None
        from ncore.stochastic.flow_operator import FlowOperator
        self.flow_op = FlowOperator(core, self, spec)
        return self.flow_op

    def set_tie(self, spec):
        """Attach (or with None remove) the state tie (design.md §65.26): what a day takes back of the forecast's own
        structure of a scale, and what it creates instead.

        The one-day residual δ (truth − forecast f) of the law's world is not independent of the forecast it
        corrects. Per row and degree δ = −β f + innovation: the forecast's small scales are only partly those of
        the truth, so the truth given the forecast is (1 − β) f plus an innovation of variance (1 − ρ²) var δ,
        ρ = corr(δ, f). A random force drawn without regard to the state adds var δ to a structure it leaves
        whole, and the members' small scales hold more variance than the atmosphere's (ζ of degree 29–30 after a
        day: 0.74 + 0.70 instead of 1). The tie is the pair the regression gives: the annihilation −κ x′ of the
        member's own anomaly, κ = −ln(1 − β) per day, and the random force scaled by √(1 − ρ²).

        ``spec``: the file of ``scripts/topo/state_tie.py`` or its content: ``rate`` [P, N + 1] (κ per day, per
        row and degree label) and ``left`` [P, N + 1] (√(1 − ρ²)); optionally ``strength`` (× κ), ``n_min`` and
        ``n_max`` (the degree labels it acts on), ``noise`` (False leaves the random force as it is) and ``about``.

        ``about`` "anomaly" (the default) takes back the member's whole anomaly of a scale. In the core that also
        erases the small structure every member holds in common, the part the large scales made and the large
        scales need back: the one-day forecast without any random force loses 1–2.5 % at degrees 6–20 (§65.26 (6)).
        ``about`` "members" takes back only what the members of an initial state do not share, x′ − ⟨x′⟩ over
        those members: what the random forces made of it. The members' mean gets no tie at all (the terms sum to
        zero), a single member none, and as the members part with the lead the tie grows into the first form.

        ``gate`` (§65.26 (7)) lets the atmosphere's own level of a scale decide, layer by layer. The members of an
        initial state are read together: u = ln(mean over the members of Σ_modes x′² / level), per row and band
        of degree labels, the level with its annual cycle (``scripts/topo/state_tie.py level``). A real day strays
        from that level too (spread of u 0.12–0.20), and so does the day a forecast starts from, so the reading is
        the excess over the path the atmosphere itself takes back to its level, e = u − u₀ exp(−t / return_days),
        u₀ read at the first sub-step of a forecast. The tie then acts by clamp((e − open) / width, 0, 1): nothing
        while the members hold what the atmosphere holds, all of it once they hold more. ``creation`` > 0 is the
        other half of the pair: where the members hold less (e < −open) the variance of the random force of that
        row and band grows by exp(creation · (−e − open)), at most ``creation_max``. Keys: ``level`` (the file or
        its content: ``level`` [3 or 1, P, N + 1] and optionally ``rows``), ``bands``, ``rows`` (the rows that are
        read; the others keep the tie and the random force as they are), ``open``, ``width``, ``return_days``,
        ``creation``, ``creation_max``. Before its first reading a gate is closed.

        ``gate`` with ``precision`` (§65.28) is the gate of the probability measure itself: it reads how wide the
        members of an initial state stand, S = mean over the members of Σ_modes (x′ − ⟨x′⟩)² per row and band, at
        the end of every forecast day, against the width the measure should have at that lead (``precision``: the
        file or content of ``scripts/topo/precision_table.py``, ``width`` [days, P, N + 1]: the error the world's
        own ensemble mean showed at that lead, times the share a reliable set of members shows of it). With
        e = ln(S / width) beyond a dead band (``open``): where the members stand too close (e < 0) the variance
        of the random force of the next day grows by exp(−``creation`` · e), where they stand too wide it shrinks
        by the same law (within [1 / ``creation_max``, ``creation_max``]) and the tie takes the excess back, the
        variance of the differences among the members e-folding in ``relax_days`` per unit of e. Creation and
        annihilation are then one pair on one reading. Such a gate needs no tables of its own (``about`` is
        "members", the rate 1 / (2 ``relax_days``) per day and unit of excess, the random force's share left
        whole); it is closed during the first day and for a single member."""
        self.tie_gate = self._gate_state = None
        if spec is None:
            self.tie_rate = self.tie_left = None
            self.tie_about = "anomaly"
            return
        if isinstance(spec, str):
            spec = {"tables": spec}
        gate = spec.get("gate")
        if isinstance(gate, dict) and gate.get("precision") is not None and "tables" not in spec and "rate" not in spec:
            if spec.get("about", "members") != "members":
                raise ValueError("tie: a precision gate reads and ties the differences among the members")
            relax = float(gate.get("relax_days", 1.0))
            if relax <= 0:
                raise ValueError("tie gate: relax_days must be positive")
            spec = {**spec, "about": "members", "noise": False,
                    "tables": {"rate": torch.full((self.P, self.n_max + 1), 0.5 / relax),
                               "left": torch.ones(self.P, self.n_max + 1)}}
        t = spec.get("tables", spec)
        if isinstance(t, str):
            if not os.path.exists(t):  # a path relative to the repository (as the forecast specs give it)
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                t = os.path.join(root, t)
            t = torch.load(t, map_location="cpu", weights_only=False)
        rate, left = torch.as_tensor(t["rate"]).double(), torch.as_tensor(t["left"]).double()
        if rate.shape != (self.P, self.n_max + 1) or left.shape != rate.shape:
            raise ValueError(f"tie: rate and left must be [{self.P}, {self.n_max + 1}], got {tuple(rate.shape)}")
        if bool((rate < 0).any()) or bool((left < 0).any()) or bool((left > 1).any()):
            raise ValueError("tie: rate must be ≥ 0 and left in [0, 1]")
        lo = int(spec.get("n_min", t.get("n_min", 0)))
        hi = int(spec.get("n_max", t.get("n_max", self.n_max)))
        on = ((self.deg >= lo) & (self.deg <= hi)).to(rate.dtype).cpu()
        deg = self.deg.cpu()
        like = self.inv
        about = spec.get("about", "anomaly")
        if about not in ("anomaly", "members"):
            raise ValueError(f"tie: about must be 'anomaly' or 'members', got {about!r}")
        self.tie_about = about
        self.tie_rate = (float(spec.get("strength", 1.0)) * rate[:, deg] * on).to(like)
        self.tie_left = (1 - (1 - left[:, deg]) * on).to(like) if spec.get("noise", True) else None
        if spec.get("gate") is not None:
            self.tie_gate = self._gate_setup(spec["gate"])

    def _gate_setup(self, g) -> dict:
        if not isinstance(g, dict):
            g = {"level": g}
        if g.get("precision") is not None:
            return self._precision_gate_setup(g)
        t = g.get("level")
        if isinstance(t, str):
            if not os.path.exists(t):
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                t = os.path.join(root, t)
            t = torch.load(t, map_location="cpu", weights_only=False)
        if t is None:
            raise ValueError("tie gate: no level given")
        rows = g.get("rows", t.get("rows") if isinstance(t, dict) else None)
        lev = torch.as_tensor(t["level"] if isinstance(t, dict) else t).double()
        lev = lev[None] if lev.dim() == 2 else lev
        if lev.shape[0] not in (1, 3) or lev.shape[1:] != (self.P, self.n_max + 1):
            raise ValueError(f"tie gate: level must be [3 or 1, {self.P}, {self.n_max + 1}], got {tuple(lev.shape)}")
        bands = [(int(lo), int(hi)) for lo, hi in g.get("bands", ((13, 20), (21, 25)))]
        deg = self.deg.cpu()
        sel = torch.stack([((deg >= lo) & (deg <= hi)).double() for lo, hi in bands], 1)  # [M, bands]
        if bool((sel.sum(1) > 1).any()):
            raise ValueError(f"tie gate: the bands {bands} overlap")
        read = torch.zeros(self.P, dtype=torch.bool)
        read[list(range(self.P)) if rows is None else [int(r) for r in rows]] = True
        level = torch.stack([lev[:, :, lo:hi + 1].sum(-1) for lo, hi in bands], -1)  # [3 or 1, P, bands]
        if bool((level[0][read] <= 0).any()):
            raise ValueError("tie gate: the level of a row that is read is not positive")
        like = self.inv
        return {"sel": sel.to(like), "level": level.to(like), "read": read.to(like.device), "bands": bands,
                "open": float(g.get("open", 0.15)), "width": float(g.get("width", 0.3)),
                "return_days": float(g.get("return_days", 2.0)), "creation": float(g.get("creation", 0.0)),
                "creation_max": float(g.get("creation_max", 4.0))}

    def _precision_gate_setup(self, g: dict) -> dict:
        """The gate of the measure's width (``set_tie``): ``precision`` [days, P, N + 1] summed over the bands."""
        t = g["precision"]
        if isinstance(t, str):
            if not os.path.exists(t):
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                t = os.path.join(root, t)
            t = torch.load(t, map_location="cpu", weights_only=False)
        rows = g.get("rows", t.get("rows") if isinstance(t, dict) else None)
        wid = torch.as_tensor(t["width"] if isinstance(t, dict) else t).double()
        if wid.dim() != 3 or wid.shape[1:] != (self.P, self.n_max + 1):
            raise ValueError(f"precision gate: width must be [days, {self.P}, {self.n_max + 1}], got {tuple(wid.shape)}")
        bands = [(int(lo), int(hi)) for lo, hi in g.get("bands", ((1, 5), (6, 12), (13, 20), (21, 25)))]
        deg = self.deg.cpu()
        sel = torch.stack([((deg >= lo) & (deg <= hi)).double() for lo, hi in bands], 1)  # [M, bands]
        if bool((sel.sum(1) > 1).any()):
            raise ValueError(f"precision gate: the bands {bands} overlap")
        read = torch.zeros(self.P, dtype=torch.bool)
        read[list(range(self.P)) if rows is None else [int(r) for r in rows]] = True
        width = torch.stack([wid[:, :, lo:hi + 1].sum(-1) for lo, hi in bands], -1)  # [days, P, bands]
        if bool((width[:, read] <= 0).any()):
            raise ValueError("precision gate: the width of a row that is read is not positive")
        cmax = float(g.get("creation_max", 4.0))
        if cmax < 1:
            raise ValueError("precision gate: creation_max must be ≥ 1")
        like = self.inv
        return {"sel": sel.to(like), "precision": width.to(like), "read": read.to(like.device), "bands": bands,
                "open": float(g.get("open", 0.15)), "creation": float(g.get("creation", 1.0)), "creation_max": cmax,
                "relax_days": float(g.get("relax_days", 1.0))}

    def _precision_refresh(self, cx: torch.Tensor, dt_days: float) -> dict:
        """The precision gate's reading (``set_tie``): at the end of a forecast day, the members' width per row
        and band against the table's; what follows from it holds for the next day."""
        g = self.tie_gate
        B, K = cx.shape[0], self.members
        k = K if K > 1 and B % K == 0 else 1
        G = B // k
        nb = g["sel"].shape[1]
        st = self._gate_state
        if st is None or st.get("shape") != (G, k):
            zero = cx.new_zeros(G, self.P, nb)
            st = self._gate_state = {"shape": (G, k), "days": 0.0, "day": 0, "e": zero, "a": zero.clone(),
                                     "gate": None, "create": None}
        day = int(round(st["days"]))
        if k > 1 and day >= 1 and day != st["day"] and abs(st["days"] - day) < 1e-6:
            dev = cx.view(G, k, self.P, -1)
            dev = dev - dev.mean(1, keepdim=True)
            S = ((dev * dev) @ g["sel"]).mean(1)  # [G, P, bands]
            W = g["precision"][min(day, g["precision"].shape[0]) - 1]
            read = g["read"][:, None]
            u = torch.where(read, torch.log(S.clamp_min(1e-300) / W.clamp_min(1e-300)), torch.zeros_like(S))
            e = torch.sign(u) * (u.abs() - g["open"]).clamp_min(0.0)  # beyond the dead band
            st["day"], st["u"], st["e"] = day, u, e
            st["a"] = e.clamp_min(0.0)  # the excess the tie takes back
            st["gate"] = (st["a"] @ g["sel"].T).repeat_interleave(k, 0)
            st["create"] = None
            if g["creation"] > 0:  # amplitude: the square root of the factor on the variance
                hi = math.sqrt(g["creation_max"])
                c = torch.exp(-0.5 * g["creation"] * e).clamp(1.0 / hi, hi)
                st["create"] = (1.0 + (c - 1.0) @ g["sel"].T).repeat_interleave(k, 0)
        st["days"] += float(dt_days)
        return st

    def gate_refresh(self, cx: torch.Tensor, doy, dt_days: float = 0.0):
        """Read the members' level of every row and band against the atmosphere's (``set_tie``, ``gate``) and keep
        what follows from it until the next reading: the excess e and the gate's opening [G, P, bands] for the G
        initial states, the factor on the tie [B, P, M] and (``creation``) on the random force's amplitude.
        ``dt_days``: the time this reading stands for (it ages the level the forecast started from)."""
        g = self.tie_gate
        if "precision" in g:
            return self._precision_refresh(cx, dt_days)
        B, K = cx.shape[0], self.members
        k = K if K > 1 and B % K == 0 else 1
        G = B // k
        lev = torch.einsum("ns,spj->npj", season_basis(doy).to(cx)[:, :g["level"].shape[0]], g["level"])
        lev = torch.maximum(lev, 0.2 * g["level"][0]).clamp_min(1e-300)
        if lev.shape[0] == B and k > 1:
            lev = lev[::k]
        elif lev.shape[0] not in (1, G):
            raise ValueError(f"tie gate: doy of length {lev.shape[0]} for {G} initial states of {k} members")
        u = torch.log(((cx * cx) @ g["sel"]).view(G, k, self.P, -1).mean(1).clamp_min(1e-300) / lev)
        st = self._gate_state
        if st is None or st["u0"].shape != u.shape:
            st = self._gate_state = {"u0": u.clone(), "days": 0.0}
        read = g["read"][:, None]
        e = torch.where(read, u - st["u0"] * math.exp(-st["days"] / g["return_days"]), torch.zeros_like(u))
        a = torch.where(read, ((e - g["open"]) / g["width"]).clamp(0.0, 1.0), torch.ones_like(u))
        st["days"] += float(dt_days)
        st["e"], st["a"] = e, a
        st["gate"] = (1.0 + (a - 1.0) @ g["sel"].T).repeat_interleave(k, 0)
        st["create"] = None
        if g["creation"] > 0:  # amplitude: the square root of the factor on the variance
            c = torch.exp(0.5 * g["creation"] * (-e - g["open"]).clamp_min(0.0)).clamp_max(math.sqrt(g["creation_max"]))
            st["create"] = (1.0 + (c - 1.0) @ g["sel"].T).repeat_interleave(k, 0)
        return st

    def gate_creation(self, batch: int) -> torch.Tensor | None:
        """[B, P, M] the gate's factor on the random force's amplitude, None without one."""
        st = self._gate_state
        if self.tie_gate is None or st is None or st.get("create") is None or st["create"].shape[0] != batch:
            return None
        return st["create"]

    def tied(self, cx: torch.Tensor) -> torch.Tensor:
        """What the tie acts on, of the anomaly's mode coefficients [B, P, M]: all of it, or (``about`` "members")
        its deviation from the mean over the ``members`` adjacent entries of an initial state (zero for one member);
        with a gate, times its opening at the last reading (zero before the first)."""
        if self.tie_about != "members":
            out = cx
        else:
            K, B = self.members, cx.shape[0]
            if K < 2 or B % K:
                return torch.zeros_like(cx)
            g = cx.view(B // K, K, *cx.shape[1:])
            out = (g - g.mean(1, keepdim=True)).reshape(cx.shape)
        if self.tie_gate is not None:
            st = self._gate_state
            if st is None or st.get("gate") is None or st["gate"].shape != out.shape:
                return torch.zeros_like(cx)
            out = out * st["gate"]
        return out

    def set_attractor(self, core, spec):
        """Attach (or with None remove) the controller of the attractor's level
        (``ncore.stochastic.attractor.AttractorControl``)."""
        if spec is None:
            self.attractor = None
            return None
        if isinstance(spec, str):
            spec = torch.load(spec, map_location="cpu", weights_only=False) if spec.endswith(".pt") else \
                json.load(open(spec))
        measure = spec.get("measure", "energy")
        if measure == "persistence":  # the pairs of the persistence diagrams (design.md §65.24)
            from ncore.stochastic.persistence_control import PersistenceControl as Control
        elif measure == "board":  # the pairs as the knobs of a board, turned by a generative operator (§65.25)
            from ncore.stochastic.topology_board import TopologyBoard as Control
        elif measure == "energy":  # the energy of the bands (§65.23)
            from ncore.stochastic.attractor import AttractorControl as Control
        else:
            raise ValueError(f"attractor measure {measure!r}: 'energy', 'persistence' or 'board'")
        self.attractor = Control(core, self, spec)
        return self.attractor

    @staticmethod
    def pack(s, fields=FIELDS) -> torch.Tensor:
        """[B, P, V]: the layered ``fields`` of the state (default ζ and T) and ln pₛ."""
        return torch.cat([getattr(s, f) for f in fields if f != "lnps"] + [s.lnps.unsqueeze(-2)], -2)

    def pack_state(self, s) -> torch.Tensor:
        """The state as this law reads it (its own field layout; a dual-core state through its vertex view)."""
        if self.view is not None and not hasattr(s, "zeta"):
            s = self.view(s)
        return self.pack(s, self.fields)

    def seasonal(self, coef: torch.Tensor, doy) -> torch.Tensor:
        """[N, P, V]: the seasonal field of coefficients [3, P, V] at the days of year."""
        return torch.einsum("ns,spv->npv", season_basis(doy).to(coef), coef)

    def rotate(self, core, x: torch.Tensor) -> torch.Tensor:
        """∂x/∂λ = J(x, a² sin φ): the generator of rotations about the Earth's axis on the mesh."""
        return core.ops.jacobian(x, self.lam)

    def regressors(self, core, xa: torch.Tensor, cx: torch.Tensor | None = None) -> torch.Tensor:
        """Mode coefficients [B, R, M] of what the law reads: the anomaly xa [B, P, V], its rotations and the
        conjugate momentum (``self.kinds``). ``cx``: the mode coefficients of xa if already known."""
        out = {"x": xa @ self.fwd if cx is None else cx}
        for k in self.kinds[1:]:
            if k == "dx":
                out[k] = self.rotate(core, xa) @ self.fwd
            elif k == "ddx":  # the rotation of the (truncated) rotation
                out[k] = self.rotate(core, out["dx"] @ self.inv) @ self.fwd
            elif k == "v":
                out[k] = self.mom if self._has_mom(out["x"]) else torch.zeros_like(out["x"])
            elif k == "dv":
                out[k] = (self.rotate(core, self.mom @ self.inv) @ self.fwd if self._has_mom(out["x"])
                          else torch.zeros_like(out["x"]))
            else:  # "c", "dc": the metric part acts on the core's change after the sub-step (PiForcing.end_step)
                out[k] = torch.zeros_like(out["x"])
        return torch.cat([out[k] for k in self.kinds], -2)

    def lat_regressors(self, reg: torch.Tensor, kinds: tuple | None = None) -> torch.Tensor:
        """Mode coefficients [B, R_l, M] of what the law's latitude part reads (``kinds``, default ``self.lat_kinds``),
        from the law's regressors ``reg`` [B, R, M]: the anomaly and its rotation as the modes hold them ("x", "dx"),
        or multiplied on the mesh by μ = sin φ ("mx", "mdx") or μ² ("mmx", "mmdx") and projected on the modes again."""
        P, kinds = self.P, self.lat_kinds if kinds is None else kinds
        modes = {"x": reg[:, :P]}
        if any(k.endswith("dx") for k in kinds):
            i0 = self.kinds.index("dx") * P
            modes["dx"] = reg[:, i0:i0 + P]
        base = lambda k: "dx" if k.endswith("dx") else "x"  # noqa: E731
        mesh = {k: modes[k] @ self.inv for k in {base(k) for k in kinds if k.startswith("m")}}
        w = (self.mu, self.mu * self.mu)
        return torch.cat([(mesh[base(k)] * w[k.count("m") - 1]) @ self.fwd if k.startswith("m") else modes[k] for k in kinds], -2)

    # ------------------------------------------------------------------ the conjugate momentum
    def _has_mom(self, like: torch.Tensor) -> bool:
        return self.mom is not None and self.mom.shape == like.shape

    def momentum_start(self, v0: torch.Tensor):
        """Give the conjugate momentum its past: ``v0`` [B, P, V] from ``past_momentum`` (the analyses of the days
        before the start). Call it before the forecast (``reset`` keeps it); the first sub-step takes it. Without
        it Π starts from zero and builds up within its lifetime."""
        self._mom0 = torch.nan_to_num(v0).to(self.fwd.dtype) @ self.fwd

    def advance_momentum(self, c_raw: torch.Tensor, n_steps: int):
        """Called once per sub-step with the mode coefficients of the state: Π ← ρ Π + τ(1 − ρ)/Δt × (what the core
        itself changed since the last call = the change of the state − what the Π field did), ρ = e^{−Δt/τ}."""
        if not self._has_mom(c_raw):
            ok = self._mom0 is not None and self._mom0.shape == c_raw.shape
            self.mom = self._mom0 if ok else torch.zeros_like(c_raw)
            self._mom0, self._c_last, self._d_last = None, None, None
        if self._c_last is not None and self._c_last.shape == c_raw.shape:
            dt = 1.0 / n_steps  # in days (the forcing interval)
            rho = math.exp(-dt / self.tau_p)
            inc = c_raw - self._c_last
            if self._d_last is not None:
                inc = inc - dt * self._d_last
            self.mom = rho * self.mom + (self.tau_p * (1 - rho) / dt) * inc
        self._c_last = c_raw

    # ------------------------------------------------------------------ annihilation, creation
    # ------------------------------------------------------------------ the random force's two sources (§54)
    def set_exchange(self, exchange):
        """Link the Itô exchange (route "pi") whose release drives the reservoir part of the random force."""
        self._exchange = [] if exchange is None else [exchange]

    def drive_scale(self, cx: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
        """Amplitude factor [B, M] of the random force: √(α_n ((1 − κ) + κ A_n/Ā_n) + (1 − α_n) R/R̄), with A_n the
        power the law's annihilation takes from the state now (energy metric) and R the reservoir's last release;
        both are means over the members of an initial state."""
        from ncore.stochastic.kahler import PARTS

        d = self.drive
        B = cx.shape[0]
        Ba = self.Bparts[PARTS.index("annihilation")]
        ann = -((self.hm**2)[None] * cx * torch.einsum("mpr,brm->bpm", Ba, reg)).sum(1).double()  # [B, M]
        A = torch.zeros(B, self.n_max + 1, dtype=torch.float64, device=cx.device).index_add_(1, self.deg.long(), ann)
        a = (A / self.drive_abar).clamp(0.0, d["cap"])
        ex = self._exchange[0] if self._exchange else None
        rate = getattr(ex, "rate", None) if ex is not None else None
        if rate is None or rate.shape[0] != B:
            rho = torch.zeros(B, dtype=torch.float64, device=cx.device)
        else:
            rho = (rate.double() / d["rbar"]).clamp(0.0, d["cap"])
        K = self.members
        if K > 1 and B % K == 0:
            a = a.view(B // K, K, -1).mean(1, keepdim=True).expand(B // K, K, a.shape[-1]).reshape(B, -1)
            rho = rho.view(B // K, K).mean(1, keepdim=True).expand(B // K, K).reshape(B)
        al = self.drive_share[None]
        sc = al * ((1 - d["kappa"]) + d["kappa"] * a) + (1 - al) * rho[:, None]  # [B, N+1]
        self.drive_log.append((float(a[:, 1:].mean()), float(rho.mean()), float(sc[:, 1:].mean())))
        # the reservoir's share of the variance of each mode: what it pays for under ledger "pathwise" (§55)
        self._res_frac = ((1 - al) * rho[:, None] / sc.clamp_min(1e-300))[:, self.deg.long()]  # [B, M]
        return sc.sqrt()[:, self.deg.long()].to(cx.dtype)

    def pay_noise(self, cx: torch.Tensor, y: torch.Tensor, h: float, seconds: float):
        """Ledger "pathwise" (design.md §55): the energy the reservoir share of the random force puts into the flow
        in a sub-step of h seconds, ⟨x̃, W δ⟩ + ½⟨δ, W δ⟩ with δ = noise × y × h/seconds per mode (the written
        fields only), booked to the exchange, which pays it at its next release. Energy metric of the law (anomaly
        x̃ from the seasonal mean, weights hm²), J per batch entry."""
        ex = self._exchange[0] if self._exchange else None
        if ex is None or getattr(ex, "ledger", "rate") != "pathwise" or getattr(self, "_res_frac", None) is None:
            return None
        dl = self._written(self.noise * y * (h / seconds))
        e_m = ((self.hm**2)[None] * (cx * dl + 0.5 * dl**2)).sum(1).double()  # [B, M]
        full = self.drive is not None and self.drive.get("closure") == "full"
        e = e_m.sum(-1) if full else (self._res_frac * e_m).sum(-1)  # "full": the reservoir pays all of it
        ex.debit(e)
        self.book["noise_paid"] = self.book.get("noise_paid", 0.0) + e
        self.book["noise_injected"] = self.book.get("noise_injected", 0.0) + e_m.sum(-1)
        return e

    def _written(self, d: torch.Tensor) -> torch.Tensor:
        """Mode increments [B, P, M] with the components the Π field does not write set to zero."""
        if set(self.write) == set(self.fields):
            return d
        keep = torch.zeros(self.P, dtype=d.dtype, device=d.device)
        for f in self.write:
            keep[self.rows[f]] = 1
        return d * keep[:, None]

    def law_gate(self, batch: int, dtype, device) -> torch.Tensor:
        """Closure "full" (design.md §55): the gate g [B] of the stimulated creation, the reservoir's content over its
        reference (rate / R̄, per member; 1 before the first release, when the reservoir holds its prefill)."""
        ex = self._exchange[0] if self._exchange else None
        rate = getattr(ex, "rate", None) if ex is not None else None
        if rate is None or rate.shape[0] != batch:
            return torch.ones(batch, dtype=dtype, device=device)
        return (rate.double() / self.drive["rbar"]).clamp(0.0, self.drive["cap"]).to(dtype)

    def pay_law(self, cx: torch.Tensor, reg: torch.Tensor, h: float, seconds: float):
        """Closure "full" (design.md §55): the law's non-conservative parts exchange their energy with the reservoir.
        Annihilation (sym part, ≤ 0) gives what it takes from the flow to the reservoir; the stimulated creation
        (sym part, ≥ 0) is pumped by the reservoir, gated by g = content / reference, and paid by it; the odd part
        (i m anti, either sign) is paid at its net. Conversion conserves the flow's energy by itself (the L of
        GENERIC). Returns the gated generator increment of the law [B, P, M] (per day). Energy metric of the law,
        first order in the sub-step (⟨x̃, W d⟩ h/seconds), J per batch entry, booked with ``debit``."""
        from ncore.stochastic.kahler import PARTS

        ex = self._exchange[0] if self._exchange else None
        if ex is None or getattr(ex, "ledger", "rate") != "pathwise":
            raise ValueError("noise_drive closure 'full' needs the exchange with ledger='pathwise'")
        B = cx.shape[0]
        g = self.law_gate(B, cx.dtype, cx.device)
        part = lambda name: torch.einsum("mpr,brm->bpm", self.Bparts[PARTS.index(name)], reg)  # noqa: E731
        d_an, d_st, d_od = part("annihilation"), part("stimulated"), part("odd")
        det = self.gain * (torch.einsum("mpr,brm->bpm", self.Bm, reg) - (1 - g)[:, None, None] * d_st)
        w = (self.hm**2)[None]
        pw = lambda d: (w * cx * self._written(d)).sum((1, 2)).double()  # noqa: E731   ⟨x̃, W d⟩ per day
        p_an, p_st, p_od = pw(d_an), pw(d_st), pw(d_od)
        f = self.gain * h / seconds
        e = f * (p_an + g.double() * p_st + p_od)
        ex.debit(e)
        for name, v in (("law_paid_annihilation", f * p_an), ("law_paid_stimulated", f * g.double() * p_st),
                        ("law_paid_odd", f * p_od)):
            self.book[name] = self.book.get(name, 0.0) + v
        self.book["law_gate_time"] = self.book.get("law_gate_time", 0.0) + g.double() * h
        return det

    def law(self, core, xa: torch.Tensor) -> torch.Tensor:
        """B_n[x′, ∂_λx′] as a field [B, P, V]: annihilation where it damps, stimulated creation where it amplifies;
        with the latitude part, if the tables hold one."""
        reg = self.regressors(core, xa)
        d = torch.einsum("mpr,brm->bpm", self.Bm, reg)
        if self.lat_kinds:
            d = d + torch.einsum("mpr,brm->bpm", self.Lm, self.lat_regressors(reg))
        if self.after_kinds:
            d = d + torch.einsum("mpr,brm->bpm", self.Am, self.lat_regressors(reg, self.after_kinds))
        return d @ self.inv

    def drift(self, core, s, doy) -> torch.Tensor:
        """One-day increment [B, P, V] of the state-dependent part and the source: J + B_n[x′, ∂_λx′] (and the state
        tie, if one is set)."""
        xa = self.pack_state(s) - self.seasonal(self.xbar, doy)
        d = self.gain * self.law(core, xa) + self.source * self.seasonal(self.src, doy)
        if self.tie_rate is not None:  # the state tie (§65.26), outside the law's gain
            d = d - (self.tie_rate * self.tied(xa @ self.fwd)) @ self.inv
        return d if self.src_after is None else d + self.source * self.seasonal(self.src_after, doy)

    def _z(self, batch: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Standard normal mode coefficients [batch, P, M], centred over the members of an initial state.
        ``generator``: another stream than the field's own (the flow operator's)."""
        M, P = self.deg.shape[0], self.P
        z = rng.randn(batch, P, M, generator=self.generator if generator is None else generator,
                      dtype=self.inv.dtype, device=self.inv.device)
        K = self.members
        if K > 1 and batch % K == 0:
            z = z.view(batch // K, K, P, M)
            z = ((z - z.mean(1, keepdim=True)) * (K / (K - 1)) ** 0.5).reshape(batch, P, M)
        return z

    def apply_transfer(self, d: torch.Tensor) -> torch.Tensor:
        """d [B, P, V] → d + Re Σ_nm (h_nm − 1) ⟨d, Y_nm⟩ Y_nm (``transfer``, design.md §58)."""
        if self.transfer is None:
            return d
        dd = d.to(self.tr_w_re.dtype)
        cr, ci = dd @ self.tr_w_re, dd @ self.tr_w_im  # [B, P, K]
        ar = self.tr_h_re * cr - self.tr_h_im * ci  # (h − 1) c
        ai = self.tr_h_re * ci + self.tr_h_im * cr
        out = ar @ self.tr_y_re - ai @ self.tr_y_im
        if self.tr_mu_u is not None:
            c = torch.complex(cr, ci)  # [B, P, K]
            t = torch.einsum("kqr,bqk->brk", self.tr_mu_v.conj(), c)
            a = torch.einsum("kpr,brk->bpk", self.tr_mu_u, t)
            out = out + self.tr_mu * (a.real @ self.tr_y_re - a.imag @ self.tr_y_im)
        if getattr(self, "tr_finv_u", None) is not None:
            c = torch.complex(cr, ci)
            t = torch.einsum("kqr,bqk->brk", self.tr_finv_v.conj(), c)
            a = torch.einsum("kpr,brk->bpk", self.tr_finv_u, t)
            out = out + self.tr_finv * (a.real @ self.tr_y_re - a.imag @ self.tr_y_im)
        return d + out.to(d.dtype)

    def project_noise(self, cx: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The random force y [B, P, M] (modes) projected onto the tangent space of the conservation laws chosen in
        ``noise_project``, orthogonally in the law's energy metric W = hm² (min ‖y′ − y‖_W subject to the laws):
        "l1" zeroes the vorticity rows on the l = 1 modes; "energy" removes the part along the anomaly x̃ = cx,
        with x̃ taken without its l = 1 vorticity so that both hold at once."""
        y = y.clone()
        zr = self.rows.get("zeta")
        l1 = self.deg == 1
        if "l1" in self.noise_project and zr is not None:
            yz = y[:, zr]
            yz[..., l1] = 0.0
            y[:, zr] = yz
        if "energy" in self.noise_project:
            W = self.hm**2
            xp = cx.clone()
            if "l1" in self.noise_project and zr is not None:
                xz = xp[:, zr]
                xz[..., l1] = 0.0
                xp[:, zr] = xz
            num = (cx * W * y).sum((-2, -1))
            den = (cx * W * xp).sum((-2, -1)).clamp_min(1e-30)
            y = y - (num / den)[:, None, None] * xp
        return y

    def sample(self, batch: int) -> torch.Tensor:
        """One-day random force y [batch, P, V], y ~ N(0, Q_n) on every mode; centred over the members."""
        return torch.einsum("mpq,bqm->bpm", self.Cm, self._z(batch)) @ self.inv

    @staticmethod
    def day_mean_statistics(rho: torch.Tensor, K: int):
        """For an AR(1) sequence of coefficient ρ and unit variance: the variance g of the mean of K consecutive
        values and the correlation c of the means of two consecutive blocks of K."""
        j = torch.arange(1, K, dtype=torch.float64, device=rho.device)
        var = (K + 2 * ((K - j) * rho.double()[..., None] ** j).sum(-1)) / K**2
        r = rho.double().clamp_max(1 - 1e-12)
        cov = r * (1 - r**K) ** 2 / (1 - r) ** 2 / K**2
        return var, cov / var

    def lifetime(self, K: int, dt: float):
        """Per mode: the AR(1) coefficient ρ of the random force over a sub-step and the factor 1/√g that makes its
        one-day mean have the fitted covariance. ρ from ``tau_h`` if given, else from the fitted day-to-day
        correlation (bisection on the correlation of the day means)."""
        key = (K, round(dt, 6))
        if key not in self._ar_par:
            if self.tau_h is not None:
                rho = torch.full_like(self.lag1, math.exp(-dt / (self.tau_h * 3600.0)) if self.tau_h > 0 else 0.0)
            else:
                lo, hi = torch.zeros_like(self.lag1), torch.full_like(self.lag1, 1 - 1e-6)
                for _ in range(50):
                    mid = (lo + hi) / 2
                    c = self.day_mean_statistics(mid, K)[1]
                    lo, hi = torch.where(c < self.lag1, mid, lo), torch.where(c < self.lag1, hi, mid)
                rho = torch.where(self.lag1 > 0, (lo + hi) / 2, torch.zeros_like(lo))
            g = self.day_mean_statistics(rho, K)[0]
            self._ar_par[key] = (rho[self.deg].to(self.inv.dtype), (g[self.deg] ** -0.5).to(self.inv.dtype), rho)
        return self._ar_par[key]

    def advance(self, batch: int, K: int, dt: float) -> torch.Tensor:
        """One sub-step of the random force as a process: π ← ρ π + (1 − ρ²)^½ S^½ z, returned as a field in
        one-day-increment units [batch, P, V]. The first call draws from the stationary law."""
        rho, amp, _ = self.lifetime(K, dt)
        new = torch.einsum("mpq,bqm->bpm", self.Cm, self._z(batch)) * amp
        if (self.ar is None or self.ar.shape[0] != batch) and self._warm is not None and self._warm.shape[0] == batch:
            # the force at the end of yesterday given yesterday's day mean m (jointly Gaussian AR(1) values):
            # E[π_K | m] = (a/g) m, Var = S (1 − a²/g), a = cov(π_K, mean)/S = (1 − ρᴷ)/(K(1 − ρ)), g = var(mean)/S
            a = (1 - rho**K) / (K * (1 - rho))
            g = amp**-2
            self.ar = (a / g) * self._warm + torch.sqrt((1 - a**2 / g).clamp_min(0)) * new
            self._warm = None
            new = torch.einsum("mpq,bqm->bpm", self.Cm, self._z(batch)) * amp
        if self.ar is None or self.ar.shape[0] != batch:
            self.ar = new
        else:
            self.ar = rho * self.ar + torch.sqrt(1 - rho**2) * new
        return self.ar @ self.inv

    def warm_start(self, y_prev: torch.Tensor):
        """Give the random force of "flow" its past: ``y_prev`` [B, P, V] is what the law did not explain of
        yesterday's one-day forecast (analysis − forecast with the deterministic part of the Π field). The process
        then starts from its law conditioned on that day mean instead of from the stationary law, so on the first
        day its mean is the fitted day-to-day correlation times ``y_prev``. Call it after ``reset``-ing or before
        the forecast (``reset`` keeps it); it is used up by the first sub-step."""
        m = (torch.nan_to_num(y_prev).to(self.fwd.dtype) @ self.fwd) * (self.deg > 0)
        self._warm = m

    def forcing(self, core, s, doy, seconds: float, n_steps: int = 16, extra=None) -> "PiForcing":
        """The creation–annihilation forcing of the core over ``seconds`` in ``n_steps`` sub-steps: an object the
        core calls at every stage (x ↦ tendency state) and tells every sub-step (``begin_step``). ``extra``: a
        tendency state added to it (learned physics).

        The tables hold a day's increments. A step shorter than a day (design.md §65.30) is a part of that day: the
        forcing is built for the whole day, so its rates do not depend on the step's length, and the random force's
        process (``ar``) goes on from step to step."""
        if seconds < 86400.0 - 1.0:
            if getattr(self, "flow_op", None) is not None and self.flow_op.active:
                raise ValueError("the operator's statistics are a day's: its forcing must span one day")
            n_steps, seconds = max(1, round(n_steps * 86400.0 / seconds)), 86400.0
        return PiForcing(self, core, s, doy, seconds, n_steps, extra)

    def reset(self):
        """Empty the ledger and forget the random force and the momentum (call before a new forecast; what
        ``warm_start`` and ``momentum_start`` were given is kept for its first sub-step)."""
        if getattr(self, "topo_gate", None) is not None:
            self.topo_gate.reset()
        if getattr(self, "attractor", None) is not None:
            self.attractor.reset()
        if getattr(self, "flow_op", None) is not None:
            self.flow_op.reset()
        self.book = {}
        self.ar = None
        self.mom, self._c_last, self._d_last = None, None, None
        self.drive_log = []
        self._res_frac = None
        self._gate_state = None

    @staticmethod
    def energies(core, s):
        """Kinetic, total and latent energy (J) of a state (the first two as ``core.total_energy``)."""
        psi, chi = core.streamfunctions(s)
        ps = torch.exp(s.lnps)
        dm = layer_dp(core, ps) / GRAVITY
        k = core.ops.integrate((dm * core.ops.kinetic_energy(psi, chi)).sum(-2))
        h = core.ops.integrate((dm * CP_DRY * s.temp).sum(-2) + core.orography * ps / GRAVITY)
        lat = core.ops.integrate((dm * LATENT * s.q).sum(-2))
        return k, k + h, lat


class PiForcing:
    """The Π field's forcing during one step of the model (``PiField.forcing``).

    The pressure part is held as ∂pₛ/∂t with zero area integral (the Π field makes no mass), so its ln pₛ tendency is
    evaluated with the pₛ of every stage: with the mass-form continuity of §20 the total mass stays conserved to
    round-off."""

    def __init__(self, pi: PiField, core, s, doy, seconds: float, n_steps: int, extra=None):
        self.pi, self.seconds, self.n_steps, self.extra = pi, float(seconds), int(n_steps), extra
        self.doy = doy
        self.cls = type(s)
        self.xbar = pi.seasonal(pi.xbar, doy)
        self.src = pi.source * pi.seasonal(pi.src, doy)
        self.src_after = None if pi.src_after is None else pi.source * pi.seasonal(pi.src_after, doy)
        if pi.push is not None:  # a source of every sample's own [B, P, V] (the response of a day, §65.30)
            self.src_after = pi.push if self.src_after is None else self.src_after + pi.push
        # water vapour's standing source as a rate [B, L, V] (kg/kg per second)
        self.src_q = None if pi.src_q is None else pi.source_q * pi.seasonal(pi.src_q, doy) / self.seconds
        if pi.push_q is not None:
            own = pi.push_q / 86400.0
            self.src_q = own if self.src_q is None else self.src_q + own
        self.k = 0
        self.fresh = True
        self._dt = self.seconds / self.n_steps  # the sub-step the next refresh stands for
        self.rand = None
        self.op = None  # the operator's increment while it enters (one-day-increment units [B, P, V]; §65.27)
        self.op_on = getattr(pi, "flow_op", None) is not None and pi.flow_op.active  # does it work on this day
        self._op_v = self._op_m = None  # the same held over its window, on the vertices and in the modes
        self.reg = None  # the regressors of the law in mode space [B, R, M] (flow form)
        self.lat = None  # those of its latitude part [B, R_l, M]
        self.xbar_m = self.src_m = self.d_m = None
        self.drift_m = (pi.seasonal(pi.cdrift, doy) @ pi.fwd) if pi.metric else None
        if pi.evolution == "day":  # the transition law of the day: from its first state, one draw
            self.det = pi.gain * pi.law(core, pi.pack_state(s) - self.xbar) + self.src
            if self.src_after is not None:
                self.det = self.det + self.src_after
            if pi.noise > 0:
                self.rand = pi.noise * pi.sample(self.det.shape[0])
        self._refresh(core, s)

    def _rates(self, core, s, d):
        """One-day increment [B, P, V] → tendencies per second of the layered fields it holds (dict; the others are
        zero) and of pₛ (Pa/s, zero area mean) under "ps"."""
        rows = self.pi.rows
        dps = torch.exp(s.lnps) * d[:, -1]
        dps = dps - core.ops.mean(dps)[..., None]
        out = {f: d[:, r] / self.seconds for f, r in rows.items() if f != "lnps" and f in self.pi.write}
        out["ps"] = dps / self.seconds if "lnps" in self.pi.write else torch.zeros_like(dps)
        return out

    def _refresh(self, core, s):
        pi = self.pi
        if pi.evolution == "flow":  # the generator acts on what is there now; the random force lives on
            xa = pi.pack_state(s) - self.xbar
            cx = xa @ pi.fwd
            if (pi.momentum or pi.metric) and self.xbar_m is None:
                self.xbar_m = self.xbar @ pi.fwd
                self.src_m = (self.src if self.src_after is None else self.src + self.src_after) @ pi.fwd
            if pi.momentum:
                pi.advance_momentum(cx + self.xbar_m, self.n_steps)
            self.reg = pi.regressors(core, xa, cx)
            if pi.drive is not None and pi.drive.get("closure") == "full":  # creation pumped by the reservoir (§55)
                det_m = pi.pay_law(cx, self.reg, self._dt, self.seconds)
            else:
                det_m = pi.gain * torch.einsum("mpr,brm->bpm", pi.Bm, self.reg)
            if pi.lat_kinds:
                self.lat = pi.lat_regressors(self.reg)
                det_m = det_m + pi.gain * torch.einsum("mpr,brm->bpm", pi.Lm, self.lat)
            if pi.tie_rate is not None:  # the state tie (§65.26): the day takes back part of the member's own
                if pi.tie_gate is not None:  # structure of a scale; a gate first reads the members' level
                    st = pi.gate_refresh(cx, self.doy, self._dt / 86400.0)
                    if pi.ledger_every:  # time integrals of the reading and of the gate's opening, per field,
                        k = cx.shape[0] // st["e"].shape[0]  # third of the layers (from the top) and band
                        for f in pi.fields:
                            if f == "lnps":
                                continue
                            r = torch.arange(pi.P, device=cx.device)[pi.rows[f]]
                            for part, rr in zip(("top", "mid", "low"), torch.tensor_split(r, 3)):
                                for j, (lo, hi) in enumerate(pi.tie_gate["bands"]):
                                    for nm, v in (("excess", st["e"]), ("open", st["a"])):
                                        key = f"gate_{nm}_{f}_{part}_n{lo}-{hi}"
                                        val = v[:, rr, j].mean(-1).repeat_interleave(k).double()
                                        pi.book[key] = pi.book.get(key, 0.0) + self._dt * val
                det_m = det_m - pi.tie_rate * pi.tied(cx)
            self.det = det_m @ pi.inv + self.src
            if pi.transfer is not None:
                self.det = pi.apply_transfer(self.det)
            if self.src_after is not None:
                self.det = self.det + self.src_after
            if pi.after_kinds:  # the law fitted through the core's response (§65.30)
                self.det = self.det + torch.einsum("mpr,brm->bpm", pi.Am, pi.lat_regressors(self.reg, pi.after_kinds)) @ pi.inv
            if getattr(pi, "topo_gate", None) is not None:  # the PH gate (§65.4)
                self.det = pi.topo_gate.apply(core, xa + self.xbar, self.det)
            if getattr(pi, "attractor", None) is not None:  # fold and stretch around the attractor's level (§65.23)
                self.det = self.det + (self.seconds / 86400.0) * pi.attractor.refresh(cx, self.doy, self._dt)
                if pi.ledger_every:  # time integrals per band and field: the log ratio to the mean level, the
                    e, r = pi.attractor.last  # standard score against the reference (and its square), the rate
                    for i, grp in enumerate(pi.attractor.group_names):
                        for f in pi.attractor.fields:
                            for nm, v in (("log", pi.attractor._dev), ("score", e), ("score2", e.square()), ("rate", r)):
                                key = f"attractor_{nm}_{f}_{grp}"
                                pi.book[key] = pi.book.get(key, 0.0) + self._dt * v[:, i, pi.rows[f]].mean((-2, -1)).double()
            y = None
            if pi.noise > 0:
                self.rand = pi.noise * pi.advance(self.det.shape[0], self.n_steps, self.seconds / self.n_steps)
                y = pi.ar
                if pi.tie_left is not None:  # the innovation's share: the rest of the residual is the tie's (§65.26)
                    y = y * pi.tie_left
                create = pi.gate_creation(y.shape[0])  # more creation where the members hold less than the level
                if create is not None:
                    Kc = pi.members
                    if "precision" in pi.tie_gate and Kc > 1 and y.shape[0] % Kc == 0:
                        # the precision gate widens or narrows the measure: what the members do not share of the
                        # force. What they share (its past, the warm start) is a forecast and stays as it is
                        g = y.view(-1, Kc, *y.shape[1:]).mean(1, keepdim=True).expand(-1, Kc, -1, -1).reshape(y.shape)
                        y = g + create * (y - g)
                    else:
                        y = y * create
                if pi.drive is not None:  # the random force's two sources (design.md §54)
                    y = y * pi.drive_scale(cx, self.reg)[:, None, :]
                if pi.noise_project:  # onto the conservation laws' manifold (§56.6)
                    y = pi.project_noise(cx, y)
                op = pi.flow_op if self.op_on else None
                if op is not None:  # the operator draws those degrees at the day's end (§65.27)
                    K = pi.members
                    if op.memory and K > 1 and y.shape[0] % K == 0:
                        # what the members of an initial state share of the random force is its past (the warm
                        # start: yesterday's residual, decaying): it stays. Their deviations are the operator's,
                        # but for the share ``own`` of them that goes on through the day
                        g = y.view(-1, K, *y.shape[1:]).mean(1, keepdim=True).expand(-1, K, -1, -1).reshape(y.shape)
                        y = y * op.keep + (g + op.own * (y - g)) * (1 - op.keep)
                    else:
                        y = y * (op.keep + op.own * (1 - op.keep))
                if (pi.drive is not None or pi.noise_project or pi.tie_left is not None or create is not None
                        or op is not None):
                    self.rand = pi.noise * (y @ pi.inv)
                if pi.drive is not None:
                    pi.pay_noise(cx, y, self._dt, self.seconds)  # ledger "pathwise" (§55)
            if self.rand is not None and getattr(pi, "creation_map", None) is not None:  # PH creation map (§65.12)
                self.rand = pi.creation_map.apply(self.rand, self.doy, xa + self.xbar, getattr(s, "q", None), anom=xa)
            if self.rand is not None and getattr(pi, "attractor", None) is not None:  # creation gated by the level
                self.rand = pi.attractor.scale_noise(self.rand)
            if self.rand is not None and getattr(pi, "topo_gate", None) is not None:  # creation moved to seeds (§65.7)
                self.rand = pi.topo_gate.apply_noise(core, xa + self.xbar, self.rand)
            self.op = None
            if pi.flow_op is not None and self.op_on:  # the small scales' innovation of the day, given the day's
                op = pi.flow_op  # forecast (§65.27)
                if abs(self.seconds - 86400.0) > 1.0:
                    raise ValueError("the operator's statistics are a day's: its forcing must span one day")
                w = min(op.window, self.n_steps)
                if self.k == self.n_steps - w:  # the state now is the day's forecast; the increment enters over the
                    inc = op.draw(pi, cx, self.doy)  # rest of the day as a constant rate
                    self._op_m = inc * (self.n_steps / w)
                    self._op_v = self._op_m @ pi.inv
                    if pi.ledger_every:  # the energy the two parts give the anomaly (J/m², metric of the law)
                        w2 = (pi.hm**2)[None, op.rows]
                        x0, t, e = cx[:, op.rows], op.last["tie"], op.last["innovation"]
                        for key, v in (("op_tie_n13+", w2 * (x0 * t + 0.5 * t**2)),
                                       ("op_new_n13+", w2 * ((x0 + t) * e + 0.5 * e**2))):
                            pi.book[key] = pi.book.get(key, 0.0) + v.sum((-2, -1)).double() / pi.area
                if self.k >= self.n_steps - w:
                    self.op = self._op_v
            if pi.momentum or pi.metric:  # what the Π field does to the state in this sub-step (per day, modes;
                d = det_m + self.src_m + (pi.noise * y if pi.noise > 0 else 0)  # the written fields)
                if self.op is not None:
                    d = d + self._op_m
                if set(pi.write) != set(pi.fields):
                    keep = torch.zeros(pi.P, dtype=d.dtype, device=d.device)
                    for f in pi.write:
                        keep[pi.rows[f]] = 1
                    d = d * keep[:, None]
                self.d_m = d
                if pi.momentum:
                    pi._d_last = d
        d = self.det if self.rand is None else self.det + self.rand
        self.f = self._rates(core, s, d if self.op is None else d + self.op)
        if self.src_q is not None:
            self.f["q"] = self.src_q + self.f["q"] if "q" in self.f else self.src_q
        self.f_rand = None if self.rand is None else self._rates(core, s, self.rand)
        self.zero = torch.zeros_like(s.zeta)

    def begin_step(self, core, s, dt: float):
        """Called by ``core.integrate`` before every sub-step."""
        pi = self.pi
        if pi.evolution == "flow" and not self.fresh:
            self._dt = float(dt)
            self._refresh(core, s)
        self.fresh = False
        if pi.ledger_every and self.k % pi.ledger_every == 0:
            self._book(core, s, dt)
        self.k += 1

    def end_step(self, core, s0, s1, dt: float):
        """Called by ``core.integrate`` after every sub-step with the state before and after it: the metric part of
        the law (design.md §28). The core's own change of the sub-step, c = x₁ − x₀ − (what the Π field did) − (the
        core's mean drift), is scaled at once: x₁ ← x₁ + K c + E ∂_λc, mode by mode. No delay, so a Hermitian
        positive 1 + K turns the core's conversion into the conversion of a deformed metric and creates nothing.
        The pressure part adds no mass (zero area mean of its pₛ change)."""
        pi = self.pi
        if not pi.metric:
            return s1
        frac = dt / self.seconds
        x1 = pi.pack_state(s1)
        c = (x1 - pi.pack_state(s0)) @ pi.fwd - frac * (self.drift_m + (self.d_m if self.d_m is not None else 0))
        add = torch.einsum("mpq,bqm->bpm", pi.Km, c)
        if pi.metric_rotation:
            add = add + torch.einsum("mpq,bqm->bpm", pi.Em, pi.rotate(core, c @ pi.inv) @ pi.fwd)
        if set(pi.write) != set(pi.fields):
            keep = torch.zeros(pi.P, dtype=add.dtype, device=add.device)
            for f in pi.write:
                keep[pi.rows[f]] = 1
            add = add * keep[:, None]
        if pi.ledger_every:  # the work of the metric part on the anomaly, in the energy metric (J/m²), per band
            xt = (x1 @ pi.fwd - self.xbar_m) * pi.hm
            pm = (xt * pi.hm * add).sum(-2) @ pi.band.to(xt)
            for j, b in enumerate(LEDGER_BANDS):
                key = f"law_metric_{b}"
                pi.book[key] = pi.book.get(key, 0.0) + (pm[:, j] / pi.area).double()
        d = add @ pi.inv  # [B, P, V]
        rows = pi.rows
        g = lambda n, x: x + d[:, rows[n]] if n in rows and n in pi.write else x  # noqa: E731
        lnps = s1.lnps
        if "lnps" in pi.write:
            ps = torch.exp(s1.lnps)
            dps = ps * d[:, -1]
            dps = dps - core.ops.mean(dps)[..., None]
            lnps = torch.log(ps + dps)
        return self.cls(g("zeta", s1.zeta), g("div", s1.div), g("temp", s1.temp), g("q", s1.q).clamp_min(0), lnps)

    def _get(self, f, name, like):
        return f[name] if name in f else torch.zeros_like(like)

    def _moved(self, s, f, dt):
        g = lambda n, x: x + dt * f[n] if n in f else x  # noqa: E731
        return self.cls(g("zeta", s.zeta), g("div", s.div), g("temp", s.temp), (g("q", s.q)).clamp_min(0),
                        torch.log(torch.exp(s.lnps) + dt * f["ps"]))

    def _book(self, core, s, dt):
        """Work of the forcing over the sub-step, E(x + Δt F) − E(x), scaled to the sub-steps it stands for."""
        pi = self.pi
        w = pi.ledger_every / float(core.ops.mass.sum())
        k0, e0, l0 = pi.energies(core, s)
        k1, e1, l1 = pi.energies(core, self._moved(s, self.f, dt))
        parts = {"kinetic": k1 - k0, "energy": e1 - e0, "latent": l1 - l0}
        if self.f_rand is not None:
            k2, e2, l2 = pi.energies(core, self._moved(s, self.f_rand, dt))
            parts.update(kinetic_random=k2 - k0, energy_random=e2 - e0, latent_random=l2 - l0)
        for name, v in parts.items():
            pi.book[name] = pi.book.get(name, 0.0) + w * v.double()
        if self.reg is not None:  # the Kähler ledger (design.md §28): the work of each part of the law on the anomaly
            from ncore.stochastic.kahler import PARTS  # in the energy metric, ⟨x̃, W^½ d_part⟩, per band (J/m²)
            scale = pi.ledger_every * dt * pi.gain / self.seconds / pi.area
            xt = self.reg[:, :pi.P] * pi.hm  # x̃ [B, P, M]
            bw = pi.band.to(xt)
            acc = lambda key, v: pi.book.__setitem__(key, pi.book.get(key, 0.0) + v.double())  # noqa: E731
            for i, name in enumerate(PARTS):
                if (name == "momentum" and not pi.momentum) or name == "metric":
                    continue
                d = torch.einsum("mpr,brm->bpm", pi.Bparts[i], self.reg)
                pm = (xt * pi.hm * d).sum(-2) @ bw  # [B, bands]
                for j, b in enumerate(LEDGER_BANDS):
                    acc(f"law_{name}_{b}", scale * pm[:, j])
            if self.lat is not None:  # the work of the law's latitude part, outside the Kähler split
                pm = (xt * pi.hm * torch.einsum("mpr,brm->bpm", pi.Lm, self.lat)).sum(-2) @ bw
                for j, b in enumerate(LEDGER_BANDS):
                    acc(f"law_latitude_{b}", scale * pm[:, j])
            if pi.tie_rate is not None:  # the work of the state tie, outside the law's gain (≤ 0 per member about
                pm = -(xt * pi.tied(xt) * pi.tie_rate).sum(-2) @ bw  # the anomaly, ≤ 0 in the members' sum otherwise)
                for j, b in enumerate(LEDGER_BANDS):
                    acc(f"law_tie_{b}", pi.ledger_every * dt / self.seconds / pi.area * pm[:, j])
            # time-weighted energies (J/m² × s; the mean follows on division by the seconds): the anomaly's and
            # the momentum's, ½|x̃|² and ½|Π̃|², per band
            ew = pi.ledger_every * dt / pi.area
            ex = 0.5 * (xt**2).sum(-2) @ bw
            for j, b in enumerate(LEDGER_BANDS):
                acc(f"anomaly_energy_{b}", ew * ex[:, j])
            if pi.momentum and "v" in pi.kinds:
                i0 = pi.kinds.index("v") * pi.P
                em = 0.5 * ((self.reg[:, i0:i0 + pi.P] * pi.hm) ** 2).sum(-2) @ bw
                for j, b in enumerate(LEDGER_BANDS):
                    acc(f"momentum_energy_{b}", ew * em[:, j])
        pi.book["seconds"] = pi.book.get("seconds", 0.0) + dt * pi.ledger_every

    def __call__(self, x):
        f = self.f
        fq = f.get("q")
        if fq is not None:  # the law and the standing source dry a layer only as far as the water it holds (within
            fq = torch.maximum(fq, -x.q.clamp_min(0) * (self.n_steps / self.seconds))  # a sub-step)
        ft = self._get(f, "temp", self.zero)
        if self.pi.latent == "convert":  # the law's water change condenses / evaporates: c_p δT + L δq = 0 (the
            ft = ft - (LATENT / CP_DRY) * (fq if self.src_q is None else fq - self.src_q)  # standing source's does not)
        t = self.cls(self._get(f, "zeta", self.zero), self._get(f, "div", self.zero), ft,
                     self.zero if fq is None else fq, f["ps"] / torch.exp(x.lnps))
        return t if self.extra is None else t + self.extra
