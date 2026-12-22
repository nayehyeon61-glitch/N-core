"""The PH creation map of the Π field (design.md §65.12).

What the topology showed (§65.8–65.11): almost all the topological events the core misses in a day are births of
small structures (n ≥ 13), and no part of the Π law makes them. The random force of Π, y ~ N(0, Q_n), has a fitted
covariance of 50–90 % of the one-day residual there, but the core takes most of it out within the day (∇⁴, grid↔mesh):
what is left after one day is 3–5 % of the residual's variance. In the ensemble world the Itô kicks (vorticity only,
n 6–24) make up most of the z500 structures, but not the temperature ones: t850 at n 13–30 keeps 0.74–0.90 of the
ERA5 amplitude, z500 at n 21–30 0.80–0.90, and the tropics get too many z500 structures at n 13–20 late in the run.

The map: in each band b of the spontaneous creation of Π (n 13–20, n 21–30) and each field (ζ, T), the random force is
modulated by an amplitude field that depends on the conditions of the place and day,

    y_b  ←  P_b [ a_b,f(x, t) · y_b ],     a_b,f(x, t) = Σ_k w_k(|φ(x)|, s(x, t)) · exp θ_b,f,k ,

with P_b the projection onto the band (the law's own modes) and {w_k} a partition of unity subordinate to an open
cover of the condition space: overlapping intervals of |latitude| (hat functions at the nodes ``lat_nodes``) times
the two halves of the season (s = local winter-ness = cos(2π(doy − 14)/365.25)·sign φ, hats at s = −1 and +1). The
nerve of the cover is the grid graph of its nodes; θ per node is calibrated (scripts/topo/cmap_calib.py) so that the
ensemble's topological mass in the band (the persistence of its structures, by the node they sit in) is that of ERA5,
the distribution view of Louw & Ortega (arXiv:2512.15530) on topological statistics. Like SKEB (Shutts 2005, Berner et
al. 2009) the creation is band-limited and random; unlike it, its amplitude is set per condition by topology, and the
temperature part (which SKEB leaves out and the Itô kicks of this core do not make) is calibrated on its own.

State cover (design.md §65.13, 감자 12-21 22:40 KST: the PH structure should not be held fixed; it should follow the
changes in time made by the Earth's rotation and by convection). With ``cover = "state"`` the cover is recomputed from
the forecast state at every refresh of the Π field, so its nodes move with the weather: |latitude| × the local Rossby
number of the 500 hPa flow (Ro = ζ₅₀₀ sign φ / (2Ω max(|sin φ|, sin 15°)): anticyclonic, weak, cyclonic) × the lower
tropospheric convective stability S = θe₅₀₀ − θe₈₅₀ (θe ≈ θ exp(L q / (c_p T)); negative = potentially unstable,
convective; the dry θ difference does not see tropical convection). Both are taken from the state on the σ
levels (interpolated in ln p, p = σ pₛ) and kept to n ≤ ``env_n`` (the environment of the small structures, not the
small structures themselves). The diurnal cycle is not represented (the data are daily means).

Coherent creation (``coherent``; design.md §65.15, 감자 12-22 09:35 KST). In ERA5 the phase of the environment waves
(n ≤ 12) says where a low and where a high of n 13–20 is born; the Π law keeps that relation, the additive force does
not know it and weakens it. The coherent part y_b += s · x′_b · ξ, with one smooth unit-variance pattern ξ (degrees
``src``) for all fields and levels (as the patterns of SPPT, Palmer et al. 2009, here on the state of a band and not
on a tendency), makes the structures that are there grow or decay together: their places, signs and vertical
structure, and with them their phase in the wave, stay.
"""
from __future__ import annotations

import math

import torch
from torch import nn

YEAR_DAYS = 365.25
OMEGA = 7.292e-5
KAPPA = 0.2857


def hat_weights(x: torch.Tensor, nodes) -> torch.Tensor:
    """[K, *x.shape]: piecewise-linear hat functions at the sorted ``nodes`` (a partition of unity on their range;
    constant beyond the ends)."""
    nodes = [float(v) for v in nodes]
    x = x.clamp(nodes[0], nodes[-1])
    w = []
    for k, c in enumerate(nodes):
        left = nodes[k - 1] if k > 0 else None
        right = nodes[k + 1] if k + 1 < len(nodes) else None
        wk = torch.zeros_like(x)
        if left is not None:
            m = (x >= left) & (x <= c)
            wk = torch.where(m, (x - left) / (c - left), wk)
        if right is not None:
            m = (x >= c) & (x <= right)
            wk = torch.where(m, (right - x) / (right - c), wk)
        if left is None:
            wk = torch.where(x <= c, torch.ones_like(x), wk)
        if right is None:
            wk = torch.where(x >= c, torch.ones_like(x), wk)
        w.append(wk)
    return torch.stack(w)


def theta_e(T, q, p_rel):
    """Equivalent potential temperature (simple form) θ exp(L q / (c_p T)) at pressure p_rel × 1000 hPa."""
    if isinstance(q, (int, float)) and q == 0:
        return T * p_rel ** (-KAPPA)
    if not isinstance(T, torch.Tensor):
        import numpy as np
        return T * p_rel ** (-KAPPA) * np.exp(2.5e6 * q / (1004.0 * T))
    return T * p_rel ** (-KAPPA) * torch.exp(2.5e6 * q / (1004.0 * T))


class CreationMap(nn.Module):
    """Condition-dependent amplitude of Π's spontaneous creation in the small-scale bands (see the module text).

    ``spec``: ``bands`` [[13, 20], [21, 30]], ``fields`` ["zeta", "temp"] (rows of the law; others untouched),
    ``lat_nodes`` [0, 30, 60, 90] (degrees), and the gains exp θ ≥ 0 per node: ``gains`` (nested lists
    [band][field][lat node][season node], season nodes = (summer, winter)), ``theta`` (the same as logarithms) or
    ``gain`` (one number for every node)."""

    def __init__(self, core, pi, spec: dict):
        super().__init__()
        self.bands = [tuple(int(v) for v in b) for b in spec.get("bands", [[13, 20], [21, 30]])]
        self.fields = list(spec.get("fields", ["zeta", "temp"]))
        self.lat_nodes = [float(v) for v in spec.get("lat_nodes", [0, 30, 60, 90])]
        nb, nf, nl = len(self.bands), len(self.fields), len(self.lat_nodes)
        self.cover = spec.get("cover", "static")
        if self.cover not in ("static", "state"):
            raise ValueError(f"cover must be 'static' or 'state', got {self.cover!r}")
        if self.cover == "state":
            self.ro_nodes = [float(v) for v in spec.get("ro_nodes", [-0.15, 0.0, 0.15])]
            self.stab_nodes = [float(v) for v in spec.get("stab_nodes", [-5.0, 5.0, 15.0])]
            self.env_n = int(spec.get("env_n", 12))
            node_shape = (nb, nf, nl, len(self.ro_nodes), len(self.stab_nodes))
        else:
            node_shape = (nb, nf, nl, 2)
        if "gains" in spec:
            g = torch.as_tensor(spec["gains"], dtype=torch.float64)
        elif "theta" in spec:
            g = torch.exp(torch.as_tensor(spec["theta"], dtype=torch.float64))
        else:
            g = torch.full(node_shape, float(spec.get("gain", 1.0)), dtype=torch.float64)
        if tuple(g.shape) != node_shape or (g < 0).any():
            raise ValueError(f"gains must be ≥ 0 of shape {node_shape}, got {tuple(g.shape)}")
        for f in self.fields:
            if f not in pi.rows:
                raise ValueError(f"field {f!r} is not a row of the law ({list(pi.rows)})")
        dt = pi.inv.dtype
        self.register_buffer("gains", g, persistent=False)
        st = None
        if "stim" in spec:
            st = torch.as_tensor(spec["stim"], dtype=torch.float64)
        elif float(spec.get("stim_gain", 0.0)) > 0:
            st = torch.full(node_shape, float(spec["stim_gain"]), dtype=torch.float64)
        if st is not None and (tuple(st.shape) != node_shape or (st < 0).any()):
            raise ValueError(f"stim must be ≥ 0 of shape {node_shape}, got {tuple(st.shape)}")
        self.register_buffer("stim", st, persistent=False)
        mv = spec.get("move")  # topology-preserving displacement (design.md §65.14)
        self.move_km = None
        if mv:
            km = mv["km"] if isinstance(mv, dict) else mv
            km = torch.as_tensor(km, dtype=torch.float64).reshape(-1).expand(nb).clone()
            if (km < 0).any():
                raise ValueError("move km must be ≥ 0")
            lo, hi = (mv.get("src", [6, 20]) if isinstance(mv, dict) else [6, 20])
            self.move_src = (int(lo), int(hi))
            self.move_fields = list(mv.get("fields", self.fields)) if isinstance(mv, dict) else list(self.fields)
            for f in self.move_fields:
                if f not in self.fields:
                    raise ValueError(f"move field {f!r} is not one of the map's fields {self.fields}")
            self.move_km = km
            self.ops = core.ops
            self.zrows = pi.rows["zeta"]
        co = spec.get("coherent")
        self.coh = None
        if co:
            c = torch.as_tensor(co["s"], dtype=torch.float64).reshape(-1).expand(nb).clone()
            if (c < 0).any():
                raise ValueError("coherent s must be ≥ 0")
            self.coh, self.coh_src = c, tuple(int(v) for v in co.get("src", [1, 8]))
            self.zrows = pi.rows["zeta"]
            self.register_buffer("coh_mask", ((pi.deg >= self.coh_src[0]) & (pi.deg <= self.coh_src[1])).to(dt),
                                 persistent=False)
        sinlat = core.ops.unit_xyz[:, 2].double()
        self.register_buffer("sign", torch.sign(sinlat).to(dt), persistent=False)
        self.register_buffer("w_lat", hat_weights(torch.rad2deg(torch.asin(sinlat.clamp(-1, 1))).abs(),
                                                  self.lat_nodes).to(dt), persistent=False)  # [nl, V]
        self.register_buffer("mask", torch.stack([((pi.deg >= lo) & (pi.deg <= hi)) for lo, hi in self.bands]).to(dt),
                             persistent=False)  # [nb, M]
        rowsel = torch.zeros(nf, pi.P, dtype=dt)
        for j, f in enumerate(self.fields):
            rowsel[j, pi.rows[f]] = 1
        self.register_buffer("rowsel", rowsel, persistent=False)  # [nf, P]
        self.fwd, self.inv = pi.fwd, pi.inv
        self.rows = pi.rows
        if self.move_km is not None:
            lo, hi = self.move_src
            self.register_buffer("src_mask", ((pi.deg >= lo) & (pi.deg <= hi)).to(dt), persistent=False)
        self.register_buffer("lnsig", torch.log(core.sigma.double()).to(dt), persistent=False)  # [L]
        self.register_buffer("env", (pi.deg <= int(spec.get("env_n", 12))).to(dt), persistent=False)  # [M]
        self.register_buffer("fcor", (2 * OMEGA * torch.clamp(sinlat.abs(), min=math.sin(math.radians(15)))).to(dt),
                             persistent=False)
        self.last_conditions = None

    def _at_pressure(self, x: torch.Tensor, lnps: torch.Tensor, p: float) -> torch.Tensor:
        """x [B, L, V] on the σ levels (top → bottom) → [B, V] at pressure p (Pa), linear in ln p, held at the ends."""
        lp = self.lnsig[None, :, None] + lnps[:, None, :]  # [B, L, V]
        t = math.log(p)
        k = ((lp <= t).sum(1) - 1).clamp(0, lp.shape[1] - 2)  # [B, V]
        g = lambda a, i: a.gather(1, i[:, None]).squeeze(1)  # noqa: E731
        l0, l1 = g(lp, k), g(lp, k + 1)
        w = ((t - l0) / (l1 - l0)).clamp(0, 1)
        return (1 - w) * g(x, k) + w * g(x, k + 1)

    def conditions(self, state: torch.Tensor, q: torch.Tensor | None = None):
        """Packed state [B, P, V] (the law's layout) and specific humidity q [B, L, V] (kg/kg; None: dry) → (Ro, S)
        [B, V], each kept to the environment degrees."""
        lnps = state[:, self.rows["lnps"]][:, 0]
        zeta = self._at_pressure(state[:, self.rows["zeta"]], lnps, 5.0e4)
        T5 = self._at_pressure(state[:, self.rows["temp"]], lnps, 5.0e4)
        T8 = self._at_pressure(state[:, self.rows["temp"]], lnps, 8.5e4)
        q5 = q8 = 0.0
        if q is not None:
            q5 = self._at_pressure(q.to(state), lnps, 5.0e4)
            q8 = self._at_pressure(q.to(state), lnps, 8.5e4)
        S = theta_e(T5, q5, 0.5) - theta_e(T8, q8, 0.85)
        ro = zeta * self.sign / self.fcor
        sm = lambda f: (((f.to(self.fwd) @ self.fwd) * self.env.to(self.fwd)) @ self.inv).to(state)  # noqa: E731
        return sm(ro), sm(S)

    def winter(self, doy, B: int) -> torch.Tensor:
        """[B, V]: local winter-ness s = cos(2π(doy − 14)/365.25) · sign φ (+1 midwinter, −1 midsummer)."""
        d = torch.as_tensor(doy, dtype=torch.float64).reshape(-1)
        if d.numel() == 1:
            d = d.expand(B)
        if d.numel() != B:
            if B % d.numel():
                raise ValueError(f"doy of length {d.numel()} for a batch of {B}")
            d = d.repeat_interleave(B // d.numel())  # one doy per initial state, members next to each other
        c = torch.cos(2 * math.pi * (d - 14) / YEAR_DAYS).to(self.sign)
        return c[:, None] * self.sign[None]

    def _cover(self, doy, B: int, state: torch.Tensor | None = None, q: torch.Tensor | None = None):
        """The partition of unity of the cover at this refresh: ("state", w_ro [nr, B, V], w_st [ns, B, V]) or
        ("static", w_sea [B, 2, V]) (times ``w_lat`` [nl, V] in ``_field``)."""
        if self.cover == "state":
            if state is None:
                raise ValueError("the state cover needs the state")
            ro, S = self.conditions(state, q)
            self.last_conditions = (ro.detach(), S.detach())
            return "state", hat_weights(ro, self.ro_nodes), hat_weights(S, self.stab_nodes)
        s = self.winter(doy, B)
        return "static", torch.stack([(1 - s) / 2, (1 + s) / 2], 1)  # (summer, winter)

    def _field(self, g: torch.Tensor, W) -> torch.Tensor:
        """Node values g → [B, bands, fields, V] through the partition of unity W of ``_cover``."""
        if W[0] == "state":
            return torch.einsum("bflrs,lv,rnv,snv->nbfv", g.to(W[1]), self.w_lat, W[1], W[2])
        return torch.einsum("bflk,lv,nkv->nbfv", g.to(W[1]), self.w_lat, W[1])

    def amplitude(self, doy, B: int, state: torch.Tensor | None = None, q: torch.Tensor | None = None) -> torch.Tensor:
        """[B, bands, fields, V]: a_b,f(x, t)."""
        return self._field(self.gains, self._cover(doy, B, state, q))

    def weights(self, doy, B: int) -> torch.Tensor:
        """[B, lat nodes, 2, V]: the partition of unity of the cover (for the calibration)."""
        s = self.winter(doy, B)
        w_sea = torch.stack([(1 - s) / 2, (1 + s) / 2], 1)
        return self.w_lat[None, :, None] * w_sea[:, None]

    def displacement_stream(self, y: torch.Tensor) -> torch.Tensor:
        """The random displacement of the small structures: ψ̂ [B, V] from the barotropic (column-mean) random
        vorticity of Π kept to the degrees ``src``, ψ = Δ⁻¹ζ, normalised so that the area-mean |∇ψ̂|² = 1 on the unit
        sphere. u = k × ∇ψ̂ is non-divergent: it moves the structures and keeps their areas."""
        ops = self.ops
        z = y[:, self.zrows].mean(1)
        zs = ((z @ self.fwd) * self.src_mask) @ self.inv
        psi = ops.inverse_laplacian(zs.to(ops.mass.dtype))
        m = ops.mass.to(psi)
        nrm = ((ops.grad_dot(psi, psi) * m).sum(-1) / m.sum()).clamp_min(1e-60).sqrt()
        return psi / nrm[:, None]

    def apply(self, y: torch.Tensor, doy, state: torch.Tensor | None = None, q: torch.Tensor | None = None,
              anom: torch.Tensor | None = None) -> torch.Tensor:
        """y [B, P, V] (the random force on the vertices) → y with its band parts modulated and projected back.
        ``state``: the packed state [B, P, V] (needed by the state cover); ``anom``: its anomaly from the law's
        mean state (needed by the stimulated creation and the displacement)."""
        B = y.shape[0]
        W = self._cover(doy, B, state, q)
        a = self._field(self.gains, W).to(y)  # [B, nb, nf, V]
        st = ca = psi = xc = None
        if self.stim is not None or self.move_km is not None or self.coh is not None:
            if anom is None:
                raise ValueError("the stimulated and coherent creation and the displacement need the state anomaly")
            ca = anom.to(y) @ self.fwd
        if self.stim is not None:
            st = self._field(self.stim, W).to(y)
        if self.move_km is not None:
            psi = self.displacement_stream(y)
            rows_f = self.rowsel[[self.fields.index(f) for f in self.move_fields]].sum(0).clamp(max=1).to(y)  # [P]
        if self.coh is not None:  # one smooth pattern for all fields and levels, from the barotropic random force
            xc = ((y[:, self.zrows].mean(1) @ self.fwd) * self.coh_mask) @ self.inv  # [B, V]
            xc = xc / xc.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
        out = y
        cy = y @ self.fwd  # [B, P, M]
        for i in range(len(self.bands)):
            yb = (cy * self.mask[i]) @ self.inv  # the band part on the vertices
            fac = 1 + torch.einsum("fp,bfv->bpv", self.rowsel, a[:, i] - 1)  # rows outside the fields: 1
            new = yb * fac
            xb = None if ca is None else (ca * self.mask[i]) @ self.inv
            if st is not None:  # stimulated: a random fraction of the structures that are there
                xi = yb / yb.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)  # unit variance, same pattern
                new = new + torch.einsum("fp,bfv->bpv", self.rowsel, st[:, i]) * xb * xi
            if xc is not None and float(self.coh[i]) > 0:  # the structures that are there grow or decay together
                new = new + float(self.coh[i]) * xb * xc[:, None] * self.rowsel.sum(0).clamp(max=1).to(y)[None, :, None]
            if psi is not None and float(self.move_km[i]) > 0:  # moved, not made: −δ·∇x′_b, δ = D km per day
                xd = xb.to(psi)
                adv = self.ops.jacobian(psi[:, None, :].expand_as(xd), xd).to(y)  # = (k × ∇ψ̂)·∇x′_b / a
                new = new - float(self.move_km[i]) * 1.0e3 * adv * rows_f[None, :, None]
            out = out - yb + (new @ self.fwd * self.mask[i]) @ self.inv
        return out

    def export(self) -> dict:
        out = {"bands": [list(b) for b in self.bands], "fields": self.fields, "lat_nodes": self.lat_nodes,
               "gains": self.gains.tolist(), "cover": self.cover}
        if self.cover == "state":
            out.update(ro_nodes=self.ro_nodes, stab_nodes=self.stab_nodes, env_n=self.env_n)
        if self.stim is not None:
            out["stim"] = self.stim.tolist()
        if self.coh is not None:
            out["coherent"] = {"s": self.coh.tolist(), "src": list(self.coh_src)}
        if self.move_km is not None:
            out["move"] = {"km": self.move_km.tolist(), "src": list(self.move_src), "fields": self.move_fields}
        return out
