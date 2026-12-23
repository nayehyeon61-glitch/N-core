"""Panel 1's heating: the heating of the fine grid inferred from the coarse state (design.md §65.29).

The 5.625° state does not hold the precipitation of the 1.5° grid, but it fixes most of it. A small convolutional
network (fitted by ``scripts/topo/precision_net.py heat``) reads the daily-mean state a forecast day starts from and
gives the anomaly, from the climate of its training years, of the box-mean latent and sensible heating of that day's
window (W/m²), with a spread of its own for each. ``InferredHeating`` holds that anomaly inside the core over the day:

    ∂T/∂t  = g / (c_p pₛ) · [Q′_latent · deep(σ) + Q′_sensible · shallow(σ)]
    ∂q/∂t  = −(g / pₛ) · (Q′_latent / L_v) · w(σ),          Σ_k w_k Δσ_k = 1,

deep = a half sine between σ = ``top`` and the ground, shallow = exp(−(1 − σ)/``depth``), both of unit column weight.
The second line is the vapour the rain takes, shared over the layers in proportion to their vapour (``sink="q"``) or
to vapour × deep (``"q deep"``); a layer gives at most nine tenths of its vapour in a day. Only an anomaly goes in:
the core's relaxation to the climate and the Π law's standing source stand for the mean heating (§24: the mean
counted twice doubled the planetary-scale wind).

The mean is a function of the state alone, so every member gets the heating of its own state. ``spread`` > 0 adds
the part the coarse state does not fix: the network's own spread times a random field per member that is smooth in
space (degrees ≤ ``spread_degree``) and remembered over ``spread_days``. With ``members`` = K > 1 the fields of the
K members of an initial state (consecutive rows) sum to zero, as the Π field's random force does: the draw then
moves the members apart and not their mean. The defaults are what the network's standardised error of the unseen
year 2017 shows: correlation 0.43 with the next cell to the east (0.17 to the north), 0.42 with the next day, rms
1.03 (latent; the sensible one is smoother, 0.57 and 0.64); its skewness (+0.8) is not modelled.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ncore.dynamics.moisture import LATENT_HEAT
from ncore.dynamics.primitive import CP_DRY, GRAVITY

HEAT_LEVELS = (250, 500, 700, 850, 925)
HEAT = ("latent", "sensible")
YEAR_DAYS = 365.25
# the names of the network's channels, in the order ``heat_channels`` gives them (a network may leave some out: the
# file's "keep" holds 0 for those)
CHANNELS = tuple([f"{v}{p}" for v in ("u", "v", "t", "q", "z", "rh") for p in HEAT_LEVELS]
                 + ["sp", "t2m", "land", "height", "sinlat", "coslat", "cosday", "sinday", "clim_latent", "clim_sensible"])


class Net(nn.Module):
    """Three 3 × 3 convolutions, periodic in longitude (the edge rows repeated in latitude), and a 1 × 1 read-out."""

    def __init__(self, cin: int, cout: int, width: int = 48):
        super().__init__()
        self.c = nn.ModuleList([nn.Conv2d(cin, width, 3), nn.Conv2d(width, width, 3), nn.Conv2d(width, width, 3)])
        self.o = nn.Conv2d(width, cout, 1)

    @staticmethod
    def pad(x):
        x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
        return torch.cat([x[..., :1, :], x, x[..., -1:, :]], -2)

    def forward(self, x):
        for c in self.c:
            x = nn.functional.gelu(c(self.pad(x)))
        return self.o(x)


def seasonal_eval(coef: torch.Tensor, doy: torch.Tensor) -> torch.Tensor:
    """coef [3, ...] of 1, cos, sin of 2π doy / 365.25 at the days ``doy`` [B] → [B, ...]."""
    ang = 2 * math.pi * doy.to(coef) / YEAR_DAYS
    s = torch.stack([torch.ones_like(ang), torch.cos(ang), torch.sin(ang)], 1)
    return torch.tensordot(s, coef, 1)


def heat_channels(state: dict, levels, lat_deg, land, height_km, doy, clim) -> torch.Tensor:
    """The heating network's channels [B, 40, lat, lon] of a coarse daily state.

    ``state``: u, v, t, q, z [B, levels, lat, lon] on ``levels`` (hPa), sp, t2m [B, lat, lon], in SI units;
    ``land`` and ``height_km`` [lat, lon]; ``doy`` [B] the day of the year the state is of (0 = 1 January);
    ``clim`` [B, 2, lat, lon] the climate of the two heatings (W/m²) of the day the window ends in.
    Order: u, v, T, q, z and relative humidity at HEAT_LEVELS, pₛ/10⁵, T 2 m, land, height, sin φ, cos φ, cos and sin
    of the season, the two climates."""
    lev = [int(x) for x in levels]
    k = [lev.index(p) for p in HEAT_LEVELS]
    f = {v: torch.as_tensor(state[v])[:, k].float() for v in ("u", "v", "t", "q", "z")}
    p = 100.0 * torch.tensor(HEAT_LEVELS, dtype=torch.float32, device=f["t"].device)[None, :, None, None]
    es = 611.2 * torch.exp(17.67 * (f["t"] - 273.15) / (f["t"] - 29.65))
    rh = f["q"] / (0.622 * es / (p - 0.378 * es).clamp_min(1.0))
    dev = f["t"].device
    lat = torch.deg2rad(torch.as_tensor(np.asarray(lat_deg), dtype=torch.float32, device=dev))
    b, nlat, nlon = f["u"].shape[0], f["u"].shape[-2], f["u"].shape[-1]
    ang = 2 * math.pi * torch.as_tensor(doy, device=dev).float() / YEAR_DAYS
    full = lambda x: x.expand(b, 1, nlat, nlon)  # noqa: E731
    flat = [torch.as_tensor(state["sp"]).float()[:, None] / 1e5, torch.as_tensor(state["t2m"]).float()[:, None],
            full(torch.as_tensor(land, device=dev).float()[None, None]),
            full(torch.as_tensor(height_km, device=dev).float()[None, None]),
            full(torch.sin(lat)[None, None, :, None]), full(torch.cos(lat)[None, None, :, None]),
            full(torch.cos(ang)[:, None, None, None]), full(torch.sin(ang)[:, None, None, None])]
    return torch.cat([*f.values(), rh, *flat, torch.as_tensor(clim).float().to(dev)], 1)


class InferredHeating(nn.Module):
    """The inferred heating as a forcing of the σ core: ``forward(x, s0, doy)`` → the rates of a ``SigmaDualState``.

    ``file``: what ``precision_net.py heat`` keeps (the network, its normalisation, the climate of the training
    years, the land mask and height of its grid). ``latent``, ``sensible``: factors on the two anomalies.
    ``min_degree`` > 0 drops the heating's spherical-harmonic degrees below it on the mesh (§24's remedy when the
    planetary part is counted twice); the vapour sink keeps all degrees. ``modes``: the mesh's own harmonics
    [V, M] with their degrees [M] (the Π field's), needed for ``min_degree`` and for ``spread``.

    ``reference``: the heating climate the core already holds, an .npz of ``latent`` and ``sensible`` [3, lat, lon]
    (mean and first annual harmonic, as ``heating_clim.npz``). The network gives the anomaly from the climate of its
    training years; a core whose standing source was fitted on the residuals of another year holds that year's mean
    heating already, so the anomaly it lacks is the one from that year's climate: the difference of the two climates
    is added to what the network gives (design.md §65.29 (15))."""

    def __init__(self, core, mesh_lat, mesh_lon, levels_hpa, lat_deg, lon_deg, file: str, latent: float = 1.0,
                 sensible: float = 1.0, sink: str | None = "q", top: float = 0.15, depth: float = 0.1,
                 spread: float = 0.0, spread_degree: int = 24, spread_days: float = 1.2, min_degree: int = 0,
                 members: int = 1, seed: int = 0, reference: str | None = None):
        super().__init__()
        blob = torch.load(file, map_location="cpu", weights_only=False)
        if tuple(blob["levels"]) != HEAT_LEVELS:
            raise ValueError("the heating network was fitted on other levels")
        if sink not in (None, "q", "q deep"):
            raise ValueError(f"sink {sink!r}: None, 'q' or 'q deep'")
        self.levels, self.lat_deg = [int(x) for x in levels_hpa], np.asarray(lat_deg, float)
        self.latent, self.sensible, self.sink = float(latent), float(sensible), sink
        self.spread, self.spread_degree, self.spread_days = float(spread), int(spread_degree), float(spread_days)
        self.min_degree, self.members, self.seed = int(min_degree), int(members), int(seed)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        self.register_buffer("mu", t(blob["mu"]))
        self.register_buffer("sd", t(blob["sd"]))
        self.register_buffer("scale", t(blob["scale"]))
        self.register_buffer("clim", t(blob["clim"]))  # [3, 2, lat, lon]
        shift = None  # [3, 2, lat, lon]: the training years' climate less the reference's
        if reference is not None:
            r = np.load(reference)
            ref = torch.stack([t(r["latent"]), t(r["sensible"])], 1)
            if ref.shape != self.clim.shape:
                raise ValueError(f"the reference climate {tuple(ref.shape)} is not on the network's grid {tuple(self.clim.shape)}")
            shift = self.clim - ref
        self.register_buffer("shift", shift)
        keep = blob.get("keep")  # [C] of 0 / 1: the channels the network was fitted with (all of them if absent)
        self.register_buffer("keep", torch.ones(len(CHANNELS)) if keep is None else t(keep))
        self.register_buffer("land", t(blob["land"]))
        self.register_buffer("height", t(blob["height_km"]))
        self.net = Net(self.mu.shape[1], 4, int(blob["width"]))
        self.net.load_state_dict(blob["state"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        # bilinear from the grid to the mesh's cells (held beyond the first and last row, periodic in longitude)
        lat_c, lon_c = np.asarray(lat_deg, float), np.asarray(lon_deg, float)
        lat_v = np.rad2deg(np.asarray(mesh_lat, float))
        lon_v = np.rad2deg(np.asarray(mesh_lon, float)) % 360.0
        fi = np.clip((lat_v - lat_c[0]) / (lat_c[1] - lat_c[0]), 0, len(lat_c) - 1)
        i0 = np.minimum(fi.astype(int), len(lat_c) - 2)
        fj = ((lon_v - lon_c[0]) % 360.0) / (lon_c[1] - lon_c[0])
        j0 = fj.astype(int) % len(lon_c)
        self.register_buffer("i0", torch.as_tensor(i0))
        self.register_buffer("j0", torch.as_tensor(j0))
        self.register_buffer("j1", torch.as_tensor((j0 + 1) % len(lon_c)))
        self.register_buffer("wi", t(fi - i0))
        self.register_buffer("wj", t(fj - np.floor(fj)))
        sig, ds = core.sigma.detach().double().cpu(), core.dsigma.detach().double().cpu()
        deep = torch.where(sig > top, torch.sin(math.pi * (sig - top) / (1 - top)), torch.zeros_like(sig)).clamp_min(0)
        shallow = torch.exp(-(1 - sig) / depth)
        self.register_buffer("deep", (deep / (deep * ds).sum()).float())
        self.register_buffer("shallow", (shallow / (shallow * ds).sum()).float())
        self.register_buffer("ds", ds.float())
        self.modes = None  # (fwd [V, M], inv [M, V], deg [M]): ``set_modes``
        self.silent = False  # True: the mean alone, no random number (the deterministic forecast of a warm start)
        self._eps = None
        self._gen = None
        self.last = None  # what the last call inferred: {"mean", "sd" [B, 2, lat, lon], "applied" [B, 2, V]} (W/m²)

    def set_modes(self, fwd, inv, deg):
        self.modes = (fwd.detach().float(), inv.detach().float(), deg.detach().cpu())

    def reset(self):
        """A new forecast: the random part starts afresh."""
        self._eps = None
        self._gen = None

    def to_cells(self, f):
        """[..., lat, lon] → [..., V]."""
        wi, wj = self.wi.to(f), self.wj.to(f)
        i0, j0, j1 = self.i0, self.j0, self.j1
        return ((1 - wi) * (1 - wj) * f[..., i0, j0] + (1 - wi) * wj * f[..., i0, j1]
                + wi * (1 - wj) * f[..., i0 + 1, j0] + wi * wj * f[..., i0 + 1, j1])

    @torch.no_grad()
    def infer(self, x: dict, doy: torch.Tensor):
        """The anomaly of the two heatings of the window that starts from ``x`` and its spread [B, 2, lat, lon], W/m².
        ``doy`` [B]: the day of the year ``x`` is of."""
        doy = torch.as_tensor(doy).reshape(-1)
        clim = seasonal_eval(self.clim, doy + 1)
        ch = heat_channels(x, self.levels, self.lat_deg, self.land, self.height, doy, clim)
        o = self.net((ch - self.mu) / self.sd * self.keep[None, :, None, None])
        mean = o[:, :2] * self.scale
        if self.shift is not None:  # counted from the reference's climate
            mean = mean + seasonal_eval(self.shift, doy + 1)
        return mean, torch.exp(0.5 * o[:, 2:].clamp(-8, 8)) * self.scale

    def _random(self, shape, like):
        """A unit-variance field per row and heating [B, 2, V], smooth in space, remembered over ``spread_days``."""
        if self.modes is None:
            raise ValueError("spread needs the mesh's harmonics: set_modes")
        fwd, inv, deg = self.modes
        if self._gen is None:
            self._gen = torch.Generator().manual_seed(self.seed)
        on = ((deg >= 1) & (deg <= self.spread_degree)).float()
        z = torch.randn(shape[0], 2, len(deg), generator=self._gen) * on
        k = self.members
        if k > 1:
            if shape[0] % k:
                raise ValueError(f"{shape[0]} rows are not whole groups of {k} members")
            z = z.view(-1, k, *z.shape[1:])
            z = ((z - z.mean(1, keepdim=True)) * math.sqrt(k / (k - 1))).flatten(0, 1)
        f = (z.to(inv) @ inv)
        f = f / f.pow(2).mean().sqrt().clamp_min(1e-12)  # unit variance over rows and cells (the centring is kept)
        a = math.exp(-1.0 / max(self.spread_days, 1e-6))
        if self._eps is None or self._eps.shape != f.shape:
            self._eps = f
        else:
            self._eps = a * self._eps + math.sqrt(1 - a * a) * f
        return self._eps.to(like)

    def forward(self, x: dict, s0, doy: torch.Tensor):
        mean, sd = self.infer(x, doy)
        q = self.to_cells(mean)  # [B, 2, V]
        if self.spread > 0 and not self.silent:
            q = q + self.spread * self.to_cells(sd) * self._random(q.shape, q)
        q = q * torch.tensor([self.latent, self.sensible]).to(q)[None, :, None]
        self.last = {"mean": mean, "sd": sd, "applied": q}
        heat = q
        if self.min_degree > 0:
            if self.modes is None:
                raise ValueError("min_degree needs the mesh's harmonics: set_modes")
            fwd, inv, deg = self.modes
            heat = ((q.to(fwd) @ fwd) * (deg >= self.min_degree).to(fwd)) @ inv
        ps = torch.exp(s0.lnps.double())
        rate = GRAVITY / (CP_DRY * ps)  # K/s per W/m² of a layer of unit Δσ weight
        col = (heat[:, 0].double()[:, None] * self.deep.double()[None, :, None]
               + heat[:, 1].double()[:, None] * self.shallow.double()[None, :, None])
        dq = torch.zeros_like(s0.q)
        if self.sink:
            vap = s0.q.double().clamp_min(0)
            share = vap * self.deep.double()[None, :, None] if self.sink == "q deep" else vap
            column = (share * self.ds.double()[None, :, None]).sum(1).clamp_min(1e-12)
            dq = -(q[:, 0].double() / LATENT_HEAT * GRAVITY / (ps * column))[:, None] * share  # kg/kg per second
            dq = torch.maximum(dq, -0.9 * vap / 86400.0).to(s0.q)
        return type(s0)(torch.zeros_like(s0.u), (rate[:, None] * col).to(s0.temp), dq, torch.zeros_like(s0.lnps))
