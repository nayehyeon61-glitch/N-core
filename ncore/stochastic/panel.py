"""Panel 1 inside the core: the day's model error inferred from the state the day starts from (design.md §65.31).

``UNet`` reads the coarse state on the data's grid; ``DayPanel`` makes its channels from the state the core is in at the
start of every forecast day and turns the output into the day's sources of the Π field, a constant tendency of the 27
rows (ζ and T on 13 layers, ln pₛ) and of the water vapour, and into the offset between nature's state and the core's own
in these rows. ``scripts/topo/day_net.py`` fits the network behind the core's linear response to such a source, so what it
gives is already what the core has to be given.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
from torch import nn

FULL = (250, 500, 700, 850, 925)  # hPa: the levels whose full wind, temperature and vapour the network sees
YEAR_DAYS = 365.25
EARLIER = ("u", "v", "t", "q", "z", "sp")  # the fields whose change in the six hours before the start a network may be shown (§65.63)


class Around(torch.autograd.Function):
    """One row and column around [B, C, lat, lon]: periodic in longitude, over a pole the row across (180° on). Its way back is
    written out: left to the pieces that the maps are put together from, it sums gradients of different memory layouts, which
    took a third of the time of a fit."""

    @staticmethod
    def layout(x):
        last = x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
        return torch.channels_last if last else torch.contiguous_format

    @staticmethod
    def forward(ctx, x):
        (B, C, H, W), n = x.shape, x.shape[-1] // 2
        y = torch.empty((B, C, H + 2, W + 2), dtype=x.dtype, device=x.device, memory_format=Around.layout(x))
        y[:, :, 1:-1, 1:-1] = x
        for a in (0, -1):
            y[:, :, a, 1:n + 1], y[:, :, a, n + 1:-1] = x[:, :, a, -n:], x[:, :, a, :-n]
        y[..., 0], y[..., -1] = y[..., -2], y[..., 1]
        return y

    @staticmethod
    def backward(ctx, g):
        n = (g.shape[-1] - 2) // 2
        x = g[:, :, 1:-1, 1:-1].clone(memory_format=Around.layout(g))
        x[..., -1] += g[:, :, 1:-1, 0]
        x[..., 0] += g[:, :, 1:-1, -1]
        for a in (0, -1):
            t = g[:, :, a, 1:-1].clone()
            t[..., -1] += g[:, :, a, 0]
            t[..., 0] += g[:, :, a, -1]
            x[:, :, a, -n:] += t[..., :n]
            x[:, :, a, :-n] += t[..., n:]
        return x


pad = Around.apply


class Block(nn.Module):
    def __init__(self, d: int, drop: float):
        super().__init__()
        self.a, self.b = nn.Conv2d(d, d, 3), nn.Conv2d(d, d, 3)
        self.drop = nn.Dropout2d(drop)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, x):
        h = self.a(pad(nn.functional.gelu(x)))
        return x + self.b(pad(self.drop(nn.functional.gelu(h))))


class UNet(nn.Module):
    """Three grids (5.6°, 11°, 22°) with ``blocks`` residual blocks on the way down and up, on every grid or, as a list, on the
    finest, the middle and the coarsest one; the output starts at 0. ``half``:
    the convolutions in half precision (bfloat16), for a fit on a processor that has it (AMX: 2.5 times faster, the gradient's
    direction the same to 1e-5).

    ``turns``: the coarser grids lie at fixed longitudes, so a globe turned by one cell gets another answer, and a fit can learn by heart
    where on them a place lies. With 4 (the width of the coarsest cells) the globe is turned by 0 … 3 cells: at random at every call while
    the network is fitted, by all of them when it is asked, whose answers are turned back and averaged."""

    half, turns = False, 1

    def __init__(self, cin: int, cout: int, width: int = 64, blocks=1, drop: float = 0.0):
        super().__init__()
        w, many = (width, width * 3 // 2, width * 2), (blocks,) * 3 if isinstance(blocks, int) else tuple(blocks)
        self.first = nn.Conv2d(cin, w[0], 1)
        self.down = nn.ModuleList([nn.Sequential(*[Block(d, drop) for _ in range(n)]) for d, n in zip(w, many, strict=True)])
        self.coarser = nn.ModuleList([nn.Conv2d(w[i], w[i + 1], 1) for i in range(2)])
        self.finer = nn.ModuleList([nn.Conv2d(w[i + 1], w[i], 1) for i in range(2)])
        self.up = nn.ModuleList([nn.Sequential(*[Block(d, drop) for _ in range(n)]) for d, n in zip(w[:2], many)])
        self.last = nn.Conv2d(w[0], cout, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x, hidden: bool = False):
        """The answer [B, cout, H, W]; with ``hidden`` also the maps [B, width, H, W] that its last layer reads it off."""
        by = [0] if self.turns == 1 else torch.randint(self.turns, (1,)).tolist() if self.training else range(self.turns)
        y, h = zip(*(self.once(x, k) for k in by))
        y, h = (v[0] if len(v) == 1 else sum(v) / len(v) for v in (y, h))
        return (y, h) if hidden else y

    def once(self, x, k: int):
        """The answer and the maps that it is read off for the globe turned by ``k`` cells, turned back."""
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.half):
            x = x.roll(k, -1) if k else x
            h = self.maps(x.to(memory_format=torch.channels_last) if self.half else x)
            y = self.last(h).float()
        return (y.roll(-k, -1), h.float().roll(-k, -1)) if k else (y, h.float())

    def maps(self, x):
        x = self.first(x)
        skip = []
        for i in range(3):
            x = self.down[i](x)
            if i < 2:
                skip.append(x)
                x = self.coarser[i](nn.functional.avg_pool2d(x, 2))
        for i in (1, 0):
            x = skip[i] + nn.functional.interpolate(self.finer[i](x), scale_factor=2, mode="nearest")
            x = self.up[i](x)
        return nn.functional.gelu(x)


class Several(nn.Module):
    """Networks that are shown the same maps, as one: its answer is the mean of theirs, its hidden maps are theirs side by side. One readout of
    every place's own (``placed``) then weighs against each other what all of them have found, instead of adding to each what it alone has missed."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    @property
    def half(self):
        return self.nets[0].half

    @half.setter
    def half(self, on: bool):
        for n in self.nets:
            n.half = on

    @property
    def turns(self):
        return [n.turns for n in self.nets]

    @turns.setter
    def turns(self, of):
        for n, k in zip(self.nets, [of] * len(self.nets) if isinstance(of, int) else of, strict=True):
            n.turns = k

    def forward(self, x, hidden: bool = False):
        y, h = zip(*(n(x, True) for n in self.nets))
        y = sum(y) / len(y)
        return (y, torch.cat(h, 1)) if hidden else y


def each(blocks, width) -> list:
    """The blocks of every network of a list ``width``: a number is that of all of them, a list has one entry for each."""
    return [blocks] * len(width) if isinstance(blocks, int) else list(blocks)


def network(cin: int, cout: int, width, blocks=1, drop: float = 0.0):
    """A ``UNet`` of the ``width``, or ``Several`` with those of a list, whose ``blocks`` are then those of ``each``."""
    if isinstance(width, int):
        return UNet(cin, cout, width, blocks, drop)
    return Several(UNet(cin, cout, w, b, drop) for w, b in zip(width, each(blocks, width), strict=True))


def widened(state: dict, more: int, at: int = -6) -> dict:
    """The weights ``state`` of a ``UNet`` for ``more`` input channels, put in before the channel ``at``, that it does not look at yet."""
    w = state["first.weight"]
    return {**state, "first.weight": torch.cat([w[:, :at], w.new_zeros(w.shape[0], more, *w.shape[2:]), w[:, at:]], 1)}


def season(doy) -> np.ndarray:
    w = 2 * np.pi * np.asarray(doy, float) / YEAR_DAYS
    return np.stack([np.ones_like(w), np.cos(w), np.sin(w)], 1).astype(np.float32)


def start_channels(state: dict, S: np.ndarray, keep: dict, levels) -> np.ndarray:
    """The channels [T, C, lat, lon] of the states ``state`` = {u, v, t, q, z [T, L, lat, lon], sp [T, lat, lon]}:
    their departure from the climate ``keep[v]["clim"]`` [3, L, lat, lon] of the season ``S`` [T, 3] in units of
    ``sd``, and the full u, v, T, q on FULL (centred by ``full_mean``, in units of ``full_sd``)."""
    lev = [int(x) for x in levels]
    out = []
    for v in ("u", "v", "t", "q", "z", "sp"):
        x = np.asarray(state[v], np.float32)
        x = x if x.ndim == 4 else x[:, None]
        k = keep[v]
        out.append((x - np.tensordot(S, k["clim"], 1)) / k["sd"][None, :, None, None])
        if v in ("u", "v", "t", "q"):
            out.append((x[:, [lev.index(p) for p in FULL]] - k["full_mean"][None, :, None, None]) / k["full_sd"][None, :, None, None])
    return np.concatenate(out, 1).astype(np.float32)


def within(c: torch.Tensor, limit) -> torch.Tensor:
    """The channels ``c`` [B, C, lat, lon] held inside what a network has been shown: at every latitude not farther from zero
    than ``limit`` [C, lat], the farthest that nature went in the years of the fit (None: as they are). A forecast feeds a
    network with what the network has made the day before, and outside of nature's range nothing holds its answers."""
    if limit is None:
        return c
    m = torch.as_tensor(np.asarray(limit, np.float32)).to(c)[None, :, :, None]
    return torch.minimum(torch.maximum(c, -m), m)


def limits(x: np.ndarray) -> np.ndarray:
    """[C, lat]: the largest absolute value of the channels [T, C, lat, lon] at every latitude, on either hemisphere."""
    m = np.zeros(x.shape[1:3], np.float32)
    for i in range(0, len(x), 64):
        m = np.maximum(m, np.abs(x[i:i + 64]).max((0, 3)))
    return np.maximum(m, m[:, ::-1])


def fixed_channels(land, height_km, lat_deg, n_lon: int) -> np.ndarray:
    """Land, height, sin and cos of the latitude [4, lat, lon]."""
    la = np.deg2rad(np.asarray(lat_deg, float))[:, None] * np.ones((1, n_lon))
    return np.stack([np.asarray(land), np.asarray(height_km), np.sin(la), np.cos(la)]).astype(np.float32)


def start_signs() -> np.ndarray:
    """The channels of ``start_channels`` in the mirrored world: the northward wind changes its sign."""
    n = {"u": 13 + len(FULL), "v": 13 + len(FULL), "t": 13 + len(FULL), "q": 13 + len(FULL), "z": 13, "sp": 1}
    return np.concatenate([np.full(c, -1.0 if v == "v" else 1.0) for v, c in n.items()]).astype(np.float32)


def earlier_signs(levels: int = 13) -> np.ndarray:
    """The maps of the six hours before the start, ``EARLIER`` and one that says whether they are known, in the mirrored world."""
    return np.concatenate([*(np.full(1 if v == "sp" else levels, -1.0 if v == "v" else 1.0) for v in EARLIER), [1.0]]).astype(np.float32)


class Mirror:
    """The planet with its hemispheres exchanged obeys the same laws (the same rotation, a mirrored geography, the
    seasons half a year on): maps turned over in latitude, pseudo-scalars (vorticity, the northward wind) with the other
    sign. A network of the state may be asked in both worlds; its two answers, the second one turned back, are two views
    of one day, in the fit (twice the days) and in use (their mean).

    ``sign``, ``order``: of the input channels before the fixed ones (land, height, sin φ, cos φ) and the season (cos,
    sin); ``out``: the signs of the output channels."""

    def __init__(self, sign, out, order=None):
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None, :, None, None]  # noqa: E731
        self.sign, self.out = t(np.concatenate([sign, [1, 1]])), t(out)
        self.order = None if order is None else torch.as_tensor(np.asarray(order))

    def into(self, x):
        n = self.sign.shape[1] - 2
        c = x[:, :n] if self.order is None else x[:, :n][:, self.order]
        return torch.cat([torch.cat([c, x[:, n:n + 2]], 1).flip(-2) * self.sign, x[:, n + 2:n + 4], -x[:, n + 4:]], 1)

    def back(self, y):
        return y.flip(-2) * self.out


def both_views(net, mirror, x, hidden: bool = False):
    """What a network (or ``Several``) says of the maps x [B, C, H, W] in the world as it is and in the mirrored one, the mean of the two
    [B, cout, H, W]. ``hidden``: also the maps [B, F + 1, H · W] that a readout of every place's own reads: those that the last layer
    reads in both views, the second one turned back, and one that is 1."""
    if not hidden:
        return 0.5 * (net(x) + mirror.back(net(mirror.into(x))))
    (a, h), (b, g) = net(x, True), net(mirror.into(x), True)
    return 0.5 * (a + mirror.back(b)), torch.cat([h, g.flip(-2), torch.ones_like(h[:, :1])], 1).flatten(2)


def placed(f, place):
    """What a readout of every place's own adds to the mean [B, R, H · W]: a regression at each place on the maps ``f`` of ``both_views``,
    which finds what the last layer, the same everywhere, has missed there. ``place``: {"weight" [H · W, F + 1, R] in half precision,
    "unit" [F + 1], "gain" [R, N + 1]: what of a row and degree of it is right}."""
    return torch.einsum("bfc,cfr->brc", f / place["unit"][None, :, None], place["weight"].float())


def grid_to_cells(lat, lon, xyz) -> np.ndarray:
    """Bilinear weights [V, lat · lon] from the equiangular grid (degrees, south → north) to the mesh's cells (held
    beyond the first and last row, periodic in longitude)."""
    la, lo = np.rad2deg(np.arcsin(np.clip(xyz[:, 2], -1, 1))), np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360.0
    H, W = len(lat), len(lon)
    fi = np.clip((la - lat[0]) / (lat[1] - lat[0]), 0, H - 1)
    i0 = np.minimum(fi.astype(int), H - 2)
    fj = ((lo - lon[0]) % 360.0) / (lon[1] - lon[0])
    j0 = fj.astype(int) % W
    a, b = fi - i0, fj - np.floor(fj)
    out = np.zeros((len(xyz), H * W))
    rows = np.arange(len(xyz))
    for i, j, w in ((i0, j0, (1 - a) * (1 - b)), (i0, (j0 + 1) % W, (1 - a) * b), (i0 + 1, j0, a * (1 - b)), (i0 + 1, (j0 + 1) % W, a * b)):
        np.add.at(out, (rows, i * W + j), w)
    return out


class DayPanel(nn.Module):
    """``forward(x, doy)`` → (source of the Π rows [B, P, V] and of the vapour [B, L, V], per day; offset of the rows [B, P, V]).

    ``pi``: the Π field whose rows and modes the network's output is laid on. ``file``: what ``day_net.py fit`` keeps.
    ``scale``: a factor on the output; ``by_day``: the factors of the first, second … forecast day (the last one for all
    later days), for a state that is less and less the analysis the network was fitted on. ``top_degree``: only the
    output's degrees up to it go in. ``vapour``: a factor on the vapour's source."""

    def __init__(self, pi, file: str, levels_hpa, scale: float = 1.0, by_day=None, top_degree: int | None = None, vapour: float = 1.0):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False)
        if str(ck["sets"]).strip() != "start":
            raise ValueError(f"the network reads {ck['sets']!r}: only the start state is known in the core")
        self.keep, self.levels = ck["keep"]["start"], [int(x) for x in levels_hpa]
        self.P, self.L, self.dtype = pi.P, len(self.levels), pi.inv.dtype
        self.scale, self.vapour = float(scale), float(vapour)
        self.by_day = None if by_day is None else [float(x) for x in by_day]
        self.day = 0  # forecast days since ``reset``
        self.net = UNet(ck["cin"], ck["cout"], ck["width"], ck["blocks"])
        self.net.load_state_dict(ck["state"])
        self.mirror = Mirror(start_signs(), ck["out_signs"]) if ck.get("mirror") else None
        self.net.eval()
        for q in self.net.parameters():
            q.requires_grad_(False)
        lat, lon = np.asarray(ck["lat"], float), np.asarray(ck["lon"], float)
        self.register_buffer("fixed", torch.tensor(fixed_channels(ck["land"], ck["height"], lat, len(lon)))[None], persistent=False)
        W = grid_to_cells(lat, lon, np.asarray(ck["xyz"], float))
        on = (pi.deg >= 1) & (pi.deg <= (top_degree if top_degree is not None else int(pi.deg.max())))
        back = (pi.fwd.double() * on.double()) @ pi.inv.double()  # [V, V]: only the modes the source was fitted in
        self.register_buffer("to_cells", (torch.tensor(W).T @ back).float(), persistent=False)  # [lat · lon, V]
        area = float(pi.fwd.double().sum(0).square().sum())  # of the sphere, which the modes are normalised with: a map of rms 1 has coefficients of norm √area
        self.register_buffer("unit", torch.cat([torch.as_tensor(ck[k]) for k in ("amp", "bamp", "qamp")]).float() / math.sqrt(area), persistent=False)

    def reset(self):
        self.day = 0

    @torch.no_grad()
    def forward(self, x: dict, doy: torch.Tensor):
        S = season(doy.cpu().numpy())
        ch = start_channels({v: x[v].detach().cpu().numpy() for v in ("u", "v", "t", "q", "z", "sp")}, S, self.keep, self.levels)
        B, _, H, W = ch.shape
        ang = torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, H, W)
        c = torch.cat([torch.tensor(ch), self.fixed.expand(B, -1, -1, -1), ang], 1)
        o = self.net(c)
        if self.mirror is not None:
            o = 0.5 * (o + self.mirror.back(self.net(self.mirror.into(c))))
        o = o.flatten(2)
        f = self.scale if self.by_day is None else self.scale * self.by_day[min(self.day, len(self.by_day) - 1)]
        self.day += 1
        o = (f * (o @ self.to_cells) * self.unit[None, :, None]).to(self.dtype)
        f, b, q = o.split([self.P, self.P, self.L], 1)
        return f, self.vapour * q, b


def end_panel(pi, file: str, levels_hpa, **kw):
    """Panel 1 at the day's end from ``file``: one network (``EndPanel``) or several together (``Panels``)."""
    several = "panels" in torch.load(file, map_location="cpu", weights_only=False)
    return (Panels if several else EndPanel)(pi, file, levels_hpa, **kw)


class Panels(nn.Module):
    """Several networks as one panel 1 at the day's end. ``file``: what ``scripts/topo/day_end.py together`` keeps: "panels", their
    files beside it, "weight" [K, 2P, N + 1], the factor of every network's mean by row and degree, and "sized" [K], whose word on
    the size is asked for. The means add up, ln σ² is the mean of those; ``kw`` as in ``EndPanel``."""

    def __init__(self, pi, file: str, levels_hpa, **kw):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False)
        self.panels = nn.ModuleList(EndPanel(pi, os.path.join(os.path.dirname(file), f), levels_hpa, **kw) for f in ck["panels"])
        for p, g in zip(self.panels, ck["weight"], strict=True):
            p.gain *= torch.as_tensor(g)[:, pi.deg.long()].to(p.gain)
            for k in ("to_modes", "to_grid", "size_to_cells"):  # one copy of what is the same for all
                if torch.equal(getattr(p, k), getattr(self.panels[0], k)):
                    setattr(p, k, getattr(self.panels[0], k))
        self.sized, self.reads_earlier = ck.get("sized", [True] * len(self.panels)), any(p.reads_earlier for p in self.panels)

    @torch.no_grad()
    def forward(self, x: dict, doy: torch.Tensor, arrival: torch.Tensor, last: torch.Tensor):
        mean, size = zip(*(p(x, doy, arrival, last) for p in self.panels))
        own = lambda v: torch.stack([s for s, on in zip(v, self.sized, strict=True) if on])  # noqa: E731
        self.said = own([p.said for p in self.panels]).mean(0)
        return sum(mean), own(size).log().mean(0).exp()


class DayMaps(nn.Module):
    """What a network at the day's end is shown inside the core, as ``ck`` of its fit says: the maps of the state that the day set out from, and the rows
    of what it arrived at and of what the day before needed; and the way of the rows between the mesh [V], the modes [M] and the grid of the maps [H · W]."""

    def __init__(self, pi, ck: dict, levels_hpa):
        super().__init__()
        self.keep, self.levels = ck["keep"]["start"], [int(x) for x in levels_hpa]
        self.P = pi.P if getattr(pi, "annihilation", None) is None else pi.annihilation.P  # with the vapour's rows, if it has them
        lat, lon = np.asarray(ck["lat"], float), np.asarray(ck["lon"], float)
        self.shape = (len(lat), len(lon))
        reg = self._reg
        reg("fixed", fixed_channels(ck["land"], ck["height"], lat, len(lon))[None])
        fwd = pi.fwd.double() * (pi.deg >= 1).double()
        W = torch.tensor(grid_to_cells(lat, lon, np.asarray(ck["xyz"], float)))
        reg("to_modes", W.T @ fwd)  # [H · W, M]
        self.deg = pi.deg.long()
        reg("inv", pi.inv)
        reg("size_to_cells", W.T)
        # [V, H · W]: what the modes hold of a field
        reg("to_grid", fwd @ pi.inv.double() @ torch.as_tensor(np.asarray(ck["cells_to_grid"], np.float64)).T)
        reg("unit", torch.as_tensor(ck["unit"])[None, :, None])
        reg("arrival", torch.as_tensor(np.asarray(ck["keep"]["arrival"]))[None, :, None])
        reg("last", torch.as_tensor(np.asarray(ck["keep"]["last"]))[None, :, None])
        self.limit = ck["keep"].get("limit")

    def _reg(self, name, v):
        self.register_buffer(name, torch.as_tensor(v).float(), persistent=False)

    def shown(self, x: dict, doy: torch.Tensor, arrival: torch.Tensor, last: torch.Tensor, *more):
        """[B, C, H, W]; the last six maps are the fixed ones and the season, and before them ``more``."""
        S = season(doy.cpu().numpy())
        ch = torch.tensor(start_channels({v: x[v].detach().cpu().numpy() for v in ("u", "v", "t", "q", "z", "sp")}, S, self.keep, self.levels))
        B, (H, W) = len(S), self.shape
        ang = torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, H, W)
        c = {"start": ch, **{k: ((v.float() @ self.to_grid) / s).view(B, self.P, H, W) for k, v, s in (("arrival", arrival, self.arrival), ("last", last, self.last))}}
        c = [v if self.limit is None else within(v, self.limit[k]) for k, v in c.items()]
        return torch.cat([*c, *more, self.fixed.expand(B, -1, -1, -1), ang], 1)


class EndPanel(DayMaps):
    """Panel 1 at the day's end: ``forward(x, doy, arrival, last)`` → (mean, size) [B, 2P, V] of what the annihilation leaves of
    the rows at the day's end and of the mean of the day, as functions of the state ``x`` on the grid that the day set out from,
    of the rows ``arrival`` [B, P, V] it arrived at (anomalies from their yearly cycle, the annihilation done) and of what the
    day before needed, ``last`` [B, P, V]. The mean is to be added; the size, in units of the row's rms on the sphere, is the
    precision with which the rest is to be drawn; ``said`` keeps its logarithm on the grid of the maps [B, 2P, H · W].

    ``file``: what ``scripts/topo/day_end.py fit`` and ``predict`` keep: "gain" [2P, N + 1], what of the mean is right for every
    row and degree; "limit" and "range", the inputs (``within``) and the ln σ² [2P, lat, 2] that the days of the fit had at every
    latitude. Without the last two the size of what is created feeds on itself: a large need yesterday asks for a large size today.
    "earlier" {"size": [5 L + 1]}: the network is also shown how the analysis changed in the six hours before the start, in units of these sizes:
    ``x["earlier"]`` [B, 5 L + 2, H, W] (``Forecaster._earlier``), which only a day that sets out from an analysis has.
    ``scale``: a factor on the mean; ``precision``: False, the same size everywhere; ``half``: the network's convolutions in half precision."""

    def __init__(self, pi, file: str, levels_hpa, scale: float = 1.0, precision: bool = True, half: bool = False):
        ck = torch.load(file, map_location="cpu", weights_only=False, mmap=True)  # the readouts of every place (80 MB each) once for all processes
        super().__init__(pi, ck, levels_hpa)
        self.scale, self.precision, self.dtype, self.said = float(scale), bool(precision), pi.inv.dtype, None
        if ck["cout"] != 4 * self.P:
            raise ValueError(f"a network of {ck['cout'] // 4} rows for a field of {self.P}")
        self.net = network(ck["cin"], ck["cout"], ck["width"], ck["blocks"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.net.turns, self.net.half = ck.get("turns", 1), bool(half)
        if half:
            self.net.to(memory_format=torch.channels_last)
        for q in self.net.parameters():
            q.requires_grad_(False)
        self.mirror, self.place = Mirror(ck["sign"], ck["out_signs"]), ck.get("place")
        gain = np.ones((2 * self.P, int(pi.deg.max()) + 1)) if ck.get("gain") is None else np.asarray(ck["gain"])
        self._reg("gain", torch.as_tensor(gain)[:, pi.deg.long()])
        lo, hi = (-np.inf, np.inf) if ck.get("range") is None else np.repeat(np.asarray(ck["range"], np.float32), self.shape[1], 1).transpose(2, 0, 1)
        self._reg("least", lo)
        self._reg("most", hi)
        self.reads_earlier = ck.get("earlier") is not None
        self._reg("earlier", np.append(ck["earlier"]["size"], 1.0)[None, :, None, None] if self.reads_earlier else np.zeros((1, 0, 1, 1)))

    def before(self, x: dict, B: int):
        """The maps of the six hours before the start and the one that says whether they are known, as the network is shown them; all 0 without."""
        if self.reads_earlier and "earlier" in x:
            return x["earlier"].float() / self.earlier
        return self.earlier.new_zeros(B, self.earlier.shape[1], *self.shape)

    @torch.no_grad()
    def forward(self, x: dict, doy: torch.Tensor, arrival: torch.Tensor, last: torch.Tensor):
        c = self.shown(x, doy, arrival, last, self.before(x, len(arrival)))
        if self.place is None:
            o, more = both_views(self.net, self.mirror, c), 0.0
        else:
            o, f = both_views(self.net, self.mirror, c, True)
            more = (placed(f, self.place) @ self.to_modes) * self.place["gain"][:, self.deg]
        m, s = o.flatten(2).split([2 * self.P, 2 * self.P], 1)
        self.said = 0.5 * torch.minimum(torch.maximum(s, self.least), self.most) if self.precision else torch.zeros_like(s)
        size = (self.said @ self.size_to_cells).exp()
        return (self.scale * ((m @ self.to_modes + more) * self.gain @ self.inv) * self.unit).to(self.dtype), size.to(self.dtype)
