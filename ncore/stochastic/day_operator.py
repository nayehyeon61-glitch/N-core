"""The operator of the day: flow matching of the day's force and of the refined field's pairs (design.md §65.32).

감자 (12-24 00:14–01:27): the operator learns p(z | (y|x)): x the coarse state, y the field panel 1 refines it to, z the
combination of that field's topology; and how the combination changes in time.

A day of the core is driven by a force that is constant over it, and what is read off the core stands off nature by an
offset (27 rows each in the mesh's modes; ``response.py``): g. What is a function of the coarse state is panel 1's
(``panel.py``). The rest is drawn, together with the board z′ the refined field will have when the day is over (the depth
of the deepest high and low of the persistent homology in every 5.625° cell, 6 rows):

    (g, z′) ~ p( · | x, z, g₋₁),        then z ← z′, g₋₁ ← g.

So the topology is a variable of the forecast: it starts from the refined analysis, it conditions what the day creates,
and it has a stochastic law of motion of its own, learned from four years of 6-hourly 1.5° analyses. What can be known of the
place of a pair is told by the coarse state of its own hour. With ``refined`` the board therefore comes last: when a member's
evening state is settled, the board of its refined field is inferred from it (``refined.RefinedBoard``), and the flow of the
next day's creation reads it.

The parts are drawn one after the other, each knowing those before it (``STAGES``, ``ORDER``): what is created on the large
scales first, then the board that goes with it, i.e. which highs and lows of the refined field will be there and how deep,
and then the small scales of what is created, given both. So the first choice is a probable one, the board that is
turned next is the conditional panel of that choice, and it steers the finer part of creation.

The flow carries a Gaussian draw to a draw of the data along the trigonometric path x_t = cos(πt/2) x₀ + sin(πt/2) x₁
(Lipman et al. 2023, arXiv:2210.02747; Albergo & Vanden-Eijnden 2023, arXiv:2209.15571). Every part has a time of its
own: at 1 it is given, at 0 nothing is known of it, and one network fitted with all times apart holds every conditional
law (independent times per part: Chen et al. 2024, arXiv:2407.01392). For g the base has the force's own covariance per
degree (``day_noise.py``), so a network that has learned nothing is the Gaussian random force; for z′ it is white. g
lives in the modes, the network on the data's grid. Without a network the operator is that Gaussian force with its
memory, g = ρ(n) g₋₁ + √(1 − ρ²) g₀: what a learned one has to beat.
"""
from __future__ import annotations

import math
import os
import zlib

import numpy as np
import torch
from torch import nn

from ncore.stochastic.matched import MatchedCreation
from ncore.stochastic.panel import UNet, fixed_channels, season, start_channels, within
from ncore.stochastic.radial import Radial
from ncore.stochastic.refined import CoarsePairs, RefinedBoard
from ncore.stochastic.response import projection

TIME = 4  # sin and cos of πt/2 and of πt, as maps, for every part
STAGES = ((1, 12), (13, 999))  # the degrees of the first two parts of what is created; the third part is the board
ORDER = (0, 2, 1)  # in which the parts are drawn (the network knows every order: each part has a time of its own)


class DayFlow(nn.Module):
    """v_θ(g_t, z_t, t | c). ``to_grid`` [M, H·W] and ``to_modes`` [H·W, M]; ``deg`` [M], in rising order; ``row_rms`` [P]:
    the force's rms on the sphere per row. The network sees the parts of the force as maps of their own, in units of it,
    and so is the velocity it gives."""

    def __init__(self, to_grid, to_modes, deg, row_rms, n_board: int, n_cond: int, shape, width: int = 64, blocks: int = 1, drop: float = 0.0):
        super().__init__()
        self.register_buffer("to_grid", torch.as_tensor(to_grid).float(), persistent=False)
        self.register_buffer("to_modes", torch.as_tensor(to_modes).float(), persistent=False)
        self.register_buffer("row_rms", torch.as_tensor(row_rms).float())
        deg = np.asarray(deg)
        if (np.diff(deg) < 0).any():
            raise ValueError("the modes have to be sorted by degree")
        self.register_buffer("on", torch.tensor(deg > 0).float(), persistent=False)
        at = [np.where((deg >= lo) & (deg <= hi))[0] for lo, hi in STAGES]
        self.at = [slice(int(i[0]), int(i[-1]) + 1) if len(i) else slice(0, 0) for i in at]
        self.register_buffer("deg", torch.tensor(deg.astype(np.int64)), persistent=False)
        self.trust = None
        self.parts = len(STAGES) + 1
        self.P, self.K, self.shape = len(row_rms), int(n_board), tuple(shape)
        self.net = UNet(len(STAGES) * self.P + self.K + n_cond + TIME * self.parts, self.P + self.K, width, blocks, drop)

    def follow(self, force, board):
        """Follow the velocities only as far as they have proved right on days that the fit had not seen: a factor (0: the part
        stays the Gaussian draw) per row and degree of the force [P, N + 1] and per row of the board [K]."""
        self.trust = torch.as_tensor(np.asarray(force)).float()[:, self.deg], torch.as_tensor(np.asarray(board)).float()[:, None, None]

    def spread(self, t):
        """The times of the parts [B, parts] as the times of the modes [B, 1, M] and of the board [B]."""
        m = torch.zeros(t.shape[0], 1, self.on.shape[0], dtype=t.dtype)
        for k, s in enumerate(self.at):
            m[..., s] = t[:, k, None, None]
        return m, t[:, -1]

    def forward(self, g, z, t, c):
        """g [B, P, M] (physical), z [B, K, H, W], t [B, parts] (or [B]: one time for all), c [B, C, H, W] → their velocities."""
        B = g.shape[0]
        H, W = self.shape
        t = t[:, None].expand(B, self.parts) if t.dim() == 1 else t
        th = 0.5 * math.pi * t
        tf = torch.cat([th.sin(), th.cos(), (2 * th).sin(), (2 * th).cos()], 1)[:, :, None, None].expand(B, TIME * self.parts, H, W)
        maps = [((g[..., s] @ self.to_grid[s]) / self.row_rms[None, :, None]).view(B, self.P, H, W) for s in self.at]
        o = self.net(torch.cat([*maps, z, c, tf], 1))
        vg, vz = (o[:, :self.P].flatten(2) @ self.to_modes) * self.on * self.row_rms[None, :, None], o[:, self.P:]
        return (vg, vz) if self.trust is None else (vg * self.trust[0], vz * self.trust[1])


def path(x0, x1, t):
    """(x_t, dx_t/dt) of the trigonometric path; t [B], or of a shape that goes with x."""
    th = 0.5 * math.pi * (t.view(-1, *[1] * (x0.dim() - 1)) if t.dim() == 1 else t)
    return th.cos() * x0 + th.sin() * x1, 0.5 * math.pi * (th.cos() * x1 - th.sin() * x0)


@torch.no_grad()
def carry(flow: DayFlow, g, z, c, steps: int = 4, together: bool = False, order=ORDER):
    """The base draws (g, z) along the learned flow (Heun's method, ``steps`` for every part): one part after the other in
    the ``order``, or all of them ``together``. A part that the order leaves out stays as the base drew it, and the others
    know it as they know a part that has been drawn: where the flow has learned nothing the Gaussian is the better draw."""
    order = list(order)
    if not order or len(set(order)) < len(order) or not set(order) <= set(range(flow.parts)):
        raise ValueError(f"an order of parts out of 0 … {flow.parts - 1}, not {order}")
    h, t = 1.0 / steps, torch.ones(g.shape[0], flow.parts)
    t[:, order] = 0.0
    for parts in [order] if together else [[k] for k in order]:
        move = torch.zeros(1, flow.parts)
        move[:, parts] = 1.0
        on, last = flow.spread(move)
        for i in range(steps):
            t[:, parts] = i * h
            a, b = flow(g, z, t, c)
            t[:, parts] = (i + 1) * h
            a1, b1 = flow(g + h * on * a, z + h * last * b, t, c)
            g, z = g + 0.5 * h * on * (a + a1), z + 0.5 * h * last * (b + b1)
    return g, z


class Creation:
    """White draws [B, rows, M] → draws of the Gaussian force: one covariance ``S`` [N + 1, rows, rows] for every degree and,
    with ``tie`` [N + 1, rows, 6 · len(lead)], what of the other rows goes with the drawn rows ``lead`` (the vorticity): with
    their value and their eastward derivative, times 1, sin φ and sin² φ (``annihilation.Blocks``).

    A covariance per degree knows no hemispheres. A cyclone has low pressure and a cold core on both sides of the equator, but
    vorticity of opposite signs, so the balance of mass and wind averages out of S: without the tie the wind and the mass
    that are created have nothing to do with each other, and the core turns what does not fit into gravity waves.

    ``places``: the law of ``places.Places``, a covariance for every place and band of scales in the place of ``S``: how the wind at
    two heights, or the air of a deep layer and the surface pressure below it, err together is not the same in a storm track, over
    a heated continent and in the trade winds, and the heights of 500 hPa hang on it."""

    def __init__(self, S, deg, inv=None, fwd=None, tie=None, lead=(), places=None):
        from ncore.stochastic.response import cholesky
        self.L, deg = cholesky(np.asarray(S)), np.asarray(deg)
        at = [np.where(deg == n)[0] for n in range(int(deg.max()) + 1)]
        self.modes, self.tie, self.lead = [slice(i[0], i[-1] + 1) for i in at], None, [int(k) for k in lead]
        if tie is not None:
            from ncore.stochastic.annihilation import Blocks
            self.tie, self.blocks = torch.as_tensor(np.asarray(tie)).float(), Blocks(inv, fwd, deg)
        self.places = None
        if places:
            from ncore.stochastic.places import Places
            self.places = Places(places, inv, fwd, deg)

    @classmethod
    def of(cls, ck, fwd=None):
        """From what ``day_end.py creation`` or ``day_noise.py`` keeps."""
        inv = np.asarray(ck["inv"], np.float64)
        has = "tie" in ck and ck["tie"] is not None
        places = {k.removeprefix("places_"): ck[k] for k in ck if k.startswith("places_")}
        return cls(ck["S"], ck["deg"], inv, projection(inv) if fwd is None else fwd, ck["tie"] if has else None, ck["lead"] if has else (), places)

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        if self.places is not None:
            g = self.places(h)
        else:
            g = torch.zeros_like(h)
            for n in range(1, len(self.modes)):
                g[..., self.modes[n]] = torch.matmul(self.L[n], h[..., self.modes[n]])
        if self.tie is not None:
            b = self.blocks(g[:, self.lead])
            for n in range(1, len(self.modes)):
                g[..., self.modes[n]] += torch.matmul(self.tie[n], b[..., self.modes[n]])
        return g


class DayOperator(nn.Module):
    """The operator inside the core: ``forward(x, doy)`` → (force, offset) of the day [B, P, V], per day, a draw for every
    member, from the state the day starts from (the offset is None for an operator without one); the board of the
    refined field's pairs moves on to the end of the day. An operator ``at_end`` (a file with "when": "end") gives what is
    created at the day's end and in the mean of the day instead, in units of the size panel 1 gives it, and may read the state
    the day arrived at and what the day before needed too (``arrival``, ``last`` [B, P, V]).

    ``pi``: the Π field that carries the force (``PiField.push``); its random generator and its number of members are the
    operator's. ``file``: what ``scripts/topo/day_operator.py fit`` keeps, or ``day_noise.py`` for the Gaussian force.
    ``begin(board, force, before)`` gives the first day its past: the board of the refined analysis [n, K, H, W] as
    ln(1 + depth), and the force (and offset) of the day before [n · members, p, V] (``Forecaster.pi_warm_start``); a
    forecast without it starts from the season's board and no force. The base draws of the members of an initial state sum
    to zero, so their mean stays the flow's own. ``scale``: a factor on the force's departure from the members' mean,
    ``mean``: one on that mean. ``steps``: of the flow for every part; ``order``: of the parts (those left out stay Gaussian); ``together``: at once.
    ``record``: a list takes the board after every day.

    ``lived``: the share of the creation's variance, one number or [[degree, share], …] with straight lines between them, that
    is made of what already lives in the members (``alive``; none: 0): draws that
    have the right size, scales and balance still do not lie in the directions in which the day's flow lets things grow, what a
    day in the core has left between the members does. ``first``: that of a forecast's first day, whose members set out as one
    state: they are bred on the ``breed`` days before (``Forecaster._lived``). ``along``: the correlation of that share with
    what the member itself differs by already: a real forecast goes on erring a little in the direction in which it is wrong.

    ``inside``: {"after": part of the day, "share": as ``lived``}: the Gaussian draw enters the state after that part of the day,
    and that share of the creation's variance is what the day's flow has made of it by the day's end (``grown_inside``). What a
    real forecast lacks arises all day long and has followed the flow when the day ends; a draw at the end has not, and grows
    more slowly on the next day. The flow matching sets out from what has lived: its conditions tell of the day's end, and half a
    day in the core leaves little of where a draw had put its small scales. (Hamill & Whitaker 2011, MWR 139, 117: additive noise
    that knows nothing of the flow is what keeps an ensemble's spread from growing, and evolving it before it is added helps.)
    "like" in it: the file of a map between the rows of every degree (``scripts/topo/day_inside.py``) which gives what the flow has made
    of the draw the covariances between its rows that the law drew it with, and moves it least of all maps that do.

    ``refined``: the file of the board that every member's state has at the end of its day (``settle``); it takes the place of the
    flow's own part for the board, which is then left out of the ``order``.

    ``level``: the file of factors [rows, N + 1] on the size of what is created, "first" for a forecast's first day and "later" for every day after
    it, or [days, rows, N + 1] for the second, the third …, the last of them for all that follow (``scripts/topo/day_level.py``). Nature's days need so much variance in every row and degree; what panel 1 does not know of it is to be
    created, no more and no less. The law of the draws holds for numbers of size one: the size that panel 1 gives them at every place carries
    some of the small scales' variance over to the largest, and of a state that a forecast has made panel 1 knows less than of an analysis.

    ``radial``: the file of the radial law of the attractor, annihilation that grows with the distance from the middle (``ncore/stochastic/radial.py``).

    ``matched``: the file of the flow that takes a draw of the creation's law to where it belongs on the day (``ncore/stochastic/matched.py``), in the place of
    ``inside``: it has learnt from what real days lacked, and that has arisen all day long. It goes there in ``steps`` steps, 4 if not said."""

    def __init__(self, pi, file: str, levels_hpa, steps: int | None = None, scale: float = 1.0, mean: float = 1.0, board: str | None = None,
                 together: bool = False, order=ORDER, lived: float | list = 0.0, breed: int = 3, along: float = 0.0, reach_km: float = 3000.0, near_km: float = 1000.0,
                 inside: dict | None = None, refined: str | None = None, level: str | None = None, radial: str | None = None, matched: str | None = None):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False)
        self.pi, self.board_dir = [pi], board  # in a list: the Π field is the core's module, not this one's
        self.scale, self.mean, self.together, self.silent, self.order = float(scale), float(mean), bool(together), False, tuple(order)
        self.at_end = ck.get("when") == "end"  # what it draws belongs to the day's end and mean, not to its force and offset
        self.deg = np.asarray(ck["deg"])
        law = getattr(pi, "annihilation", None)
        self.P = pi.P if law is None or not self.at_end else law.P  # with the vapour's rows, if the law has them
        self.rows = np.asarray(ck["S"]).shape[-1]
        if self.rows not in (self.P, 2 * self.P):
            raise ValueError(f"a force of {self.rows} rows for a field of {self.P}")
        inv = np.asarray(ck["inv"], np.float64)
        self.register_buffer("inv", torch.tensor(inv), persistent=False)
        self.register_buffer("fwd", torch.tensor(projection(inv)), persistent=False)
        self.creation = Creation.of(ck, self.fwd)
        self.refined = None if refined is None else RefinedBoard(refined)
        if self.refined is not None:
            if board is not None and self.refined.boards not in (None, board):
                raise ValueError(f"a refined board that has learnt from {self.refined.boards} does not begin with {board}")
            if not self.at_end or self.refined.inv.shape != inv.shape or np.abs(self.refined.inv - inv).max() > 1e-5 * np.abs(inv).max():
                raise ValueError("the refined board reads the state of a day's end in the modes of what is created there")
            self.order = tuple(k for k in self.order if k < len(STAGES))
        self.lived, self.breed, self.along, self.first = None, int(breed), float(along), None
        if radial is not None and not self.at_end:
            raise ValueError("the radial law acts on the state of a day's end")
        self.radial = None if radial is None else Radial(radial, self.deg, inv, projection(inv))
        self.matched = None
        if matched is not None:
            self.matched = MatchedCreation(pi, matched, levels_hpa, steps or 4)
            own = os.path.splitext(os.path.basename(file))[0]
            if inside is not None or np.any(lived) or not self.at_end or self.rows != 2 * self.P or self.matched.creation != own:
                raise ValueError(f"a flow that has learnt to move draws of {self.matched.creation} at the day's end, not those of {own} or what the day has made of them")

        def by_degree(share):
            at = np.array([[0, share]] if np.ndim(share) == 0 else share, float)
            return np.interp(np.arange(self.deg.max() + 1), at[:, 0], at[:, 1])

        self.inside = self.like = None
        if inside is not None:
            self.inside, self.share = float(inside["after"]), torch.tensor(by_degree(inside["share"])).float()
            if inside.get("like") is not None:
                self.like = torch.load(inside["like"], map_location="cpu", weights_only=False)["like"].float()  # [N + 1, rows, rows]
                if self.like.shape != (len(self.share), self.rows, self.rows):
                    raise ValueError(f"a map of {tuple(self.like.shape)} for {self.rows} rows in {len(self.share)} degrees")
        self.level = None
        if level is not None:
            t = torch.load(level, map_location="cpu", weights_only=False)
            t = torch.cat([torch.as_tensor(t[k]).reshape(-1, *t[k].shape[-2:]) for k in ("first", "later")]).to(pi.inv.dtype)
            if t.shape[1:] != (self.rows, int(self.deg.max()) + 1):
                raise ValueError(f"factors {tuple(t.shape[1:])} for {self.rows} rows in {int(self.deg.max()) + 1} degrees")
            self.level = t[..., torch.as_tensor(self.deg)]  # [days, rows, M]
        if np.any(lived):
            n = torch.tensor(self.deg, dtype=torch.float32)
            self.lived = by_degree(lived).tolist()
            gauss = lambda km: torch.exp(-0.5 * n * (n + 1) * (km / 6371.0) ** 2)  # noqa: E731  smoothing by a Gaussian of that width
            self.near, s = gauss(near_km), gauss(reach_km)
            self.smooth = s / (self.inv.float() * s[:, None]).square().sum(0).mean().sqrt()  # of white noise, to a field of size 1
            g = self.creation(torch.randn(256, self.rows, len(self.deg), generator=torch.Generator().manual_seed(0)))
            self.target = torch.stack([g[..., m].square().mean((0, 2)) for m in self.creation.modes], 1)  # [rows, N + 1] per mode
        self._first = (None, None, None)
        self.z = self.z_before = self.g = self.flow = self.record = self.record_hours = self.record_maps = self.record_places = None
        self.sets, self.K = [], 0
        lag = np.zeros((self.rows, int(self.deg.max()) + 1)) if ck.get("lag1") is None else np.repeat(np.atleast_2d(np.asarray(ck["lag1"], float)), self.P, 0)[:self.rows]
        self.lag = torch.tensor(lag, dtype=torch.float32)[:, self.deg][None]  # [1, rows, M], of the Gaussian force
        if ck.get("state") is None:
            return
        self.sets = [s.strip() for s in ck["sets"].split("+")]
        known = {"start", "pairs", "pairs-24", "force"} | ({"arrival", "last", "evening"} if self.at_end else set())
        if set(self.sets) - known:
            raise ValueError(f"the operator reads {sorted(set(self.sets) - known)}: not known in the core")
        self.keep, self.levels = ck["keep"], [int(x) for x in levels_hpa]
        self.K, self.shape = int(ck["K"]), (len(ck["lat"]), len(ck["lon"]))
        self.steps = int(steps or ck["steps"])
        lat, lon = np.asarray(ck["lat"], float), np.asarray(ck["lon"], float)
        self.flow = DayFlow(ck["to_grid"], ck["to_modes"], self.deg, ck["row_rms"], self.K, ck["n_c"], self.shape, ck["width"], ck["blocks"])
        self.flow.load_state_dict(ck["state"], strict=False)
        if ck.get("trust") is not None:
            self.flow.follow(**ck["trust"])
        self.flow.eval()
        for q in self.flow.parameters():
            q.requires_grad_(False)
        if "evening" in self.sets:
            k = self.keep["evening"]
            self.evening = CoarsePairs(lat, lon, k["lat"], k["lon"], k["unit"])
        self.register_buffer("fixed", torch.tensor(fixed_channels(ck["land"], ck["height"], lat, len(lon)))[None], persistent=False)
        self.zsd, self.zclim = torch.as_tensor(np.asarray(ck["zsd"])).float()[None, :, None, None], np.asarray(ck["zclim"], np.float32)
        self.rms = torch.as_tensor(np.asarray(ck["row_rms"])).float()[None, :, None]

    @property
    def members(self) -> int:
        return int(self.pi[0].members)

    def begin(self, board: torch.Tensor | None, force: torch.Tensor | None, before: torch.Tensor | None = None):
        self._first = (board, force, board if before is None else before)

    def reset(self):
        """A new forecast: its first day has the past that ``begin`` gave."""
        z, g, before = self._first
        self.z, self.z_before = (None if b is None else torch.as_tensor(b).float().repeat_interleave(self.members, 0) for b in (z, before))
        self.g = None if g is None else (torch.as_tensor(g).double() @ self.fwd).float()

    def _centred(self, x):
        """Draws whose sum over the members of an initial state is zero, each with the variance it had."""
        M, B = self.members, x.shape[0]
        if M == 1 or B % M:
            return x
        y = x.view(B // M, M, *x.shape[1:])
        return ((y - y.mean(1, keepdim=True)) * math.sqrt(M / (M - 1))).view_as(x)

    def _base(self, B: int, grown=None):
        g = self.creation(self._centred(torch.randn(B, self.rows, len(self.deg), generator=self.pi[0].generator)))
        return self.alive(g, grown) if self.lived is not None and grown is not None and self.members > 1 and B % self.members == 0 else g

    def grown_inside(self, w, d):
        """The creation ``w`` [B, rows, V] with its ``share`` made of ``d``, what the day's flow has made of its rows of the state
        since they entered it. The flow changes their size too; what is created keeps the size it was drawn with: every row and
        degree the variance ``w`` has there (over the batch and the neighbouring degrees). With ``like`` what lies together in it does
        so as in what was drawn: temperatures and a surface pressure of the right sizes still give half as much again of the
        height of 500 hPa when the flow has lined them up."""
        w, d = ((v.double() @ self.fwd).float() for v in (w, d))
        deg, size = torch.as_tensor(self.deg), self._power(w)
        if self.like is not None:
            for n in range(1, len(self.like)):
                d[..., deg == n] = self.like[n] @ d[..., deg == n]
        r = w * (1 - self.share).sqrt()[deg] + d * (self.share * size / self._power(d)).sqrt()[:, deg]
        r = r * (size / self._power(r)).sqrt()[:, deg] * (deg > 0)
        return self._on_mesh(r)

    def _power(self, v):
        """[rows, N + 1]: the variance of ``v`` [B, rows, M] in every degree (over the batch and the neighbouring degrees)."""
        deg = torch.as_tensor(self.deg)
        q = torch.zeros(v.shape[1], int(deg.max()) + 1).index_add_(1, deg, (v * (deg > 0)).square().sum(0))
        return torch.nn.functional.avg_pool1d(torch.nn.functional.pad(q[None], (2, 2), mode="replicate"), 5, 1)[0].clamp_min(1e-30)

    def _aside(self, k: int = 0):
        """A generator that sets out from where the force's stands and does not move it: whatever the board draws, the force's
        draws are those of the same world without an operator, and two such worlds can be compared pair by pair."""
        return torch.Generator().manual_seed(zlib.crc32(self.pi[0].generator.get_state().numpy().tobytes(), k))

    def _on_mesh(self, g):
        return (g.double() @ self.inv).to(self.pi[0].inv.dtype)

    def alive(self, g, grown):
        """The creation ``g`` [B, rows, M] with a share ``lived`` of its variance taken from what a day in the core has left
        between the members, ``grown`` [B, rows, V], their departures from their mean in units of the size of what is created.
        What is taken is their shape: the departures are first brought to one size everywhere (all rows and members
        together, over ``near_km``), so that the size of what is created stays panel 1's. Every member then gets a mixture of
        them with weights that vary over ``reach_km`` (Hou, Toth & Zhu 2006 mix whole fields). One factor per degree, the
        median over the rows, brings the mixture to its share, so that what belongs together in it stays together; no row
        gets more than the creation's size, and the fresh draw fills up what is missing to it."""
        M, (B, R, _) = self.members, g.shape
        d = grown.float().view(B // M, M, R, -1)
        if not float(d.abs().max()) > 0:
            return g
        e = ((d.square().mean((1, 2)) @ self.fwd.float()) * self.near) @ self.inv.float()  # [n0, V]
        d = d / torch.maximum(e, 0.05 * e.mean(-1, keepdim=True)).sqrt()[:, None, None]
        a = (torch.randn(B // M, M, M, len(self.deg), generator=self.pi[0].generator) * self.smooth) @ self.inv.float()
        a = (a - a.mean(1, keepdim=True)) * math.sqrt(M / (M - 1))
        a = math.sqrt(1 - self.along**2) * a + self.along * math.sqrt(M) * torch.eye(M)[None, :, :, None]
        c = (torch.einsum("bijv,bjrv->birv", a, d).reshape(B, R, -1) / math.sqrt(M - 1)) @ self.fwd.float()
        for n, m in enumerate(self.creation.modes):
            want = self.target[:, n]
            if n == 0 or not bool((want > 0).any()):
                c[..., m] = 0
                continue
            ratio = want / c[..., m].square().mean(-1).view(B // M, M, R).mean(1).clamp_min(1e-30)  # [n0, rows]
            k = torch.minimum(self.lived[n] * ratio[:, want > 0].median(1, keepdim=True).values, ratio)
            c[..., m] *= k.sqrt().repeat_interleave(M, 0)[..., None]
            g[..., m] = c[..., m] + g[..., m] * (1 - k / ratio.clamp_min(1e-30)).sqrt().repeat_interleave(M, 0)[..., None]
        return g

    def _goes_on(self, before, z):
        self.z_before, self.z = before, z
        if self.record is not None:
            self.record.append(z[:, : self.refined.K if self.refined is not None else None].half().numpy())

    @property
    def by_hours(self) -> bool:
        """The refined board goes on in steps of six hours: ``settle`` wants all states of the day, not the last alone."""
        return self.refined is not None and self.refined.step < 24

    def settle(self, hours, doy):
        """Every member's day is settled: ``hours``, the rows [B, P, V] of its states 6, 12, 18 and 24 hours after the start (or the last alone),
        departures from their yearly cycles. With a ``refined`` board, that of the refined field of its end takes the place of the day before's;
        one in steps of six hours gets there from hour to hour, and ``record_hours`` keeps them all; ``record_places`` where in their cells the pairs lie (254 to
        a cell), ``record_maps`` what the states are like (``RefinedBoard.plain``): what a refined field is drawn from (``downscale.py``)."""
        if self.refined is None:
            return
        S, z, passed = season(doy.cpu().numpy()), self.z, []
        modes = lambda x: (x.double() @ self.fwd).float()  # noqa: E731
        if not self.by_hours:
            z = self.refined(modes(hours[-1]), z, S, self._aside(1), self._centred)
        else:
            for h, x in enumerate(hours):
                z = self.refined(modes(x), z, S, self._aside(1 + h), self._centred, h)
                passed.append(z)
        self._goes_on(self.z, z)
        if self.record_hours is not None and passed:
            K = self.refined.K
            self.record_hours.append(torch.stack(passed, 1)[:, :, :K].half().numpy())
            if self.record_places is not None and self.refined.placed:
                self.record_places.append((254 * torch.stack(passed, 1)[:, :, K : 3 * K]).round().to(torch.int8).numpy())
            if self.record_maps is not None:
                self.record_maps.append(torch.stack([self.refined.plain(modes(x)) for x in hours], 1).half().numpy())

    def _conditions(self, x, S, z, before, rows):
        B, (H, W), c, limit = len(S), self.shape, [], self.keep.get("limit") or {}
        on_grid = lambda v: (v.double() @ self.fwd).float() @ self.flow.to_grid  # noqa: E731
        for name in self.sets:
            if name == "start":
                c.append(torch.tensor(start_channels({v: x[v].detach().cpu().numpy() for v in ("u", "v", "t", "q", "z", "sp")}, S, self.keep[name], self.levels)))
            elif name in ("pairs", "pairs-24"):
                k = self.keep[name]
                b = z if name == "pairs" else before
                c.append((b - torch.as_tensor(k["mean"])[None, :, None, None]) / torch.as_tensor(k["sd"])[None, :, None, None])
            elif name == "evening":  # the pairs that the state the day arrived at has, read as a smooth field
                k = self.keep[name]
                b = (on_grid(rows["arrival"][:, k["rows"]]) * torch.as_tensor(k["scale"])[None, :, None]).view(B, -1, H, W)
                c.append((self.evening(b) - torch.as_tensor(k["mean"])[None, :, None, None]) / torch.as_tensor(k["sd"])[None, :, None, None])
            elif name in rows:  # rows of the Π field on the mesh: where the day arrived, what the day before needed
                c.append((on_grid(rows[name]) / torch.as_tensor(self.keep[name])[None, :, None]).view(B, -1, H, W))
            if name in limit:
                c[-1] = within(c[-1], limit[name])
        c += [self.fixed.expand(B, -1, -1, -1), torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, H, W)]
        if "force" in self.sets:
            g1 = torch.zeros(B, self.rows, len(self.deg)) if self.g is None else self.g
            c.append(((g1 @ self.flow.to_grid) / self.rms).view(B, self.rows, H, W))
        return torch.cat([q.float() for q in c], 1)

    def departures(self, x: torch.Tensor) -> torch.Tensor:
        """What every member [B, …] has beside the mean of the members of its initial state."""
        y = x.view(-1, self.members, *x.shape[1:])
        return (y - y.mean(1, keepdim=True)).view_as(x)

    @torch.no_grad()
    def forward(self, x: dict, doy: torch.Tensor, arrival: torch.Tensor | None = None, last: torch.Tensor | None = None, grown: torch.Tensor | None = None, live=None):
        """``live(u)``: what the day makes of the Gaussian draw u [B, rows, V], in the same units, for an operator with ``inside``.
        Given then is what the flow matching has moved it by from there (zero without one)."""
        S = season(doy.cpu().numpy())
        B = len(S)
        g = self._base(B, grown)
        if self.g is not None:  # the Gaussian force remembers the day before; what the flow draws knows of it from its conditions
            lag = self.lag
            if self.flow is not None:
                lag = lag * self.flow.spread(torch.tensor([[float(k not in self.order) for k in range(self.flow.parts)]]))[0]
            g = lag * self.g + (1 - lag**2).sqrt() * g
        drawn = g
        if live is not None:
            v = (live(self._on_mesh(g)).double() @ self.fwd).float()
            g = v * (self._power(g) / self._power(v)).sqrt()[:, self.deg] * torch.as_tensor(self.deg > 0)
        base = g
        if self.flow is not None:
            clim = torch.tensor(np.tensordot(S, self.zclim, 1))  # the board the season has at the END of such a day
            z, before = clim if self.z is None else self.z[:, : self.K], None if self.z_before is None else self.z_before[:, : self.K]
            z0 = self._centred(torch.randn(B, self.K, *self.shape, generator=self._aside()))
            g, z1 = carry(self.flow, g, z0, self._conditions(x, S, z, z if before is None else before, {"arrival": arrival, "last": last}), self.steps, self.together, self.order)
            if self.refined is None:
                self._goes_on(z, (z1 * self.zsd + clim).clamp_min(0))
        self.g = drawn if self.flow is None else g
        M = self.members
        if (self.scale, self.mean) != (1.0, 1.0) and B % M == 0:
            m = g.view(B // M, M, *g.shape[1:]).mean(1, keepdim=True)
            g = (self.mean * m + self.scale * (g.view(B // M, M, *g.shape[1:]) - m)).view_as(g)
        g = self._on_mesh(g if live is None else g - base)
        return g[:, :self.P], g[:, self.P:] if self.rows > self.P else None
