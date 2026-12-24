"""The topology of a refined field, seen from the cells of the coarse grid, and as a variable of the forecast (design.md §65.31, §65.37).

``Board``: the persistent highs and lows of fields on a 1.5° grid, per 5.625° cell and row. ``Finer``: a coarse field as the
smooth field on the finer grid that it is the sampling of. ``CoarsePairs`` puts the two together: the pairs that the coarse
state itself already has once it is read as a smooth field, with their depths and basins. They are what the board of the truly
refined field is to be inferred from: how deep a high is depends on the saddle on the way to the next higher one, which can
lie far outside of what a convolution of the coarse fields sees.

``RefinedBoard``: the board as a member of the ensemble carries it (감자 12-24 01:22–01:27: p(z | (y|x)): x the coarse state, y the field it
is refined to, z the combination of that field's topology; and how the combination changes in time). At the end of every day the member's state
x is settled: the core, the annihilation, panel 1's probability and what has been created. Only then the board of its refined field is inferred
from it, with the board of the day before,

    z = m(x, z₋₁) + σ(x, z₋₁) ⊙ ẑ,        ẑ drawn by flow matching given x, z₋₁, m and σ;

the networks are told x and the pairs that x has itself as a smooth field: the topology before the refinement tells that after it.

First the mean and the size, by a network that is asked for nothing else: what can be known of the place of a pair is little, and a flow that has
to learn the shape of the board too finds only part of it. Then the operator, for the shape and for what belongs together. It is learned from
true states and true boards of the same hour, so nothing in it depends on a forecast's error, and what a forecast knows of the refined topology
fades with what it knows of the coarse state.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ncore.manifold.persistence import MergeForest, grid_edges
from ncore.stochastic.bridge import Bridge, Couples, Word
from ncore.stochastic.chain import LEAST, Chain, cells
from ncore.stochastic.panel import UNet, fixed_channels, within

LEVELS = (250, 500, 850)
ROWS = tuple(f"{v}{p}" for v in ("vo", "t") for p in LEVELS)
KEPT = ("high", "low", "owner", "east", "north", "variance")
EARTH = 6.371e6
MOVES = (0.55, 0.8, 0.9)  # the share of its level's wind that a pair moves with (design.md §65.42)


class Board:
    """The fields of a batch of times [F, R, lat, lon] → what every coarse cell shows of their pairs and moments, [F, R, 6
    (``KEPT``), H, W]. ``sd`` [R, lat]: the unit of every row at every latitude. ``moments`` False: only the pairs' three.

    The strongest high and the strongest low of a field, the oldest components, never die. Without ``season`` they have no depth, and the
    board lacks the strongest vortex of the globe; with it they end at the season's value, 0 (the fields are departures; design.md §65.51)."""

    def __init__(self, lat, lon, clat, clon, sd, moments: bool = True, season: bool = False):
        self.shape, self.C, self.moments, self.season = (len(clat), len(clon)), len(clat) * len(clon), moments, season
        self.forest = MergeForest(grid_edges(len(lat), len(lon)), len(lat) * len(lon))
        c, dx, dy, w = cells(lat, lon, clat, clon)
        t = lambda x: torch.as_tensor(np.ascontiguousarray(x))  # noqa: E731
        self.c, self.dx, self.dy, self.w = t(c), t(dx).float(), t(dy).float(), t(w).float()
        self.sd = t(np.repeat(np.asarray(sd)[:, :, None], len(lon), 2).reshape(len(sd), -1)).float()  # [R, V]
        self.mass = torch.zeros(self.C).index_add_(0, self.c, self.w)

    def __call__(self, x, places: bool = False):
        """With ``places`` also where in its cell the deepest high and the deepest low lies, to the north and to the east of the centre in cells:
        [F, R, 2, 2, H, W], 0 where there is none (``chain.Chain``)."""
        F, R = x.shape[:2]
        f = torch.as_tensor(x).reshape(F, R, -1) / self.sd[None]
        V = f.shape[-1]
        g = f.reshape(F * R, V)
        out = torch.zeros(F * R, len(KEPT) if self.moments else 3, self.C)
        owner, where = [], torch.zeros(F * R, 2, 2, self.C)
        for k, sign in enumerate((-1.0, 1.0)):  # highs are the lows of −f
            t = self.forest.lows(sign * g)
            d = t.death - t.birth
            oldest = ~torch.isfinite(d)  # it never dies
            d = torch.where(oldest, torch.zeros_like(d), d)
            owner.append(d[t.node].view(F * R, V).float())  # the depth of the pair whose basin a point lies in; what surrounds them all is nobody's
            if self.season:
                d = torch.where(oldest, (-t.birth).clamp(min=0), d)
            v = t.vertex
            slot = t.field * self.C + self.c[v]
            best = torch.zeros(F * R * self.C).scatter_reduce(0, slot, d.float(), "amax")
            out[:, k] = best.view(F * R, self.C)
            if places:
                n = torch.nonzero((d > 0) & (d.float() == best[slot]))[:, 0]
                at = torch.zeros(F * R * self.C, 2)
                at[slot[n]] = 0.5 * torch.stack([self.dy[v[n]], self.dx[v[n]]], 1)
                where[:, k] = at.view(F * R, self.C, 2).transpose(1, 2)
        own = torch.where(owner[0] >= owner[1], owner[0], -owner[1])
        mean = lambda y: torch.zeros(F * R, self.C).index_add_(1, self.c, y * self.w) / self.mass  # noqa: E731
        out[:, 2] = mean(own)
        if self.moments:
            m = mean(g)
            r = g - m[:, self.c]
            out[:, 3], out[:, 4], out[:, 5] = mean(r * self.dx), mean(r * self.dy), mean(r * r)
        out = out.view(F, R, -1, *self.shape)
        return (out, where.view(F, R, 2, 2, *self.shape)) if places else out


def _circle(at, n: int):
    """[len(at), n]: trigonometric interpolation from ``n`` equally spaced points of a circle to the places ``at``, in units of their
    spacing from the first."""
    x = torch.as_tensor(at, dtype=torch.float64)[:, None] - torch.arange(n, dtype=torch.float64)[None]
    k = torch.arange(1, (n + 1) // 2, dtype=torch.float64)
    w = 1 + 2 * torch.cos(2 * math.pi * x[..., None] * k / n).sum(-1)
    return ((w + torch.cos(math.pi * x)) if n % 2 == 0 else w).float() / n


class Finer:
    """Scalar fields […, H, W] on the centres of the cells of a regular latitude–longitude grid → […, h, w] on a finer one, by
    trigonometric interpolation along the circles of latitude and along the great circles that go on over the poles."""

    def __init__(self, clat, clon, lat, lon):
        H, W = len(clat), len(clon)
        self.east = _circle((np.asarray(lon) - clon[0]) / (clon[1] - clon[0]), W)  # [w, W]
        north = _circle((np.asarray(lat) - clat[0]) / (clat[1] - clat[0]), 2 * H)
        self.here, self.beyond = north[:, :H], north[:, H:].flip(1)  # the second half of a great circle lies on the other side
        self.poles = np.where(np.abs(np.asarray(lat)) > 90 - 1e-6)[0].tolist()

    def __call__(self, f):
        f = f.float()
        y = self.here @ (f @ self.east.T) + self.beyond @ (f.roll(f.shape[-1] // 2, -1) @ self.east.T)
        for j in self.poles:  # one point, one value: or rounding would choose the longitude at which a high of the pole lies
            y[..., j, :] = y[..., j, :].mean(-1, keepdim=True)
        return y


class CoarsePairs:
    """Anomalies of the board's rows on the coarse grid [B, 6, H, W] (1e-5/s, K) → the highs, lows and basins of the smooth field
    they are the sampling of: [B, 18, H, W], the depths as ± ln(1 + |d|). ``unit`` [6, lat]: the board's."""

    def __init__(self, clat, clon, lat, lon, unit):
        self.finer = Finer(clat, clon, lat, lon)
        self.board = Board(np.asarray(lat, float), np.asarray(lon, float), np.asarray(clat, float), np.asarray(clon, float), unit, moments=False)

    def __call__(self, x):
        y = self.board(self.finer(x)).flatten(1, 2)
        return y.sign() * y.abs().log1p()


class Carrier:
    """Boards taken along by the wind (design.md §65.42): what a cell shows after ``hours`` is what was where its air comes from. What of a board is
    not that has been born, has died or has changed.

    The pairs of a level move with a share of its wind (``MOVES``, measured): those of 850 hPa nearly with it, those of the jet's level with half
    of it, because a storm goes as a whole at the speed of the air in its middle. The wind is the rotational one, from the vorticity at ``LEVELS``
    in the modes whose maps are ``to_grid`` [M, H · W], of the degrees ``deg``."""

    def __init__(self, lat, lon, deg, to_grid, share=MOVES, hours: float = 6.0, reach: int = 8):
        deg, self.shape, self.reach = np.asarray(deg, float), (len(lat), len(lon)), reach
        lap = np.where(deg > 0, -(EARTH**2) / np.maximum(deg * (deg + 1), 1), 0.0)
        self.psi = torch.as_tensor(lap[:, None] * np.asarray(to_grid, float)).float()
        H, W = self.shape
        self.cos = torch.as_tensor(np.cos(np.deg2rad(np.asarray(lat, float)))).float()[:, None]
        self.kx, self.ky = torch.arange(W // 2 + 1).float() * (torch.arange(W // 2 + 1) < W // 2), torch.arange(H + 1).float() * (torch.arange(H + 1) < H)
        s = torch.as_tensor(share).float()[:, None, None] * hours * 3600 / EARTH
        self.by = (s / (2 * math.pi / W), s / (math.pi / H))  # cells to the east and to the north per m/s

    def wind(self, zeta):
        """[B, 6, H, W]: u, v at 250, 500, 850 hPa (m/s) of the vorticity zeta [B, 3, M] (1/s)."""
        H, W = self.shape
        psi = (zeta.float() @ self.psi).view(-1, H, W)
        v = torch.fft.irfft(torch.fft.rfft(psi) * 1j * self.kx, W) / (EARTH * self.cos)
        circle = torch.cat([psi, psi.flip(-2).roll(W // 2, -1)], -2)  # a meridian goes on over the pole on the other side
        u = -torch.fft.irfft(torch.fft.rfft(circle, dim=-2) * 1j * self.ky[:, None], 2 * H, -2)[:, :H] / EARTH
        return torch.stack([u, v], 1).view(-1, 6, H, W)

    def __call__(self, z, wind):
        """z [B, 12, H, W] (the kinds of ``ROWS``, highs and lows) as it is once the wind [B, 6, H, W] has moved it."""
        (H, W), B, r = self.shape, len(z), self.reach + 1
        dx = (-wind[:, 0::2] * self.by[0] / self.cos).clamp(-self.reach, self.reach)
        dy = -wind[:, 1::2] * self.by[1]
        x = (torch.arange(W).float() + dx + r) * 2 / (W + 2 * r - 1) - 1
        y = (torch.arange(H).float()[:, None] + dy).clamp(0, H - 1) * 2 / (H - 1) - 1
        k = z.view(B, 2, 3, 2, H, W).transpose(1, 2).reshape(3 * B, 4, H, W)  # all kinds of a level go the same way
        k = torch.cat([k[..., -r:], k, k[..., :r]], -1)
        k = nn.functional.grid_sample(k, torch.stack([x, y], -1).view(3 * B, H, W, 2), align_corners=True, padding_mode="border")
        return k.view(B, 3, 2, 2, H, W).transpose(1, 2).reshape(B, 12, H, W)


def path(x0, x1, t):
    """(x_t, dx_t/dt) of the trigonometric path from the noise x₀ to the data x₁; t [B]."""
    th = 0.5 * math.pi * t.view(-1, *[1] * (x0.dim() - 1))
    return th.cos() * x0 + th.sin() * x1, 0.5 * math.pi * (th.cos() * x1 - th.sin() * x0)


def sown(seeds, e):
    """White noise e [B, K, H, W] in which the pairs are bound to each other, those that share a cell and those that lie beside each other:
    ``seeds`` [W // 2 + 1, K H, K H], a factor of the covariance of all kinds and latitudes for every zonal wavenumber."""
    y = torch.einsum("mij,bjm->bim", seeds, torch.fft.rfft(e, norm="ortho").flatten(1, 2))
    return torch.fft.irfft(y, n=e.shape[-1], norm="ortho").reshape(e.shape)


def graded(z, drawn, nature):
    """The boards z [B, K, H, W] of the flow on nature's scale of depths. ``drawn``, ``nature`` [K, H, Q]: the quantiles, at every latitude, of what the
    flow draws and of the boards of the analyses. A flow is smooth and its tails have no end, but many a cell has no pair at all (0) and
    none is deeper than the deepest; what is only cut at 0 is too much on the whole, and a board that goes on from the one before heaps this up."""
    (B, K, H, W), x, y = z.shape, drawn.flatten(0, 1), nature.flatten(0, 1)
    v = z.permute(1, 2, 0, 3).reshape(K * H, B * W)
    k = torch.searchsorted(x, v).clamp(1, x.shape[1] - 1)
    (x0, x1), (y0, y1) = ((q.gather(1, k - 1), q.gather(1, k)) for q in (x, y))
    return (y0 + (y1 - y0) * ((v - x0) / (x1 - x0).clamp_min(1e-9)).clamp(0, 1)).view(K, H, B, W).permute(2, 0, 1, 3)


class Kept:
    """Exclusion and conservation of the pairs (design.md §65.44): the boards of a flow with a combination in space and time that is nature's.

    A flow knows where a pair is likely, but its boards are smooth and every cell of them is drawn for itself: a deep pair gets another one of its kind
    beside it, and that of six hours ago is gone without one having come up near by. In nature a pair takes the room around it (of two peaks beside each
    other the higher one takes the lower one in), and six hours later it is still one pair, here or in the next cell. So the drawn depth is read as
    a rank among all that the flow draws at the latitude (``depths``, as in ``graded``), and this rank is moved from its distribution in the draws to
    nature's, both given

        the deepest pair of the kind in the eight cells around now,  whether there is a deep one two cells to the west or east,
        what the wind has brought here and to the eight cells around of the board six hours ago,  whether one was near the cell then.

    Within such a class the order stays what the flow makes it: what it knows of the place is kept. The cells take turns (``EIGHT`` lattices of which no two cells
    see each other), and every turn has quantiles of its own, because the turns before have changed the draws.

    A class of which few cells were seen knows its largest draws badly, and new draws come out a little too deep; ``last`` puts the ranks of a latitude back to
    what ranks are.

    ``deep`` [K, H]: from which depth on a pair is deep; ``levels`` [Q]: those of ``depths`` [2, K, H, Q] and of ``last`` [K, H, Q]; ``at`` [P]: the levels of
    ``nature`` [classes, P] and ``turns`` [turns, classes, P]."""

    NOW, HERE, NEAR = (0.5, 1.0, 1.5), (0.4, 0.9), 0.75  # in units of a deep pair
    AT = np.unique(np.concatenate([np.linspace(0, 0.9, 31), np.linspace(0.9, 0.98, 17), np.linspace(0.98, 1, 9)]).round(6))
    ENOUGH = 50  # cells of a class in a turn
    EIGHT = [(r, c) for r in range(2) for c in range(4)]
    BELTS = (11.25, 28.125, 45.0, 61.875)

    def __init__(self, lat, deep, levels, depths, at=AT, nature=None, turns=(), last=None):
        t = lambda v: torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
        self.deep, self.levels, self.at, (self.drawn, self.true) = t(deep)[None, :, :, None], t(levels), t(at), t(depths)
        self.nature, self.turns, self.last = None if nature is None else t(nature), [t(v) for v in turns], None if last is None else t(last)
        K = len(self.drawn)
        belt = torch.as_tensor(np.digitize(np.abs(np.asarray(lat, float)), self.BELTS))
        self.group = (self.kinds(lat, K) * (len(self.BELTS) + 1) + belt)[None, :, :, None]  # [1, K, H, 1]
        self.before = (len(self.HERE) + 1) * 4
        self.now = (len(self.NOW) + 1) * 2
        self.classes = K * (len(self.BELTS) + 1) * self.before * self.now

    @staticmethod
    def kinds(lat, K):
        """[K, H]: the kind of a row's pairs: a cyclone is a high of the vorticity in the north and a low in the south."""
        k = torch.arange(K)[:, None].repeat(1, len(lat))
        k[: K // 2, np.asarray(lat, float) < 0] ^= 1
        return k

    @staticmethod
    def _read(q, levels, v, back=False):
        """v [B, K, h, w] through the quantiles q [K, h, Q] at the ``levels``: depth → rank, or ``back``"""
        (B, K, h, w), Q = v.shape, q.shape[-1]
        s, y = v.permute(1, 2, 0, 3).reshape(K * h, B * w).contiguous(), q.reshape(K * h, Q).contiguous()
        if back:
            k = torch.searchsorted(levels, s).clamp(1, Q - 1)
            (a, b), (x0, x1) = (y.gather(1, k - 1), y.gather(1, k)), (levels[k - 1], levels[k])
        else:
            k = torch.searchsorted(y, s).clamp(1, Q - 1)
            (x0, x1), (a, b) = (y.gather(1, k - 1), y.gather(1, k)), (levels[k - 1], levels[k])
        return (a + (b - a) * ((s - x0) / (x1 - x0).clamp_min(1e-9)).clamp(0, 1)).view(K, h, B, w).permute(2, 0, 1, 3)

    def rank(self, z, nature=False):
        return self._read(self.true if nature else self.drawn, self.levels, z)

    @staticmethod
    def _around(z):
        """The largest value of the eight cells around each [B, K, H, W]; nothing beyond the poles."""
        p = nn.functional.pad(torch.cat([z[..., -1:], z, z[..., :1]], -1), (0, 0, 1, 1), value=-1.0)
        row = torch.maximum(p[..., :-2], p[..., 2:])  # the two sides of a cell in its own row
        all3 = torch.maximum(row, p[..., 1:-1])
        return torch.maximum(row[..., 1:-1, :], torch.maximum(all3[..., :-2, :], all3[..., 2:, :]))

    def was(self, before, moved):
        """[B, K, H, W]: the class of what was there: of the board ``before`` (as it was six hours ago) and as the wind has ``moved`` it."""
        old, new = before / self.deep, moved / self.deep
        here = sum((new >= v).long() for v in self.HERE)
        near = (self._around(new) >= self.NEAR).long()
        return (here * 2 + near) * 2 + (torch.maximum(self._around(old), old) >= 1).long()

    def given(self, z, was, r, c):
        """The class of every cell of the lattice (r, c) of the boards z: its kind and latitude, what ``was`` there (one of ``before`` classes), what lies around it now."""
        H, W = z.shape[-2:]
        p = nn.functional.pad(torch.cat([z[..., -2:], z, z[..., :2]], -1), (0, 0, 1, 1), value=-1.0)
        cell = lambda dy, dx: p[..., 1 + r + dy: r + dy + H: 2, 2 + c + dx: c + dx + W: 4]  # noqa: E731
        near = cell(-1, -1)
        for dy, dx in ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            near = torch.maximum(near, cell(dy, dx))
        deep = self.deep[:, :, r::2]
        now = sum((near >= v * deep).long() for v in self.NOW) * 2 + (torch.maximum(cell(0, -2), cell(0, 2)) >= deep).long()
        return (self.group[:, :, r::2] * self.before + was[..., r::2, c::4]) * self.now + now

    def through(self, u, k, a, b):
        """The ranks u of the classes k from the quantiles a to b [classes, P]."""
        P, s = len(self.at), u.double() + 2.0 * k
        t = (a.double() + 2.0 * torch.arange(len(a))[:, None]).flatten()
        n = torch.searchsorted(t, s)
        n = torch.minimum(torch.maximum(n, k * P + 1), k * P + P - 1)
        x0, x1, y0, y1 = (v.flatten()[m] for v, m in ((a, n - 1), (a, n), (b, n - 1), (b, n)))
        return (y0 + (y1 - y0) * ((u - x0) / (x1 - x0).clamp_min(1e-9)).clamp(0, 1)).clamp(0, 1)

    def quantiles(self, k, u, classes: int | None = None):
        """([classes, P], how many there are): those of the ranks u in every class k at the levels ``at``; what lies beyond the least and the greatest that
        was seen of a class goes on to 0 and 1, or of a small class every new extreme would become nature's deepest."""
        k, u = k.flatten(), u.flatten().clamp(0, 1)
        order = torch.argsort(2.0 * k + u.double())
        u, n = u[order], torch.bincount(k, minlength=classes or self.classes)
        first = (n.cumsum(0) - n)[:, None]
        x = first + self.at.double() * (n[:, None] - 1).clamp_min(0)
        lo, last = x.long().clamp(max=len(u) - 1), (first + n[:, None] - 1).clamp(0, len(u) - 1)
        q = torch.lerp(u[lo], u[torch.minimum(lo + 1, last)], (x - lo).float())
        q[:, 0], q[:, -1] = 0, 1
        return q, n

    def turn(self, n, u, z, was, fit=False):
        """The ``n``-th turn, in place: the ranks u and the depths z of one lattice. ``fit``: with the quantiles that these draws have now; a class of
        which there are too few stays as it is."""
        r, c = self.EIGHT[n % 8]
        k, v = self.given(z, was, r, c), u[..., r::2, c::4]
        if fit:
            q, m = self.quantiles(k, v)
            self.turns.append(torch.where((torch.minimum(8 * m, self.seen) >= 8 * self.ENOUGH)[:, None], q, self.nature))
        v = self.through(v, k, self.turns[n], self.nature)
        u[..., r::2, c::4] = v
        z[..., r::2, c::4] = self._read(self.true[:, r::2], self.levels, v, back=True)

    def fit(self, z, true, was, sweeps: int = 2, again=None):
        """The rule from drawn boards z and nature's of the same times, both after nature's boards six hours before (``was``: their classes). ``again``: other
        draws at these times, from which ``last`` is taken, because the turns know z by heart; → these (or z) with the rule."""
        u = self.rank(true, nature=True)
        none = true < 0.02 * self.deep  # these have no pair: nothing orders them
        most = none.float().mean((0, 3), keepdim=True)
        u = torch.where(none, torch.rand_like(u) * most, u)
        k = torch.empty_like(was)
        for r, c in self.EIGHT:
            k[..., r::2, c::4] = self.given(true, was, r, c)
        self.nature, self.seen = self.quantiles(k, u)
        self.turns, u = [], self.rank(z).contiguous()
        z = self._read(self.true, self.levels, u, back=True).contiguous()
        for n in range(8 * sweeps):
            self.turn(n, u, z, was, fit=True)
        if again is not None:
            u = self._turned(again, was)
        K, H = u.shape[1:3]
        other = torch.where(torch.arange(K) < K // 2, torch.arange(K) ^ 1, torch.arange(K))  # the kind in the mirrored world
        both = torch.cat([u, u[:, other].flip(-2)]).permute(1, 2, 0, 3).reshape(K, H, -1)
        self.last = torch.as_tensor(np.quantile(both.numpy(), self.levels.double().numpy().clip(0, 1), axis=-1).astype(np.float32)).permute(1, 2, 0).contiguous()
        self.last[..., 0], self.last[..., -1] = 0, 1
        return self._even(u)

    def _turned(self, z, was):
        """The ranks of the boards z after all turns."""
        u = self.rank(z).contiguous()
        z = self._read(self.true, self.levels, u, back=True).contiguous()
        for n in range(len(self.turns)):
            self.turn(n, u, z, was)
        return u

    def _even(self, u):
        """The ranks u at the end → the depths."""
        return self._read(self.true, self.levels, self._read(self.last, self.levels, u), back=True)

    def state(self):
        """What a file needs of it beside ``depths``."""
        return {"deep": self.deep[0, :, :, 0].numpy(), "turns": torch.stack(self.turns).numpy(), **{k: getattr(self, k).numpy() for k in ("levels", "at", "nature", "last")}}

    def __call__(self, z, before, moved):
        """The boards z of the flow [B, K, H, W], ln(1 + depth), after the board ``before`` and as the wind has ``moved`` that."""
        return self._even(self._turned(z, self.was(before, moved)))


class Arranged(Kept):
    """The combination of the pairs, chosen within the probabilities of the network (design.md §65.45 (10)).

    ``Kept`` gives the boards of a flow the exclusion and conservation of nature's pairs by changing how deep they are, and with that how likely a pair is in a cell: in
    a chain of days the boards then know less of the truth than the network does. Here no cell's law is touched. ``many`` boards are drawn under the same
    conditions, and at one cell after the other two of them change what they have there, all kinds at once (those are bound to each other), when nature would rather have
    it so. In the terms of chains: what the network says is a chain with real coefficients, a board one with whole ones, and the boards beside each other are one way of
    writing the first as a mean of such. Their sum stays as it is to the last digit; only how it is divided among them is chosen. One of them, no matter
    which, goes on.

    Two boards whose cells hold u and v and lie in the surroundings a and b gain by the change

        Δ = l(v | a) + l(u | b) − l(u | a) − l(v | b),    l = ln (how often nature has a depth of this one of the ``BINS`` there) − ln (how often the draws have it),

    summed over the kinds. The surroundings are those of ``Kept.given``, with what the network says of the cell in the place of what was there: by how many σ a deep pair is
    more than what it expects (``SAID``: the shares of the cells below each class). The change is made with the chance 1 − e^(−Δ) if Δ > 0, never else: boards that
    are combined as nature's are stay as they are.

    Before that the draws are put right by the word of the network alone. They have nature's depths at every latitude, but not for a given word: too few pairs where
    one is unlikely or all but certain, too many in between, too shallow ones where the word is strong. So within every class of how far what is expected of a cell lies
    above a deep pair (``WORDS``, in σ) the draws' ranks are read as nature's.

    ``said`` [kinds · belts, C − 1]: where one class of what the network says ends and the next begins; ``laws`` [turns, classes, bins]: l at every turn, for the turns
    before have changed the draws; ``right`` [2, kinds · belts · (len(WORDS) + 1), P]: the quantiles of the draws' ranks in the classes of the word, and of nature's."""

    SAID = (0.2, 0.4, 0.55, 0.7, 0.8, 0.87, 0.92, 0.95, 0.97, 0.985, 0.995)
    BINS, MOST = (0.5, 1.0, 1.5), 3.0  # in units of a deep pair; no l beyond ±MOST
    WORDS = (-3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75)

    def __init__(self, lat, deep, levels, depths, many: int = 4, said=None, laws=(), right=None):
        super().__init__(lat, deep, levels, depths)
        self.right = None if right is None else torch.as_tensor(np.asarray(right, np.float32))
        self.groups, self.before = self.classes // (self.before * self.now), len(self.SAID) + 1
        self.many, self.classes = int(many), self.groups * self.before * self.now
        self.said, self.laws = (None if said is None else torch.as_tensor(np.asarray(said, np.float32))), [torch.as_tensor(np.asarray(v, np.float32)) for v in laws]

    def word(self, mean, spread, learn=False):
        """[B, K, H, W]: the class of what the network has said of the cell, its ``mean`` and ``spread`` as ln(1 + depth); ``learn``: where the classes end, from these."""
        x, group = (mean - self.deep) / spread.clamp_min(1e-6), self.group[0, :, :, 0]
        if learn:
            self.said = torch.zeros(self.groups, len(self.SAID))
            for k in torch.unique(group).tolist():
                v = x.transpose(0, 1).transpose(1, 2)[group == k].flatten().sort().values
                self.said[k] = v[(torch.tensor(self.SAID) * len(v)).long()]
        return sum((x >= self.said[group][None, :, :, None, c]).long() for c in range(len(self.SAID)))

    def _count(self, k, z, r):
        """How often the classes k have a depth in each of the ``BINS``, and which one the depths z of the rows r, r + 2, … are in."""
        x, C = sum((z >= v * self.deep[:, :, r::2]).long() for v in self.BINS), len(self.BINS) + 1
        return torch.bincount((k * C + x).flatten(), minlength=self.classes * C).view(-1, C).double(), x

    def turn(self, n, z, word, generator, nature=None):
        """The ``n``-th turn, in place: the boards z [B · many, K, H, W] on one lattice. ``nature``: how often it has every class and bin; then l is learnt from the draws as they are."""
        (r, c), N, C = self.EIGHT[n % 8], self.many, len(self.BINS) + 1
        k, v = self.given(z, word, r, c), z[..., r::2, c::4]
        own, x = self._count(k, v, r)
        if nature is not None:
            share = [(q + 1e-3 * q.sum(1, keepdim=True) + 0.5) / (1.004 * q.sum(1, keepdim=True) + 2) for q in (nature, own)]
            seen = torch.minimum(nature.sum(1) / 8, own.sum(1)) >= self.ENOUGH
            self.laws.append(((share[0] / share[1]).log().clamp(-self.MOST, self.MOST) * seen[:, None]).float())
        law = self.laws[n].flatten()
        k, x, v = (q.reshape(-1, N, *q.shape[1:]) for q in (k * C, x, v))
        order = torch.randperm(N, generator=generator)
        a, b = order[0::2][: N // 2], order[1::2]
        gain = (law[k[:, a] + x[:, b]] + law[k[:, b] + x[:, a]] - law[k[:, a] + x[:, a]] - law[k[:, b] + x[:, b]]).sum(2, keepdim=True)
        change, new = torch.rand(gain.shape, generator=generator) < 1 - torch.exp(-gain), v.clone()
        new[:, a], new[:, b] = torch.where(change, v[:, b], v[:, a]), torch.where(change, v[:, a], v[:, b])
        z[..., r::2, c::4] = new.flatten(0, 1)

    def expected(self, mean, spread):
        """[B, K, H, W]: the class of kind, latitude and of how far above a deep pair what the network expects of the cell lies."""
        return self.group * (len(self.WORDS) + 1) + torch.bucketize(((mean - self.deep) / spread.clamp_min(1e-6)).contiguous(), torch.tensor(self.WORDS))

    def ranked(self, z, mean, spread):
        """The draws z [B · many, K, H, W] with nature's depths at every latitude (``graded``) and in every class of the network's word."""
        u = self.rank(z)
        if self.right is not None:
            u = self.through(u.contiguous(), self.expected(mean, spread).repeat_interleave(self.many, 0), *self.right).float()
        return self._read(self.true, self.levels, u, back=True).contiguous()

    def put_right(self, z, true, mean, spread):
        """``right``, from the draws and nature's boards; a class of which either has too few cells stays as it is."""
        u, none, k, n = self.rank(true, nature=True), true < 0.02 * self.deep, self.expected(mean, spread), self.groups * (len(self.WORDS) + 1)
        u = torch.where(none, torch.rand_like(u) * none.float().mean((0, 3), keepdim=True), u)  # nothing orders the cells without a pair
        (nature, m), (drawn, c) = self.quantiles(k, u, n), self.quantiles(k.repeat_interleave(self.many, 0), self.rank(z), n)
        self.right = torch.stack([torch.where((torch.minimum(m, c) < 2 * self.ENOUGH)[:, None], nature, drawn), nature])

    def fit(self, z, true, mean, spread, generator, sweeps: int = 3):
        """The laws, from draws z [B · many, K, H, W] and nature's boards [B, K, H, W] at the same times, of which the network says ``mean`` and ``spread`` → the draws with them."""
        self.put_right(z, true, mean, spread)
        word, z, self.laws = self.word(mean, spread, learn=True), self.ranked(z, mean, spread), []
        nature = sum(self._count(self.given(true, word, r, c), true[..., r::2, c::4], r)[0] for r, c in self.EIGHT)  # the lattices are alike
        word = word.repeat_interleave(self.many, 0)
        for n in range(8 * sweeps):
            self.turn(n, z, word, generator, nature)
        return z

    def state(self):
        return {"deep": self.deep[0, :, :, 0].numpy(), "levels": self.levels.numpy(), "many": self.many, "said": self.said.numpy(), "laws": torch.stack(self.laws).numpy(),
                "right": self.right.numpy()}

    def __call__(self, z, mean, spread, generator=None, whole=False):
        """The boards [B, K, H, W], ln(1 + depth), each one of ``many`` that were drawn beside it, z [B · many, K, H, W]; ``mean``, ``spread`` [B, K, H, W]: what the network has
        said of them. ``whole``: all of them."""
        z, word = self.ranked(z, mean, spread), self.word(mean, spread).repeat_interleave(self.many, 0)
        for n in range(len(self.laws)):
            self.turn(n, z, word, generator)
        return z if whole else z[:: self.many]


class BoardNets(nn.Module):
    """The two networks of the board: ``guess(c)`` → its mean and ln σ² [B, K, H, W] each, in units of every kind of pair's size;
    ``velocity(z_t, t, c, guess)`` of the flow that draws (z − m) / σ. ``reach`` [2, 2K]: how far the guesses went in the fit."""

    def __init__(self, n_c: int, K: int, width: int = 64, blocks: int = 1, drop: float = 0.0, reach=None):
        super().__init__()
        self.panel, self.flow = UNet(n_c, 2 * K, width, blocks, drop), UNet(n_c + 3 * K + 4, K, width, blocks, drop)
        self.reach = None if reach is None else torch.as_tensor(np.asarray(reach), dtype=torch.float32)[:, None, :, None, None]

    def guess(self, c):
        y = self.panel(c)
        return (y if self.reach is None else torch.maximum(torch.minimum(y, self.reach[1]), self.reach[0])).chunk(2, 1)

    def velocity(self, z, t, c, guess):
        th = 0.5 * math.pi * t
        tf = torch.stack([th.sin(), th.cos(), (2 * th).sin(), (2 * th).cos()], 1)[:, :, None, None].expand(-1, -1, *z.shape[2:])
        return self.flow(torch.cat([z, c, *guess, tf], 1))

    @torch.no_grad()
    def draw(self, z, c, guess, steps: int = 4):
        """The noise z [B, K, H, W] along the flow (Heun's method), and put back on m and σ."""
        h = 1.0 / steps
        for i in range(steps):
            t = torch.full((len(z),), i * h)
            a = self.velocity(z, t, c, guess)
            z = z + 0.5 * h * (a + self.velocity(z + h * a, t + h, c, guess))
        return guess[0] + (0.5 * guess[1]).exp() * z


class Motion:
    """What a board that goes on in steps of six hours is told beside the state of its hour (design.md §65.42): the board before as it was
    and as the wind has moved it, the wind, and the time of the day. ``clim`` [4, 3, K, H, W]: the season's boards at 0, 6, 12, 18 UTC;
    ``mean_wind`` [4, 3, 6, H, W]: the wind's yearly cycles; ``wind_unit`` [6], ``unit`` [K]. With a ``chain`` (``chain.Chain``, design.md §65.45)
    a board that knows the places of its pairs, [B, 3K, H, W], is moved pair by pair from where each of them is, not cell by cell."""

    def __init__(self, carrier, zeta, clim, mean_wind, wind_unit, unit, lon, chain=None):
        t = lambda v: torch.as_tensor(np.asarray(v, np.float32))  # noqa: E731
        self.chain, self.K = chain, np.shape(clim)[2]
        self.carrier, self.zeta, self.clim, self.mean_wind = carrier, list(zeta), np.asarray(clim, np.float32), np.asarray(mean_wind, np.float32)
        self.wind_unit, self.unit, self.lon = t(wind_unit)[None, :, None, None], t(unit)[None, :, None, None], np.deg2rad(np.asarray(lon, float))

    def season(self, S, h):
        return torch.as_tensor(np.tensordot(S, self.clim[h % 4], 1)).float()

    def wind(self, x, S, h):
        """The wind [B, 6, H, W] (m/s) of the states x [B, P, M] at the hour ``h`` (0 … 3)."""
        return self.carrier.wind(x[:, self.zeta]) + torch.as_tensor(np.tensordot(S, self.mean_wind[h], 1)).float()

    def pairs(self, wind, before):
        """The pairs of the board six hours ago where the wind has taken them (``Chain.carried``); None if their places are not known."""
        return None if self.chain is None or before is None or before.shape[1] == self.K else self.chain.carried(before, wind, self.K)

    def shallow(self, before, wind):
        """[B, K, H, W]: what the wind makes, cell by cell, of the pairs of the board ``before`` that a chain does not follow."""
        z = before[:, : self.K]
        return self.carrier(z * (z <= LEAST), wind)

    def __call__(self, wind, before, S, h, pairs=None):
        """[B, 2K + 8, H, W] from the wind of the hour ``h`` and the board six hours ago (None: the season's), whose ``pairs`` may have been carried; the
        cells know the pairs that are too shallow to be followed, too."""
        was = self.season(S, h - 1)
        before = was if before is None else before[:, : self.K]
        moved = self.carrier(before, wind) if pairs is None else self.chain.onto(pairs, len(before), self.K) + self.shallow(before, wind)
        return torch.cat([(before - was) / self.unit, (moved - self.season(S, h)) / self.unit, self.hour(wind, h)], 1)

    def hour(self, wind, h):
        """[B, 8, H, W]: the ``wind`` in units of its size, and where the sun stands at the hour ``h``."""
        sun = self.lon + 0.5 * math.pi * h
        sun = torch.as_tensor(np.stack([np.cos(sun), np.sin(sun)])).float()[None, :, None].expand(len(wind), 2, *wind.shape[-2:])
        return torch.cat([wind / self.wind_unit, sun], 1)


class RefinedBoard(nn.Module):
    """``forward(x, before, S, generator)``: the boards of the refined fields of the states x [B, P, M] (the rows of the Π field as
    departures from their yearly cycles, in the modes of ``inv``) → [B, K, H, W] as ln(1 + depth). ``before``: those of the day before
    (None: the season's), S [B, 3]: ``panel.season``. ``file``: what ``scripts/topo/day_board.py fit`` keeps. One that was fitted with
    ``--step 6`` goes on in steps of six hours: x is the state of the ``hour`` 0 … 3 of the day (0, 6, 12, 18 UTC), ``before`` the board six hours ago. With
    ``--exact`` too a board is a chain (``chain.Chain``): ``before`` and what comes out are [B, 3K, H, W], with the places of the pairs in their cells. The file
    of ``scripts/topo/day_word.py`` has no flow: the state alone says a chain of probabilities, and the board takes the most likely way there (``led``)."""

    def __init__(self, file: str, steps: int | None = None):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False)
        self.inv, self.K, self.steps = np.asarray(ck["inv"]), int(ck["K"]), int(steps or ck["steps"])
        self.boards = ck.get("boards")  # where nature's boards that it has learnt from lie
        lat, lon = np.asarray(ck["lat"], float), np.asarray(ck["lon"], float)
        self.shape, self.limit = (len(lat), len(lon)), ck["limit"]
        t = lambda v: torch.as_tensor(np.asarray(v)).float()  # noqa: E731
        self.register_buffer("to_grid", t(ck["to_grid"]), persistent=False)
        self.register_buffer("fixed", t(fixed_channels(ck["land"], ck["height"], lat, len(lon)))[None], persistent=False)
        self.size, self.unit, self.clim = t(ck["size"])[None, :, None], t(ck["unit"])[None, :, None, None], np.asarray(ck["clim"], np.float32)
        self.step, self.motion = int(ck.get("step", 24)), None
        if self.step == 6:
            k = ck["motion"]
            chain = Chain(lat, lon, k["share"], fine=(ck["own"]["lat"], ck["own"]["lon"]), **k["chain"]) if "chain" in k else None
            self.motion = Motion(Carrier(lat, lon, ck["deg"], ck["to_grid"], k["share"]), k["zeta"], self.clim, k["wind"], k["wind_unit"], ck["unit"], lon, chain)
        k = ck["own"]
        self.own, self.own_rows, self.scale = CoarsePairs(lat, lon, k["lat"], k["lon"], k["unit"]), list(k["rows"]), t(k["scale"])[None, :, None]
        self.own_mean, self.own_sd = (t(k[v])[None, :, None, None] for v in ("mean", "sd"))
        self.nets = self.word = None
        if "word" in ck:  # what the state alone says of the board; the way there is solved
            self.word = Word(**ck["word"])
            self.bridge = Bridge(self.motion.chain, self.K, Couples(lat, **ck["couples"]) if "couples" in ck else None)
            self.word.net.half = True
        else:
            self.nets = BoardNets(ck["n_c"], self.K, ck["width"], ck["blocks"], reach=ck["reach"])
            self.nets.load_state_dict(ck["state"])
            self.nets.eval().requires_grad_(False)
            self.nets.panel.half = self.nets.flow.half = bool(ck.get("half", False))  # as when its rule was learnt
        self.seeds = ck.get("seeds")  # ``sown``: how the pairs are bound to each other in the noise
        self.depths = None if ck.get("depths") is None else t(ck["depths"])  # [2, K, H, Q]: ``graded``
        self.kept = (Arranged if "laws" in ck["kept"] else Kept)(lat, depths=ck["depths"], **ck["kept"]) if "kept" in ck else None

    @torch.no_grad()
    def forward(self, x, before, S, generator=None, centred=lambda v: v, hour: int = 3):
        x, wind = self.maps(x), None if self.motion is None else self.motion.wind(x, S, hour)
        return self.told(x, before, S, generator, centred) if wind is None else self.goes_on(x, wind, before, S, generator, centred, hour)

    def maps(self, x, own=None):
        """[B, P + 18, H, W], what is told of the states x [B, P, M] themselves: their rows on the grid in units of their size, and the pairs that they have
        when they are read as smooth fields (``own``, where these are known already)."""
        maps, B = x @ self.to_grid, len(x)
        if own is None:
            own = self.own((maps[:, self.own_rows] * self.scale).view(B, -1, *self.shape))
        return torch.cat([within((maps / self.size).view(B, -1, *self.shape), self.limit), (own - self.own_mean) / self.own_sd], 1)

    TOLD = (4, 7, 10, 17, 20, 23, 26)  # vorticity and temperature at 250, 500 and 850 hPa, ln of the surface pressure

    def plain(self, x):
        """[B, 7, H, W]: the rows ``TOLD`` of the states x [B, P, M] on the grid, in units of their size."""
        return ((x[:, self.TOLD] @ self.to_grid) / self.size[:, self.TOLD]).view(len(x), -1, *self.shape)

    def alone(self, x, wind, S, hour: int):
        """All that the ``Word`` is told: the ``maps`` x of the states, the ``wind`` and the ``hour``, the places, the season."""
        B = len(x)
        return torch.cat([x, self.motion.hour(wind, hour), self.fixed.expand(B, -1, -1, -1), torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, *self.shape)], 1)

    @property
    def placed(self) -> bool:
        """The board is a chain: its pairs have places."""
        return self.motion is not None and self.motion.chain is not None

    @torch.no_grad()
    def goes_on(self, x, wind, before, S, generator=None, centred=lambda v: v, hour: int = 3):
        """The board six hours after the one ``before``, from what the networks are told of the states and the ``wind`` of the new hour. A chain goes on
        pair by pair: φ_# takes the pairs along, the networks are told what the cells are to expect of them, and the best combination of what they draw with
        what the wind has brought says which pair is which."""
        if self.word is not None:
            return self.led(self.word(self.alone(x, wind, S, hour)), wind, before, generator)
        pairs = self.motion.pairs(wind, before)
        z = self.told(x, None, S, generator, centred, self.motion(wind, before, S, hour, pairs), hour)
        return self.motion.chain.combined(pairs, z, generator) if self.placed else z

    @torch.no_grad()
    def led(self, word, wind, before, generator=None):
        """The board six hours after the one ``before``, on the most likely way (``bridge.Bridge``) from what was known then of the board to what the new state's
        ``word`` [B, K, C, H, W] says of it. What is known goes on with the board: [B, 3K + K Q, H, W], how likely every cell has a pair of each depth."""
        n, K = self.word.classes.PARTS, self.K
        deep = lambda v: v.reshape(len(v), K, -1, *self.shape).permute(0, 1, 3, 4, 2)  # noqa: E731
        low, new = deep(word[:, :, :n]), deep(word[:, :, n:])
        if before is None:
            before = torch.zeros(len(word), 3 * K, *self.shape)
        old = deep(before[:, 3 * K:]) if before.shape[1] > 3 * K else new  # a board that comes without it: as if the state had been the same
        pairs, q = self.motion.pairs(wind, before[:, : 3 * K]), self.bridge.deep(new)
        z = self.bridge.step(pairs, self.bridge.solve(old, new, wind), self.word.classes, low, generator, q)
        return torch.cat([z, word[:, :, n:].flatten(1, 2)], 1)

    @torch.no_grad()
    def told(self, x, before, S, generator=None, centred=lambda v: v, was=None, hour: int = 3):
        """The same from what the networks are told of the states: their rows on the grid in units of their size, and the pairs they have themselves.
        ``was``: what they are told of the board before (``Motion``, for steps of six hours)."""
        B, (H, W) = len(x), self.shape
        clim = torch.tensor(np.tensordot(S, self.clim if self.motion is None else self.clim[hour], 1))
        if was is None:
            was = torch.zeros(B, self.K, H, W) if before is None else (before - clim) / self.unit
        c = torch.cat([x, was, self.fixed.expand(B, -1, -1, -1), torch.tensor(S[:, 1:])[:, :, None, None].expand(B, 2, H, W)], 1)
        guess, many = self.nets.guess(c), getattr(self.kept, "many", 1)
        e, more = centred(torch.randn(B, self.K, H, W, generator=generator)), lambda v: v.repeat_interleave(many, 0)
        if many > 1:  # the others are drawn beside, so that the members' own draws stay what ``centred`` makes of them
            e = torch.cat([e[:, None], torch.randn(B, many - 1, self.K, H, W, generator=generator)], 1).flatten(0, 1)
        z = self.nets.draw(e if self.seeds is None else sown(self.seeds, e), more(c), tuple(more(g) for g in guess), self.steps)
        z = z * self.unit + more(clim)
        if many > 1:
            return self.kept(z, guess[0] * self.unit + clim, (0.5 * guess[1]).exp() * self.unit, generator)
        if self.kept is not None:
            own = lambda v, h: (v * self.unit + self.motion.season(S, h)).clamp_min(0)  # noqa: E731
            return self.kept(z, own(was[:, : self.K], hour - 1), own(was[:, self.K: 2 * self.K], hour))
        return z.clamp_min(0) if self.depths is None else graded(z, *self.depths)
