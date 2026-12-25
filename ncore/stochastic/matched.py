"""Creation that belongs to the state of its day, drawn by flow matching (design.md §65.53).

What panel 1 does not know of a day is drawn at random. A Gaussian draw has the right size at every place and scale and the right covariances between
the rows of the state, and still it takes something away: the strong pairs of all kinds that lie on top of each other in a storm. What a real day
leaves is no noise beside the state, it belongs to it: the storm moved on faster, deepened more, sheared more than was said. So the draw is given to a
flow,

    dw/dt = v(w, t | the start, the arrival, what the day before needed, what panel 1 knows of the day),   w(0) = the Gaussian draw,

which carries it to a draw of what is really left, given all that is known (Lipman et al. 2023, arXiv 2210.02747; conditional paths cos, sin of Albergo &
Vanden-Eijnden 2023, arXiv 2209.15571). With the same covariances at both ends the best velocity of a Gaussian is zero: the network learns only what
the Gaussian law does not say, and begins as that law.

It learns from what the core's own one-day forecasts really lacked, on days that the panel has not seen: what it knows of a day it has learnt from is
more than it knows of a new one, and what it leaves of it is another thing (``scripts/topo/day_matched.py answers``)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ncore.stochastic.panel import DayMaps, Mirror, UNet, both_views


def carried(was, to, least: float = 1e-3):
    """T [N + 1, R, R] that gives draws of the covariances ``was`` [N + 1, R, R] the covariances ``to`` and moves them as little as can be: the optimal transport
    between two Gaussians, T = was^-½ (was^½ to was^½)^½ was^-½. Directions with less than ``least`` of the largest variance are taken to have that much.
    The mean over the sphere (n = 0) is left out."""
    T = np.zeros_like(was)
    size = np.sqrt(np.maximum(np.einsum("nrr->nr", was), 1e-30))
    for n in range(1, len(was)):
        d = size[n][:, None]  # in units of the rows' own size, for the sake of the floor
        w, V = np.linalg.eigh(was[n] / (d * d.T))
        w = np.maximum(w, least * w[-1])
        root, back = (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T
        m, U = np.linalg.eigh(root @ (to[n] / (d * d.T)) @ root)
        T[n] = d * (back @ (U * np.sqrt(np.maximum(m, 0))) @ U.T @ back) / d.T
    return T


def by_degree(T, c, at):
    """Every degree n ≥ 1 of the modes c [B, R, M] through T[n] [Q, R]; ``at``: the slices of the degrees. The mean over the sphere is left out."""
    o = c.new_zeros(len(c), T.shape[1], c.shape[-1])
    for n, s in enumerate(at):
        if n:
            o[..., s] = T[n] @ c[..., s]
    return o


def slices(deg):
    deg = np.asarray(deg).astype(int)
    return [slice(int((deg < n).sum()), int((deg <= n).sum())) for n in range(deg.max() + 1)]


class Matched(nn.Module):
    """The velocity as a network: ``shown`` [B, K, H, W] the maps that panel 1 is shown of the day (without the fixed ones), ``known`` [B, R, H, W] what it
    answers, in units of the rows' need, ``size`` ln σ of what it leaves, in the same units, ``w`` the draw on its way, in units of what is left of the
    rows, ``fixed`` [B, 6, H, W] land, height, latitude and season."""

    def __init__(self, sign_shown, sign_rows, width: int, blocks: int = 1, drop: float = 0.0):
        super().__init__()
        self.rows = len(sign_rows)
        self.net = UNet(len(sign_shown) + 3 * self.rows + 2 + 6, self.rows, width, blocks, drop)
        self.mirror = Mirror(np.concatenate([sign_shown, sign_rows, np.ones(self.rows), sign_rows, [1.0, 1.0]]), sign_rows)

    def forward(self, shown, known, size, w, t, fixed, turned=None):
        """dw/dt [B, R, H, W] at the times ``t`` [B]; ``turned``: seen in the world as it is (False), in the mirrored one (True), the mean of both (None)."""
        a = 0.5 * math.pi * t.view(-1, 1, 1, 1).float()
        x = torch.cat([shown, known, size, w, a.cos().expand(-1, 1, *w.shape[-2:]), a.sin().expand(-1, 1, *w.shape[-2:]), fixed], 1)
        if turned is None:
            return both_views(self.net, self.mirror, x)
        return self.mirror.back(self.net(self.mirror.into(x))) if turned else self.net(x)

    def carry(self, shown, known, size, w, fixed, steps: int = 4, turned=None):
        """The draw ``w`` carried from t = 0 to 1 by the midpoint rule; it has a derivative by the weights."""
        one = torch.ones(len(w))
        for k in range(steps):
            t, h = k / steps, 1 / steps
            half = w + 0.5 * h * self(shown, known, size, w, t * one, fixed, turned)
            w = w + h * self(shown, known, size, half, (t + 0.5 * h) * one, fixed, turned)
        return w

    draw = torch.no_grad()(carry)


def between(b, e, t):
    """The path w(t) = cos(π t / 2) b + sin(π t / 2) e from the base ``b`` to the rest ``e`` and its velocity."""
    a = 0.5 * math.pi * t.view(-1, *[1] * (b.ndim - 1))
    c, s = a.cos(), a.sin()
    return c * b + s * e, 0.5 * math.pi * (c * e - s * b)


class MatchedCreation(DayMaps):
    """The flow inside the core. ``forward(x, doy, arrival, last, known, said, size, w)`` → what is created [B, 2P, V] at the day's end and in its mean, from
    the draw ``w`` [B, 2P, V] of the creation's law with its sizes: ``x``, ``doy``, ``arrival``, ``last`` as for ``panel.EndPanel``, ``known`` [B, 2P, V] its
    mean, ``said`` [B, 2P, H · W] the ln σ that it says on the grid, ``size`` [B, 2P, V] σ on the mesh.

    The rows of the day's end get the covariances of what the panel leaves (``carried``) on the modes, as good as the mesh has them; the flow takes their maps
    from there to where they belong on that day, and what it has moved them by comes back from the grid, which smooths the small scales, with a factor for
    every row and degree. In it is also how much of such a motion has been right on days that nobody has seen ("gain"). A velocity learnt by least squares
    draws a little too small: one more linear map by degree ("even") gives the draws back the covariances of what is left. The mean of the day is moved by
    what goes with such a change of its end in the law.

    ``file``: what ``scripts/topo/day_matched.py fit`` keeps, "law" in it the maps by degree of ``law``, "gain" [P, N + 1] and "even" those of ``even``."""

    def __init__(self, pi, file: str, levels_hpa, steps: int = 4):
        ck = torch.load(file, map_location="cpu", weights_only=False)
        super().__init__(pi, ck, levels_hpa)
        self.creation, self.steps, self.at, self.dtype = ck["law"]["creation"], int(steps), slices(pi.deg), pi.inv.dtype
        self.flow = Matched(*ck["signs"], ck["width"], ck["blocks"])
        self.flow.net.load_state_dict(ck["state"])
        self.flow.eval()
        for q in self.flow.parameters():
            q.requires_grad_(False)
        use = ck["law"]["use"]
        N, deg = len(use["T"]), np.asarray(pi.deg).astype(int)
        for k, v in (("T", use["T"]), ("even", ck.get("even", np.eye(self.P)[None].repeat(N, 0))), ("q", np.asarray(use["q"])[None, :, None]), ("of_end", ck["law"]["of_end"]),
                     ("back", (np.asarray(ck["law"]["back"]) * ck.get("gain", np.ones((self.P, N))))[:, deg]),
                     ("fwd", pi.fwd), ("from_modes", pi.inv.double() @ torch.as_tensor(np.asarray(ck["cells_to_grid"], np.float64)).T)):
            self._reg(k, v)

    @torch.no_grad()
    def forward(self, x, doy, arrival, last, known, said, size, w):
        maps = lambda v: v.reshape(len(v), -1, *self.shape)  # noqa: E731
        c, P, unit = self.shown(x, doy, arrival, last), self.P, self.unit
        drawn = (w[:, :P].float() / unit[:, :P]) @ self.fwd
        base = by_degree(self.T, drawn, self.at)
        start = maps(base @ self.from_modes / self.q)
        k = (known[:, :P].float() / unit[:, :P]) @ self.fwd @ self.from_modes
        self.saw = c[:, :-6], k, said[:, :P]  # for lessons from the days of a forecast (scripts/topo/day_matched.py own)
        moved = self.flow.draw(c[:, :-6], maps(k), maps(said[:, :P]), start, c[:, -6:], self.steps) - start
        d = (by_degree(self.even, base + ((moved.flatten(2) * self.q) @ self.to_modes) * self.back, self.at) - drawn) @ self.inv
        mean = by_degree(self.of_end, (d / size[:, :P].float()) @ self.fwd, self.at) @ self.inv * size[:, P:].float()
        return w + (torch.cat([d, mean], 1) * unit).to(self.dtype)
