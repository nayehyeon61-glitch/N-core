"""The three layers of the + version: what each is told, what each is asked (design.md §65.75).

    x(t) ──core──▶ f ──bias, annihilation──▶ a = f + known                                   (``Frame``: closed form, nothing learnt by descent)
    1.  y | x            ``First``      the probability of what is left, (truth − a) / unit: mean m and size σ at every point
    2.  z | y, x         ``board``      the word and the ride: the combination of highs and lows of the coming day, drawn
    3.  field | z, y, x  ``Operator``   flow matching turns a normal law with the rest's own covariance (``Seeds``) into the rest itself, told
                                        x, m, σ and the drawn boards at their places: the creation

    x(t + 24 h) = a + unit · (m + σ · r),    r drawn by the operator

The operator learns with nature's boards and forecasts with drawn ones; those have the same law as far as the word is right. In some of its
lessons it is not told the board, so that what the board gives can be measured by leaving it out."""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from ncore.plus.board import K, Paint
from ncore.plus.closure import DAY, Closure, Coefficients
from ncore.plus.net import Maps, Net, moments
from ncore.plus.sphere import Harmonics, rows_of
from ncore.plus.store import LEVELS, C, H, W, Climate, Units, group, season, sunlight


class Lesson(NamedTuple):
    k: torch.Tensor  # the times
    x: torch.Tensor  # the start
    f: torch.Tensor  # what the core made of it in a day
    a: torch.Tensor  # that after bias and annihilation
    before: torch.Tensor  # what the core had lacked the day before
    y: torch.Tensor  # (truth − a) / unit


class Frame(nn.Module):
    """All that is fixed when the networks learn. ``lesson``: the store's numbers (``PARTS``) → a ``Lesson``; ``told``, ``numbers``: what the
    networks see of it."""

    PARTS = [("state", 0), ("state", DAY), ("need", 0), ("need", -DAY)]
    TOLD, NUMBERS = 4 * C + 6 + 4, 8

    def __init__(self, root: str):
        super().__init__()
        self.sphere, self.units, self.climate = Harmonics(H, W, H - 1), Units(root), Climate(os.path.join(root, "climate.pt"))
        self.coefficients = Coefficients(self.sphere)
        file = os.path.join(root, "closure.pt")
        self.closure = Closure(self.units, self.climate, self.coefficients, file if os.path.exists(file) else None)
        g, lat, lon = np.load(os.path.join(root, "fixed.npz")), np.deg2rad(rows_of(H)), 2 * np.pi * np.arange(W) / W
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        put = lambda n, v: self.register_buffer(n, torch.as_tensor(np.asarray(v), dtype=torch.float32), persistent=False)  # noqa: E731
        put("ground", np.stack([g["orography"] / 2e4, g["land"], np.log1p(g["spread"]) / 5, np.sin(la), np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo)]))
        put("lat", lat)
        put("lon", lon)
        put("area", self.sphere.area[:, None] * H)  # the mean over all points of area · v is that over the sphere
        w = np.empty(C)
        level = np.array(LEVELS) / np.mean(LEVELS)
        for v, much in (("z", 1.0), ("t", 1.0), ("u", 0.7), ("v", 0.7), ("q", 0.7)):
            w[group(v)] = much * level
        w[-2:] = 1.5, 1.0  # surface pressure, 2 m temperature
        put("weight", (w / w.mean())[:, None, None])

    @property
    def unit(self):
        return self.closure.rest_unit

    def lesson(self, k: torch.Tensor, raw) -> Lesson:
        u = self.units
        x, y, need, before = u.state(raw[0]), u.state(raw[1]), u.need(raw[2]), u.need(raw[3])
        f = y - need
        a = f + self.closure.known(k, x, f, before)
        return Lesson(k, x, f, a, before, (y - a) / self.unit)

    def told(self, k, x, a, before) -> torch.Tensor:
        """[B, TOLD, H, W]: the start, the arrival, the way between them, what the core lacked the day before, the ground, the sun."""
        u, dev, B = self.units, x.device, len(x)
        sun = torch.stack([sunlight(k.to(dev) + j, self.lat, self.lon) for j in range(4)], 1)
        return torch.cat([(x - u.centre) / u.unit, (a - u.centre) / u.unit, (a - x) / self.closure.change,
                          (before - self.closure.bias_of(k - DAY)) / u.need_unit, self.ground.expand(B, -1, -1, -1), sun], 1)

    def numbers(self, k) -> torch.Tensor:
        """[B, NUMBERS]: the season and the hour."""
        g = season(k)[:, None] * torch.tensor([1.0, 2.0], device=k.device)
        return torch.cat([g.cos(), g.sin(), nn.functional.one_hot(k % 4, 4)], 1).float().to(self.lat.device)

    def second(self, k, x, a, before, m, v) -> torch.Tensor:
        """[B, TOLD + 2 C, H, W]: what the second and the third layer are told once the first has spoken: its mean moves the arrival."""
        return torch.cat([self.told(k, x, a + m * self.unit, before), m, v], 1)

    def mean(self, e: torch.Tensor, weight=None) -> torch.Tensor:
        """The mean over sphere, channels and samples of e [B, C, H, W]."""
        return (e * self.area * (self.weight if weight is None else weight)).mean()


class Panel(nn.Module):
    """One base of the first panel: maps, numbers → the mean and ln σ² of y. The size learns from what the mean leaves and does not change it."""

    def __init__(self, size: str, save: bool = False):
        super().__init__()
        self.net = Net(Frame.TOLD, Frame.NUMBERS, size, save=save)
        self.at, self.wide = Maps(self.net.width, C), Maps(self.net.width, C, hidden=2 * self.net.width)

    def forward(self, maps, numbers):
        f = self.net(maps, numbers)
        return self.at(f), self.wide(f.detach()).clamp(-8, 8)

    def loss(self, frame: Frame, d: Lesson):
        m, v = self(frame.told(d.k, d.x, d.a, d.before), frame.numbers(d.k))
        e = (d.y - m).square()
        left = frame.mean(e)
        size = frame.mean(0.5 * (v + e.detach() * (-v).exp()), 1.0)
        return left + 0.1 * size, {"left": left.detach() / frame.mean(d.y.square()), "size": size.detach()}


class First(nn.Module):
    """The first panel: the mean of its bases, and σ² with what they differ by in it, held to what it was on days that none of them has
    learnt from (``temper`` [C, H, 1], ln; ``gauge``)."""

    def __init__(self, bases):
        super().__init__()
        self.bases = nn.ModuleList(bases)
        self.register_buffer("temper", torch.zeros(C, H, 1))

    def forward(self, maps, numbers):
        got = [b(maps, numbers) for b in self.bases]
        m = torch.stack([g[0] for g in got]).mean(0)
        var = torch.stack([g[1].exp() + (g[0] - m).square() for g in got]).mean(0)
        return m, var.log() + self.temper

    @torch.no_grad()
    def gauge(self, frame: Frame, lessons):
        """``lessons``: unseen days. → the share of y² that is left by channel."""
        self.temper.zero_()
        total, left, had, n = 0.0, 0.0, 0.0, 0
        for d in lessons:
            m, v = self(frame.told(d.k, d.x, d.a, d.before), frame.numbers(d.k))
            e = (d.y - m).square()
            total = total + (e * (-v).exp()).mean(-1).double().sum(0)
            left, had, n = left + (e * frame.area).mean((-1, -2)).double().sum(0), had + (d.y.square() * frame.area).mean((-1, -2)).double().sum(0), n + len(d.x)
        r = nn.functional.avg_pool1d(nn.functional.pad((total / n)[None], (4, 4), mode="replicate"), 9, 1)[0]
        self.temper.copy_(r.clamp_min(1e-3).log()[:, :, None])
        return (left / had).float()


class Operator(nn.Module):
    """The creation: ``draw`` leads the seeds z (at the flow's time 0) to r (at 1) along dz/dt = velocity(z, t | what is told).

    Of two normal laws with one covariance, seeds and rest, the velocity is known, whatever the covariance: ``by_law`` · z. The network adds
    to that what start, arrival and boards tell of the rest; one that has learnt nothing gives back the seeds, the rest's law at every scale."""

    WAVES, BOARDS = 16, 2  # the boards at 12 and at 24 h

    def __init__(self, size: str, save: bool = False):
        super().__init__()
        self.paint = Paint()
        self.net = Net(C + Frame.TOLD + 2 * C + self.BOARDS * K + 1, Frame.NUMBERS + 1 + 2 * self.WAVES, size, save=save)
        self.maps = Maps(self.net.width, C)

    def given(self, second: torch.Tensor, numbers: torch.Tensor, boards: torch.Tensor, has: torch.Tensor):
        """``boards`` [B, BOARDS, 3 K, 32, 64], ``has`` [B]: 1 where they are told → (maps, numbers) without the flow's own."""
        B, h = len(second), has.float().view(-1, 1, 1, 1)
        z = self.paint(boards.to(second.device).flatten(0, 1)).view(B, -1, H, W)
        return torch.cat([second, z * h, h.expand(B, 1, H, W)], 1), torch.cat([numbers, h[:, :, 0, 0]], 1)

    @staticmethod
    def by_law(t: torch.Tensor) -> torch.Tensor:
        """Cov(r − z, z_t) / Var(z_t) on the straight way z_t = (1 − t) z + t r between independent z and r of one law."""
        return (2 * t - 1) / (t.square() + (1 - t).square())

    def forward(self, z, t, maps, numbers):
        told = self.maps(self.net(torch.cat([z, maps], 1), torch.cat([numbers, moments(t, self.WAVES)], 1)))
        return self.by_law(t).view(-1, 1, 1, 1) * z + told

    def loss(self, frame: Frame, r, seeds, maps, numbers, t=None):
        """Flow matching on the straight way from ``seeds`` to r."""
        B = len(r)
        if t is None:
            t = ((torch.randperm(B, device=r.device) + torch.rand(B, device=r.device)) / B)
        s = t.view(-1, 1, 1, 1)
        go = r - seeds
        e = (self(torch.lerp(seeds, r, s), t, maps, numbers) - go).square()
        w = frame.weight.sqrt()
        left = frame.mean(e, w / w.mean())
        return left, {"flow": left.detach()}

    @torch.no_grad()
    def draw(self, seeds, maps, numbers, steps: int = 8):
        """The midpoint rule."""
        z, dt = seeds, 1.0 / steps
        for i in range(steps):
            t = z.new_full((len(z),), i * dt)
            mid = z + 0.5 * dt * self(z, t, maps, numbers)
            z = z + dt * self(mid, t + 0.5 * dt, maps, numbers)
        return z
