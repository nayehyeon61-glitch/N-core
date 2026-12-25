"""Annihilation read off the state a day arrives at (design.md §65.32).

Part of what a day of the core gets wrong goes with the forecast itself: structures that it carries on or makes and that the
atmosphere no longer has. With the forecast f_h after h hours and the analysis x its day set out from, both as anomalies from
their own yearly cycles, the errors e_h = o_h − f_h are split into

    e_h = D_h [f_h, x] + r_h,

D the least-squares map that is the same all around a latitude circle: degree by degree over all rows of the Π field, on
the fields, their eastward derivatives and both times sin φ and sin² φ (``Blocks``). The first part is annihilation: it takes from
the forecast what the atmosphere does not have. The rest goes with neither f nor x, so members that are given a random r
with the covariance of the rest have the atmosphere's own covariance: cov(f + D [f, x]) + cov r = cov o. Creation with the
size of the whole error on top of the forecast's own variance does not (degrees 21 … 30: 1.3 … 2.2 times ERA5's variance
after one day). The law of the Π field cannot do this: it reads the state at the start of the day, where the structures of a
day later are not yet where they will be.

What the last analysis says of the forecast that led to it is a third thing to read (``last``): the analysis less the core's
own forecast of the day before, i.e. what that day needed. It is the assimilation of the past day into this one, and the
memory of the model's error, which is one day long (the errors of two and three days ago add nothing). Within a forecast it is
what the core was given at the end of its last day: annihilation, what panel 1 knows and creation together, which are to the
forecast what the error was to the analysis.

D_h acts on what the core hands out at the hour h, and D_24 on the state that the next day sets out from.

The Π field has no vapour. Here it can come in as rows of its own after the field's (``Vapour``): the specific humidity of
every layer in units of the size its anomalies have at that place and season, which makes it a field of one size all over the
sphere, as least squares per degree and a covariance per degree take it to be (the pseudo relative humidity of
data assimilation is the same thought: Dee & da Silva 2003).
"""
from __future__ import annotations

import numpy as np
import torch

from ncore.stochastic.response import Banded, mode_operators


class Blocks:
    """[B, p, M] → [B, 6p, M]: the rows x, ∂_λx, μx, μ∂_λx, μ²x, μ²∂_λx (μ = sin φ) on the modes ``inv``, ``fwd``."""

    n = 6

    def __init__(self, inv, fwd, deg):
        ops = mode_operators(np.asarray(inv, np.float64), np.asarray(fwd, np.float64))
        self.mu, self.mu2, self.rot = (Banded(np.asarray(o), np.asarray(deg), reach) for o, reach in zip(ops, (1, 2, 0)))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        d = self.rot(x)
        return torch.cat([x, d, self.mu(x), self.mu(d), self.mu2(x), self.mu2(d)], 1)


def slices(deg) -> list[slice]:
    """The modes of the degrees 0 … N (they come in order of degree)."""
    deg = np.asarray(deg)
    at = [np.where(deg == n)[0] for n in range(int(deg.max()) + 1)]
    return [slice(i[0], i[-1] + 1) for i in at]


class Vapour:
    """The specific humidity as rows: ``pack`` q [B, L, V] → q / size, ``size`` [B, L, V] the rms of its anomalies at the
    place on that day of the year, from ``variance`` [3, L, V], the yearly cycle of their square."""

    def __init__(self, variance, pi, dtype=torch.float32):
        self.pi, self.variance = pi, torch.as_tensor(variance).to(dtype)
        self.least = 0.05 * self.variance[0]  # a cycle fitted to squares may pass zero

    def size(self, doy) -> torch.Tensor:
        return torch.maximum(self.pi.seasonal(self.variance, doy), self.least).sqrt()

    def pack(self, q: torch.Tensor, doy) -> torch.Tensor:
        return q / self.size(doy).to(q)

    def added(self, q: torch.Tensor, rows: torch.Tensor, doy) -> torch.Tensor:
        """q with the rows' increment, which takes no more than there is."""
        return torch.maximum(q + rows.to(q) * self.size(doy).to(q), q.clamp(max=0.0))


class Annihilation:
    """``tables``: "D" [4, N + 1, P, 12P] or [4, N + 1, P, 18P] (physical units; the blocks of the forecast, then of the
    start, then of what the last day needed), "forecast" [4, 3, P, V] and "start" [3, P, V] the yearly cycles (mean, cosine,
    sine) that the anomalies are taken from, and "rest" [4, 3, P, V] that of the errors, what the world's offset leaves of
    it: small in a day, but a forecast whose every day sets out from the last one's end adds it up. With "vapour" [3, L, V]
    (``Vapour``) the last L of the P rows are the humidity's. ``pi``: the Π field (its modes and rows).

    All of this is measured on days that set out from analyses. ``drift``: the file of ``scripts/topo/day_offset.py``, what the days of a
    forecast need besides in the mean of many of them, "days" [K, 3, P, M] on the modes for its first day, the second …, the last of them for
    all that follow (design.md §65.58). It is there in full at the day's end and grows in step with the time. ``within``: the file of
    ``scripts/topo/day_hours.py``, how what the end of a day and its mean are given besides lies within it, "within" [3, 2, P, N + 1]
    (``spread``, design.md §65.61)."""

    def __init__(self, tables: dict, pi, dtype=torch.float32, drift: str | None = None, within: str | None = None):
        self.pi, self.at = pi, slices(pi.deg)
        self.vapour = None if tables.get("vapour") is None else Vapour(tables["vapour"], pi, dtype)
        self.P = P = pi.P + (0 if self.vapour is None else self.vapour.variance.shape[1])
        self.D, self.forecast, self.start = (torch.as_tensor(tables[k]).to(dtype) for k in ("D", "forecast", "start"))
        self.rest = None if tables.get("rest") is None else torch.as_tensor(tables["rest"]).to(dtype)
        self.drift = None
        if drift is not None:
            self.drift = (torch.load(drift, map_location="cpu", weights_only=False)["days"].to(pi.inv.dtype) @ pi.inv).to(dtype)  # [K, 3, P, V]
            if self.drift.shape[1:3] != (3, P):
                raise ValueError(f"the drift is for {self.drift.shape[2]} rows, the annihilation has {P}")
        self.within = None
        if within is not None:
            w = torch.load(within, map_location="cpu", weights_only=False)["within"]
            if tuple(w.shape) != (len(self.D) - 1, 2, P, len(self.at)):
                raise ValueError(f"what is given to the hours of a day is for {tuple(w.shape)}, the annihilation has {(len(self.D) - 1, 2, P, len(self.at))}")
            self.within = w[..., torch.as_tensor(np.asarray(pi.deg)).long()].to(pi.inv.dtype)  # [H − 1, 2, P, M]
        self.blocks = Blocks(pi.inv, pi.fwd, pi.deg)
        self.reads_last = self.D.shape[-1] == 3 * Blocks.n * P
        if tuple(self.D.shape[1:3]) != (len(self.at), P) or self.D.shape[-1] not in (2 * Blocks.n * P, 3 * Blocks.n * P):
            raise ValueError("annihilation fitted for other degrees or rows than this Π field has")

    def pack(self, s, doy) -> torch.Tensor:
        """The rows [B, P, V] of a state of the core."""
        x = self.pi.pack_state(s)
        return x if self.vapour is None else torch.cat([x, self.vapour.pack(s.q, doy).to(x)], 1)

    def modes(self, x: torch.Tensor, cycle: torch.Tensor, doy) -> torch.Tensor:
        return (x - self.pi.seasonal(cycle.to(x), doy)) @ self.pi.fwd.to(x)

    def yearly(self, h: int, doy, lead: int | None = None):
        """[B, P, V]: what the offset leaves of the errors' yearly cycle at the hour ``h`` (0.0 without one), and of the drift of a forecast's day ``lead``."""
        rest = 0.0 if self.rest is None else self.pi.seasonal(self.rest[h], doy)
        if self.drift is None or lead is None:
            return rest
        return rest + (h + 1) / len(self.forecast) * self.pi.seasonal(self.drift[min(lead, len(self.drift) - 1)], doy)

    def __call__(self, states: list[torch.Tensor], start: torch.Tensor, doy, last: torch.Tensor | None = None) -> list[torch.Tensor]:
        """``states``: the rows [B, P, V] of what the day hands out at its hours, ``start``: of what it set out from,
        ``last``: what the day before needed, its yearly cycle apart (None: not known, nothing) → what is to be added to
        each beside ``yearly``."""
        dtype = states[0].dtype
        e = None if last is None or not self.reads_last else (last @ self.pi.fwd.to(last)).float()
        out = self.taken([self.modes(s, self.forecast[h], doy).float() for h, s in enumerate(states)], self.modes(start, self.start, doy).float(), e)
        return [y.to(dtype) @ self.pi.inv.to(dtype) for y in out]

    def taken(self, states: list[torch.Tensor], start: torch.Tensor, last: torch.Tensor | None = None) -> list[torch.Tensor]:
        """The same on the modes [B, P, M], for departures from the yearly cycles."""
        x, out = self.blocks(start), []
        if self.reads_last:
            x = torch.cat([x, self.blocks(torch.zeros_like(start) if last is None else last)], 1)
        for h, s in enumerate(states):
            c = torch.cat([self.blocks(s), x], 1)  # [B, 12P or 18P, M]
            y = torch.zeros(len(c), self.P, c.shape[-1])
            for n, m in enumerate(self.at):
                y[..., m] = self.D[h, n] @ c[..., m]
            out.append(y)
        return out

    def spread(self, made: torch.Tensor) -> list[torch.Tensor]:
        """What each hour of the day is given [B, P, V] when its end and its mean are given ``made`` [B, 2P, V]. With ``within`` the shares of the two that go
        to every degree there, as strong as what a day needs at that hour. Without, it grows in step with the time, and a parabola that vanishes at both ends of the
        day gives it its mean."""
        (end, mean), H = made.chunk(2, 1), len(self.D)
        if self.within is not None:
            e, m = (v.to(self.pi.fwd) @ self.pi.fwd for v in (end, mean))
            return [((a * e + b * m) @ self.pi.inv).to(made) for a, b in self.within] + [end]
        t = [(h + 1) / H for h in range(H)]
        hump, middle = [H * v * (1 - v) / sum(u * (1 - u) for u in t) for v in t], sum(t) / H
        return [t[h] * end + hump[h] * (mean - middle * end) for h in range(H)]
