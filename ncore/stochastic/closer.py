"""A closer look at the state a day starts from: what a finer analysis holds inside the cells of the panel's grid (design.md §65.54).

The core starts from the cells' means. What they average away is gone for the core, but not for the day that follows: panel 1 reads almost
half of what it says off the finest detail that the coarse grid still holds. Here it is shown what lies below that.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Closer(nn.Module):
    """Fields of a finer analysis [B, R, lat, lon] (degrees, south → north with both poles, periodic in longitude from 0°) → channels
    [B, ``count``, H, W] for a network on the equiangular grid of H × W cells: the ``parts`` × ``parts`` values inside every cell less their mean,
    in units of ``size`` [R], and for the rows ``means`` the cell's mean in units of ``mean_size`` [R]; all held within ``limit`` units.
    ``signs`` [R]: −1 for a field that changes its sign on the mirrored planet (vorticity). ``sign`` and ``order`` [``count``] tell a
    ``panel.Mirror`` what to do with the channels: turned over in latitude, a cell's southern parts are its northern ones."""

    def __init__(self, shape, fine_shape, parts: int, signs, means=(), size=None, mean_size=None, limit: float = 8.0):
        super().__init__()
        (self.H, self.W), self.n, self.limit, self.means = shape, int(parts), float(limit), [int(r) for r in means]
        lat, lon = self.fine_shape = tuple(fine_shape)
        # the middles of the parts, in steps of the finer grid; the first cell's middle lies on 0° of longitude
        la = (np.arange(self.H * self.n) + 0.5) * (lat - 1) / (self.H * self.n)
        lo = (((np.arange(self.W * self.n) + 0.5) / (self.W * self.n) - 0.5 / self.W) * lon) % lon
        i, j = np.minimum(la.astype(int), lat - 2), lo.astype(int) % lon
        for k, v in (("i", i), ("j", j), ("i1", i + 1), ("j1", (j + 1) % lon)):
            self.register_buffer(k, torch.as_tensor(v).long(), persistent=False)
        self.register_buffer("a", torch.as_tensor(la - i).float()[:, None], persistent=False)
        self.register_buffer("b", torch.as_tensor(lo - np.floor(lo)).float(), persistent=False)
        signs, R, n = np.asarray(signs, np.float32), len(signs), self.n
        for k, v in (("size", size), ("mean_size", mean_size)):
            self.register_buffer(k, torch.tensor(np.ones(R) if v is None else np.asarray(v)).float(), persistent=False)
        self.sign = np.concatenate([np.repeat(signs, n * n), signs[self.means]])
        inner = np.arange(R * n * n).reshape(R, n, n)
        self.order = np.concatenate([inner[:, ::-1].ravel(), R * n * n + np.arange(len(self.means))])
        self.count = len(self.sign)

    def inside(self, f):
        """The means of the cells [B, R, H, W] and what the parts hold beside them [B, R, H, n, W, n]."""
        g = torch.lerp(f[..., self.i, :], f[..., self.i1, :], self.a)
        g = torch.lerp(g[..., self.j], g[..., self.j1], self.b)
        g = g.reshape(*f.shape[:2], self.H, self.n, self.W, self.n)
        m = g.mean((3, 5))
        return m, g - m[:, :, :, None, :, None]

    def forward(self, f):
        m, d = self.inside(f)
        d = (d / self.size[None, :, None, None, None, None]).permute(0, 1, 3, 5, 2, 4).reshape(len(f), -1, self.H, self.W)
        m = (m / self.mean_size[None, :, None, None])[:, self.means]
        return torch.cat([d, m], 1).clamp(-self.limit, self.limit)

    def measured(self, f, w):
        """Takes its units from the fields ``f``: rms over the sphere (``w`` [H]: the cells' areas)."""
        m, d = self.inside(f)
        w = torch.as_tensor(np.asarray(w, np.float32))
        w = w / (w.sum() * self.W)
        self.size.copy_((d.square().mean((3, 5)) * w[:, None]).sum((2, 3)).mean(0).sqrt())
        self.mean_size.copy_((m.square() * w[:, None]).sum((2, 3)).mean(0).sqrt())
        return self

    def kept(self) -> dict:
        """What makes it again: ``Closer(shape, **kept)``."""
        n = self.n
        return {"fine_shape": self.fine_shape, "parts": n, "signs": self.sign[: len(self.size) * n * n: n * n], "means": self.means, "size": self.size.numpy(), "mean_size": self.mean_size.numpy(), "limit": self.limit}


def widened(state: dict, more: int, at: int = -6) -> dict:
    """The weights ``state`` of a ``panel.UNet`` for ``more`` input channels, put in before the channel ``at``, that it does not look at yet."""
    w = state["first.weight"]
    return {**state, "first.weight": torch.cat([w[:, :at], w.new_zeros(w.shape[0], more, *w.shape[2:]), w[:, at:]], 1)}

