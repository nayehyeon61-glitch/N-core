"""Small U-Net for lat-lon grids (periodic in longitude), optionally time-conditioned.

Kept deliberately small so experiments run on CPU; swap in physicsnemo's
SongUNet for production-scale runs.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_latlon(x: torch.Tensor, p: int) -> torch.Tensor:
    """Circular padding in longitude, replicate padding in latitude."""
    x = F.pad(x, (p, p, 0, 0), mode="circular")
    return F.pad(x, (0, 0, p, p), mode="replicate")


class Conv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3)

    def forward(self, x):
        return self.conv(pad_latlon(x, 1))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), Conv(cin, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), Conv(cout, cout)
        self.t = nn.Linear(temb, 2 * cout) if temb else None
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb=None):
        h = self.c1(F.silu(self.n1(x)))
        h = self.n2(h)
        if self.t is not None:  # FiLM conditioning on flow time
            scale, shift = self.t(emb)[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + scale) + shift
        h = self.c2(F.silu(h))
        return h + self.skip(x)


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    ang = 1000.0 * t[:, None] * freqs[None]  # t in [0,1]
    return torch.cat([ang.sin(), ang.cos()], dim=1)


class UNet(nn.Module):
    """U-Net with `levels` downsamplings; `time_cond=False` gives the regression net."""

    def __init__(self, cin, cout, base=32, mults=(1, 2, 4), time_cond=True):
        super().__init__()
        self.temb = 4 * base if time_cond else 0
        if time_cond:
            self.tmlp = nn.Sequential(
                nn.Linear(base, self.temb), nn.SiLU(), nn.Linear(self.temb, self.temb)
            )
        self.base = base
        chs = [base * m for m in mults]
        self.inp = Conv(cin, chs[0])
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = chs[0]
        skips = []
        for i, ch in enumerate(chs):
            self.down.append(ResBlock(c, ch, self.temb))
            skips.append(ch)
            c = ch
        self.mid = ResBlock(c, c, self.temb)
        for ch in reversed(chs):
            self.up.append(ResBlock(c + skips.pop(), ch, self.temb))
            c = ch
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, cout, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t=None):
        emb = self.tmlp(time_embedding(t, self.base)) if self.temb else None
        h = self.inp(x)
        hs = []
        for i, blk in enumerate(self.down):
            h = blk(h, emb)
            hs.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        h = self.mid(h, emb)
        for i, blk in enumerate(self.up):
            skip = hs.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = blk(torch.cat([h, skip], dim=1), emb)
        return self.out(h)
