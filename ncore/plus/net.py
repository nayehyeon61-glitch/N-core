"""The network that the panels and the operator of the + version share (design.md §65.75): maps on the 1.5° sphere and a few numbers → maps.

Three resolutions as in a U-Net: convolutions of 7 × 7 points where the detail is (1.5° and 3°; ConvNeXt, 2201.03545), attention between all
places of the globe where the weather's large scales are (6°, 30 × 60 tokens; DiT blocks, 2212.09748, told of season, hour and flow time by
one shared modulation, 2310.00426). Convolutions go round the longitudes and on over the poles; the attention knows places by rotations of
whole wavenumbers (rotary embedding), so a pattern and the same pattern farther east are the same thing to it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

SIZES = {  # widths at 1.5°, 3°, 6°; blocks on the way down (and as many up) at 1.5° and 3°, attention blocks at 6°; width of what is told
    "tiny": ((16, 32, 64), (1, 1, 2), 64, 0.0),
    "s": ((128, 256, 512), (2, 3, 8), 256, 0.05),
    "m": ((192, 384, 768), (3, 6, 16), 512, 0.1),
    "l": ((256, 512, 1024), (4, 8, 24), 512, 0.2),
}


def precision(device) -> torch.autocast:
    """Half precision (bf16) for a network's middle on a GPU, and for nothing else; the CPU, on which only tests run, keeps full."""
    kind = torch.device(device).type
    return torch.autocast("cuda" if kind == "cuda" else "cpu", torch.bfloat16, enabled=kind == "cuda")


def wrap(x: torch.Tensor, p: int) -> torch.Tensor:
    """[B, D, H, W] → [B, D, H + 2 p, W + 2 p]: round the longitudes, and over the poles onto the other side."""
    half = x.shape[-1] // 2
    x = torch.cat([x[:, :, :p].flip(2).roll(half, -1), x, x[:, :, -p:].flip(2).roll(half, -1)], 2)
    return torch.cat([x[..., -p:], x, x[..., :p]], -1)


class Dropped(nn.Module):
    """Leaves a branch out for some of the samples (stochastic depth)."""

    def __init__(self, rate: float):
        super().__init__()
        self.rate = rate

    def forward(self, y):
        if not self.training or self.rate == 0:
            return y
        keep = torch.rand(len(y), *[1] * (y.dim() - 1), device=y.device) >= self.rate
        return y * keep / (1 - self.rate)


class Local(nn.Module):
    """What a place makes of its surroundings; x [B, D, H, W], ``told`` [B, E]."""

    def __init__(self, width: int, embed: int, drop: float):
        super().__init__()
        self.mix = nn.Conv2d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.told, self.drop = nn.Linear(embed, 3 * width), Dropped(drop)
        nn.init.zeros_(self.told.weight)
        nn.init.zeros_(self.told.bias)
        with torch.no_grad():
            self.told.bias[2 * width:] = 0.1

    def forward(self, x, told):
        scale, shift, gate = self.told(told)[:, None, None].chunk(3, -1)
        y = self.mix(wrap(x, 3)).permute(0, 2, 3, 1)
        y = self.down(F.gelu(self.up(self.norm(y) * (1 + scale) + shift), approximate="tanh")) * gate
        return x + self.drop(y).permute(0, 3, 1, 2)


class Turns(nn.Module):
    """The rotations that tell the attention where the tokens of an h × w grid lie: half of each head's pairs turn with the longitude by whole
    wavenumbers, half with the latitude."""

    WAVES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 21, 25, 29)

    def __init__(self, h: int, w: int, head: int):
        super().__init__()
        n = head // 4
        waves = torch.tensor([self.WAVES[round(i * (len(self.WAVES) - 1) / max(n - 1, 1))] for i in range(n)], dtype=torch.float32)
        lat = math.pi * (torch.arange(h) + 0.5) / h
        lon = 2 * math.pi * torch.arange(w) / w
        a = torch.cat([(lat[:, None, None] * waves).expand(h, w, n), (lon[None, :, None] * waves).expand(h, w, n)], -1).flatten(0, 1)
        self.register_buffer("cos", a.cos(), persistent=False)
        self.register_buffer("sin", a.sin(), persistent=False)

    def forward(self, q):
        """q [B, heads, tokens, head]."""
        a, b = q.float().unflatten(-1, (2, -1)).unbind(-2)
        return torch.cat([a * self.cos - b * self.sin, a * self.sin + b * self.cos], -1).to(q.dtype)


class Far(nn.Module):
    """What a place makes of all others; x [B, tokens, D], ``told`` [B, 6 D] the shared modulation."""

    def __init__(self, width: int, heads: int, drop: float):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = (nn.LayerNorm(width, elementwise_affine=False, eps=1e-6) for _ in range(2))
        self.ask, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width)
        self.nq, self.nk = (nn.RMSNorm(width // heads, eps=1e-6) for _ in range(2))
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.own = nn.Parameter(torch.zeros(6 * width))
        with torch.no_grad():
            self.own[2 * width: 3 * width] = self.own[5 * width:] = 0.1
        self.drop = Dropped(drop)

    def forward(self, x, told, turns):
        B, N, D = x.shape
        s1, b1, g1, s2, b2, g2 = (told + self.own)[:, None].chunk(6, -1)
        q, k, v = self.ask(self.norm1(x) * (1 + s1) + b1).view(B, N, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(turns(self.nq(q)).to(v.dtype), turns(self.nk(k)).to(v.dtype), v)
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(B, N, D)) * g1)
        return x + self.drop(self.down(F.gelu(self.up(self.norm2(x) * (1 + s2) + b2), approximate="tanh")) * g2)


class Coarser(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        self.norm, self.join = nn.LayerNorm(a, eps=1e-6), nn.Conv2d(a, b, 2, stride=2)

    def forward(self, x):
        return self.join(self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))


class Finer(nn.Module):
    """Back to twice the points, beside what was there on the way down."""

    def __init__(self, a: int, b: int):
        super().__init__()
        self.norm, self.part, self.join = nn.LayerNorm(a, eps=1e-6), nn.Linear(a, 4 * b), nn.Conv2d(2 * b, b, 1)

    def forward(self, x, was):
        y = F.pixel_shuffle(self.part(self.norm(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2), 2)
        return self.join(torch.cat([y, was], 1))


@dataclass
class Size:
    widths: tuple
    blocks: tuple
    embed: int
    drop: float

    @classmethod
    def of(cls, name: str) -> "Size":
        return cls(*SIZES[name])


class Net(nn.Module):
    """``forward(maps [B, inputs, H, W], numbers [B, n])`` → the features [B, widths[0], H, W]; ``Maps`` makes maps of them. ``save``: the
    middle's memory is not kept but computed twice (for sizes beyond the card)."""

    def __init__(self, inputs: int, numbers: int, size: str | Size, shape=(120, 240), save: bool = False):
        super().__init__()
        size = Size.of(size) if isinstance(size, str) else size
        (a, b, c), (na, nb, nc), E = size.widths, size.blocks, size.embed
        n = 2 * na + 2 * nb + nc
        rate = iter([size.drop * i / (n - 1) for i in range(n)])
        local = lambda n, d: nn.ModuleList(Local(d, E, next(rate)) for _ in range(n))  # noqa: E731
        self.width, self.save = a, save
        self.first = nn.Conv2d(inputs, a, 3)
        self.told = nn.Sequential(nn.Linear(numbers, E), nn.SiLU(), nn.Linear(E, E), nn.SiLU())
        self.a, self.ab = local(na, a), Coarser(a, b)
        self.b, self.bc = local(nb, b), Coarser(b, c)
        self.c, self.share = nn.ModuleList(Far(c, max(c // 64, 1), next(rate)) for _ in range(nc)), nn.Linear(E, 6 * c)
        self.cb, self.d = Finer(c, b), local(nb, b)
        self.ba, self.e = Finer(b, a), local(na, a)
        self.turns = Turns(shape[0] // 4, shape[1] // 4, c // max(c // 64, 1))
        nn.init.zeros_(self.share.weight)
        nn.init.zeros_(self.share.bias)

    def _run(self, blocks, x, *told):
        for m in blocks:
            x = checkpoint(m, x, *told, use_reentrant=False) if self.save and self.training else m(x, *told)
        return x

    def forward(self, maps, numbers):
        x = self.first(wrap(maps.float(), 1))  # small differences of large numbers: in full precision
        told = self.told(numbers.float())
        with precision(maps.device):
            a = self._run(self.a, x.contiguous(memory_format=torch.channels_last), told)
            b = self._run(self.b, self.ab(a), told)
            c = self.bc(b)
            h, w = c.shape[-2:]
            c = self._run(self.c, c.flatten(2).transpose(1, 2), self.share(told), self.turns)
            c = c.transpose(1, 2).unflatten(-1, (h, w))
            b = self._run(self.d, self.cb(c, b), told)
            return self._run(self.e, self.ba(b, a), told)


class Maps(nn.Module):
    """Features → ``outputs`` maps in full precision; begins with nothing."""

    def __init__(self, width: int, outputs: int, hidden: int = 0):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.mid = nn.Linear(width, hidden) if hidden else None
        self.last = nn.Linear(hidden or width, outputs)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x):
        y = self.norm(x.float().permute(0, 2, 3, 1))
        if self.mid is not None:
            y = F.gelu(self.mid(y), approximate="tanh")
        return self.last(y).permute(0, 3, 1, 2)


def moments(t: torch.Tensor, n: int = 16) -> torch.Tensor:
    """[B, 2 n]: a number in 0 … 1 (the flow's time) as waves."""
    f = torch.exp(torch.linspace(0, math.log(200.0), n, device=t.device)) * math.pi / 2
    return torch.cat([(t[:, None] * f).cos(), (t[:, None] * f).sin()], 1)


def weights(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
