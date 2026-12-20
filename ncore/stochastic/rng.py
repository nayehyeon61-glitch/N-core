"""Seeded random draws for tensors that may live on a GPU (design.md §64).

The scripts seed ``torch.Generator()``, a CPU generator, so that a run is the same run every time. A CPU generator
cannot draw on a GPU, so the draw is made where the generator is and then moved: the numbers are the same on the CPU
and on the GPU, which also keeps a GPU run comparable with the CPU runs before it."""
from __future__ import annotations

import torch


def randn(*shape, generator: torch.Generator | None = None, dtype=None, device=None) -> torch.Tensor:
    if generator is None:
        return torch.randn(*shape, dtype=dtype, device=device)
    z = torch.randn(*shape, generator=generator, dtype=dtype, device=generator.device)
    return z if device is None else z.to(device)
