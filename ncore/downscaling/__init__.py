"""Stage (1) of N-core: flow-matching downscaling as measure transport mu_y -> nu_y."""

from .interpolants import SpectralInterpolant
from .model import FlowDownscaler
from .networks import UNet

__all__ = ["FlowDownscaler", "SpectralInterpolant", "UNet"]
