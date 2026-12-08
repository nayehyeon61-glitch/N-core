"""N-core stages (1)→(2)→(3) coupled: downscale the 5.625° state, integrate the Riemannian core at 2.8125°,
coarsen back to 5.625°."""

from .regrid import coarsen_2x, state_channels, pack_state, unpack_state
from .pipeline import CoupledForecaster

__all__ = ["coarsen_2x", "state_channels", "pack_state", "unpack_state", "CoupledForecaster"]
