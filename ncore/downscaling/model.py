r"""Flow-matching downscaler: CorrDiff's regression + residual-generation, recast
as measure transport mu_y -> nu_y.

    y   : coarse field (5.625°), upsampled to the HR grid -> up(y)
    E   : regression U-Net, E(y) ~ E[x | y]               (CorrDiff stage 1)
    mu_y: source measure  x0 = E(y) + sigma0 * eps          (eps ~ N(0, I))
    nu_y: target measure  x1 = x ~ p(x_HR | y)
    v   : velocity U-Net trained by flow matching on the interpolant path

CorrDiff draws the residual from N(0, sigma_max^2 I) with sigma_max >> data
scale and needs to undo all that noise. Here sigma0 is the per-channel
maximum-likelihood width of the regression error (as in Stochastic Flow
Matching, Fotiadis et al. 2024), so mu_y already sits close to nu_y and the
flow only has to carry the remaining, mostly small-scale, mass.
`source="gaussian"` sets sigma0 = 1 (unit-variance data), the CorrDiff-like
"generate the residual from noise" baseline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interpolants import SpectralInterpolant
from .networks import UNet


def upsample(y, size):
    """Bilinear upsampling, periodic in longitude."""
    y = F.pad(y, (1, 1, 0, 0), mode="circular")
    H, W = size
    Wp = W + 2 * (W // (y.shape[-1] - 2))
    up = F.interpolate(y, size=(H, Wp), mode="bilinear", align_corners=False)
    o = (Wp - W) // 2
    return up[..., o : o + W]


class FlowDownscaler(nn.Module):
    def __init__(
        self,
        channels: int,
        n_static: int,
        hr_shape,
        source: str = "ml",  # "ml" (mu close to nu) | "gaussian"
        stagger: float = 0.0,  # 0 = linear path, >0 = coarse-to-fine spectral path
        base: int = 32,
    ):
        super().__init__()
        self.hr_shape = tuple(hr_shape)
        self.source = source
        cond = 2 * channels + n_static  # up(y), E(y), statics
        self.encoder = UNet(channels + n_static, channels, base, time_cond=False)
        self.velocity = UNet(channels + cond, channels, base, time_cond=True)
        self.path = SpectralInterpolant(self.hr_shape, stagger)
        # per-channel width of mu_y around E(y); updated by EMA during training
        self.register_buffer("sigma0", torch.ones(1, channels, 1, 1))

    # ---- regression (CorrDiff stage 1) ----
    def mean(self, y, statics):
        u = upsample(y, self.hr_shape)
        return u + self.encoder(torch.cat([u, statics], 1)), u

    def regression_loss(self, x, y, statics):
        m, _ = self.mean(y, statics)
        return F.mse_loss(m, x)

    @torch.no_grad()
    def update_sigma0(self, x, y, statics, beta=0.01):
        if self.source == "gaussian":
            return
        m, _ = self.mean(y, statics)
        rmse = (x - m).pow(2).mean(dim=(0, 2, 3), keepdim=True).sqrt()
        self.sigma0.mul_(1 - beta).add_(beta * rmse)

    # ---- flow matching (stage 2) ----
    def _cond(self, y, statics):
        with torch.no_grad():  # stage-1 network is frozen in stage 2
            m, u = self.mean(y, statics)
        return m, torch.cat([u, m, statics], 1)

    def sample_source(self, m):
        return m + self.sigma0 * torch.randn_like(m)

    def flow_loss(self, x, y, statics):
        m, cond = self._cond(y, statics)
        x0 = self.sample_source(m)
        t = torch.rand(x.shape[0], device=x.device)
        xt, ut = self.path(t, x0, x)
        v = self.velocity(torch.cat([xt, cond], 1), t)
        return F.mse_loss(v, ut)

    @torch.no_grad()
    def sample(self, y, statics, steps=16, n=1):
        """Integrate dx/dt = v(t, x | y) from mu_y (t=0) to nu_y (t=1), Heun."""
        y = y.repeat_interleave(n, 0)
        statics = statics.repeat_interleave(n, 0)
        m, cond = self._cond(y, statics)
        x = self.sample_source(m)
        ts = torch.linspace(0, 1, steps + 1, device=y.device)
        f = lambda xx, tt: self.velocity(  # noqa: E731
            torch.cat([xx, cond], 1), tt.expand(xx.shape[0])
        )
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            d0 = f(x, t0)
            xe = x + (t1 - t0) * d0
            x = x + (t1 - t0) * 0.5 * (d0 + f(xe, t1))
        return x
