r"""Interpolants that define the path of measures mu_y -> nu_y.

Flow matching learns a velocity field v(t, x | y) whose flow pushes the source
measure mu_y forward to the target nu_y = p(x_HR | y). Any interpolant
I(t, x0, x1) with I(0)=x0, I(1)=x1 defines a path of marginals rho_t =
Law(I(t, x0, x1)) and the minimiser of

    E || v(t, I_t | y) - d/dt I_t ||^2

is v*(t, x) = E[ d/dt I_t | I_t = x, y ], which satisfies the continuity
equation  d/dt rho_t + div(rho_t v*) = 0  (Albergo & Vanden-Eijnden; Lipman et al.).

SpectralInterpolant ("refined"/scale-ordered transport):
in Fourier space every wavenumber gets its own time window,

    X_t(k) = (1 - w_t(k)) X0(k) + w_t(k) X1(k),
    w_t(k) = clip((t - s * kappa(k)) / (1 - s), 0, 1),   kappa = |k| / |k|_max,

so large scales are transported first and the finest scales last. With
s = 0 every w_t = t and this is exactly the linear (rectified-flow) path.
"""

import torch


class SpectralInterpolant:
    def __init__(self, shape, stagger: float = 0.0):
        if not 0.0 <= stagger < 1.0:
            raise ValueError("stagger must be in [0, 1)")
        self.s = stagger
        H, W = shape
        ky = torch.fft.fftfreq(H)[:, None]
        kx = torch.fft.rfftfreq(W)[None, :]
        k = torch.sqrt(ky**2 + kx**2)
        self.kappa = k / k.max()  # (H, W//2+1) in [0, 1]

    def _w(self, t):
        """w_t(k) and dw/dt, shapes (B,1,H,Wr)."""
        kappa = self.kappa.to(t.device)[None, None]
        t = t[:, None, None, None]
        z = (t - self.s * kappa) / (1.0 - self.s)
        w = z.clamp(0.0, 1.0)
        dw = ((z > 0) & (z < 1)).to(t.dtype) / (1.0 - self.s)
        return w, dw

    def __call__(self, t, x0, x1):
        """Return (x_t, u_t = d/dt x_t)."""
        if self.s == 0.0:  # plain linear path, no FFT round-trip
            tt = t[:, None, None, None]
            return (1 - tt) * x0 + tt * x1, x1 - x0
        w, dw = self._w(t)
        X0, X1 = torch.fft.rfft2(x0), torch.fft.rfft2(x1)
        size = x0.shape[-2:]
        xt = torch.fft.irfft2((1 - w) * X0 + w * X1, s=size)
        ut = torch.fft.irfft2(dw * (X1 - X0), s=size)
        return xt, ut
