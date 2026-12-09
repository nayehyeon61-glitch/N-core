import torch

from ncore.downscaling import FlowDownscaler, SpectralInterpolant
from ncore.downscaling.model import upsample


def test_interpolant_endpoints_and_linear_limit():
    x0, x1 = torch.randn(4, 3, 16, 32), torch.randn(4, 3, 16, 32)
    for s in (0.0, 0.3, 0.7):
        p = SpectralInterpolant((16, 32), s)
        assert torch.allclose(p(torch.zeros(4), x0, x1)[0], x0, atol=1e-5)
        assert torch.allclose(p(torch.ones(4), x0, x1)[0], x1, atol=1e-5)
    t = torch.rand(4)
    lin = SpectralInterpolant((16, 32), 0.0)(t, x0, x1)[0]
    tt = t[:, None, None, None]
    assert torch.allclose(lin, (1 - tt) * x0 + tt * x1)


def test_interpolant_velocity_is_time_derivative():
    p = SpectralInterpolant((16, 32), 0.5)
    x0, x1 = torch.randn(2, 1, 16, 32), torch.randn(2, 1, 16, 32)
    t, h = torch.tensor([0.3, 0.8]), 1e-4
    _, u = p(t, x0, x1)
    fd = (p(t + h, x0, x1)[0] - p(t - h, x0, x1)[0]) / (2 * h)
    assert torch.allclose(u, fd, atol=1e-2)


def test_coarse_scales_move_first():
    p = SpectralInterpolant((32, 64), 0.6)
    x0, x1 = torch.zeros(1, 1, 32, 64), torch.randn(1, 1, 32, 64)
    xt, _ = p(torch.tensor([0.45]), x0, x1)
    X, X1 = torch.fft.rfft2(xt), torch.fft.rfft2(x1)
    assert torch.allclose(X[..., 0, 0], X1[..., 0, 0], atol=1e-4)  # mean done
    assert X[..., 16, 32].abs() < 1e-5  # highest wavenumber untouched


def test_upsample_preserves_constant_and_shape():
    y = torch.full((1, 2, 32, 64), 3.0)
    u = upsample(y, (64, 128))
    assert u.shape == (1, 2, 64, 128) and torch.allclose(u, y.new_tensor(3.0))


def test_model_shapes():
    m = FlowDownscaler(5, 2, (64, 128), stagger=0.5, base=16)
    y, s = torch.randn(2, 5, 32, 64), torch.randn(2, 2, 64, 128)
    x = torch.randn(2, 5, 64, 128)
    assert m.flow_loss(x, y, s).isfinite()
    assert m.sample(y, s, steps=2, n=3).shape == (6, 5, 64, 128)
