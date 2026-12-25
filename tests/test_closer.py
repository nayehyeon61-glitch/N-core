import numpy as np
import torch

from ncore.stochastic.closer import Closer, widened
from ncore.stochastic.panel import Mirror, UNet

LAT, LON = np.deg2rad(np.linspace(-90, 90, 121)), np.deg2rad(np.arange(240) * 1.5)


def wave(la, lo):
    """A vorticity (it changes its sign on the mirrored planet) and a temperature, smooth on the sphere."""
    return np.stack([np.cos(la) ** 3 * np.sin(3 * lo + 0.3) * (1 + np.sin(la)), 0.4 * np.sin(la) + np.cos(la) ** 2 * np.cos(2 * lo)])


def made(parts=4):
    return Closer((32, 64), (121, 240), parts, [-1, 1], means=[0])


def test_parts_lie_where_the_cells_are():
    la, lo = np.deg2rad(-90 + (np.arange(128) + 0.5) * 180 / 128), np.deg2rad((np.arange(256) + 0.5) * 360 / 256 - 2.8125)
    f = torch.tensor(wave(LAT[:, None], LON[None]), dtype=torch.float32)[None]
    c = made()
    m, d = c.inside(f)
    whole = (m[:, :, :, None, :, None] + d).reshape(1, 2, 128, 256)[0].numpy()
    assert np.abs(whole - wave(la[:, None], lo[None])).max() < 2e-3
    assert d.mean((3, 5)).abs().max() < 1e-5
    # the middle of the first cell is 0° east, 87.2° south: its mean is close to the field there
    mid = wave(np.deg2rad(-90 + (np.arange(32) + 0.5) * 5.625)[:, None], np.deg2rad(np.arange(64) * 5.625)[None])
    assert np.abs(m[0].numpy() - mid).max() < 2e-2


def test_the_mirror_turns_the_parts_over():
    c, f = made(), torch.tensor(np.random.default_rng(0).normal(size=(3, 2, 121, 240)), dtype=torch.float32)
    x = c(f)
    assert x.shape == (3, c.count, 32, 64) and c.count == 2 * 16 + 1
    turned = c(f.flip(-2) * torch.tensor([-1.0, 1.0])[None, :, None, None])
    fixed = torch.zeros(3, 6, 32, 64)
    mirror = Mirror(c.sign, np.ones(1), c.order)
    assert torch.allclose(mirror.into(torch.cat([x, fixed], 1))[:, : c.count], turned, atol=1e-5)


def test_units_are_measured_and_kept():
    f = torch.tensor(np.random.default_rng(1).normal(size=(5, 2, 121, 240)) * np.array([3.0, 0.5])[None, :, None, None], dtype=torch.float32)
    w = np.cos(np.deg2rad(-90 + (np.arange(32) + 0.5) * 5.625))
    c = made().measured(f, w)
    m, d = c.inside(f)
    x = c(f)
    rms = (x[:, :32].reshape(5, 2, 16, 32, 64).square().mean((0, 2, 4)) * torch.tensor(w / w.sum(), dtype=torch.float32)).sum(1)
    assert torch.allclose(rms, torch.ones(2), atol=1e-3)
    again = Closer((32, 64), **c.kept())
    assert torch.equal(again(f), x)


def test_a_network_does_not_look_at_what_it_was_not_shown_before():
    torch.manual_seed(0)
    old, x, more = UNet(10, 4, 16), torch.randn(2, 10, 32, 64), torch.randn(2, 5, 32, 64)
    torch.nn.init.normal_(old.last.weight)
    new = UNet(15, 4, 16)
    new.load_state_dict(widened(old.state_dict(), 5))
    assert torch.allclose(new(torch.cat([x[:, :4], more, x[:, 4:]], 1)), old(x), atol=1e-6)
