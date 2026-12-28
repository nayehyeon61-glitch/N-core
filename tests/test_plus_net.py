"""The + version's network (design.md §65.75)."""

import torch

from ncore.plus.net import SIZES, Local, Maps, Net, Turns, weights, wrap


def test_wrap_goes_over_the_pole():
    lat = -90 + 180 / 12 * (torch.arange(12) + 0.5)
    lon = 360 / 24 * torch.arange(24)
    la, lo = torch.deg2rad(lat)[:, None], torch.deg2rad(lon)[None]
    x = la.cos() * lo.cos()  # the x of the place: smooth over the poles
    y = wrap(x[None, None].expand(1, 2, -1, -1), 3)[0, 0]
    la, lo = (torch.deg2rad(v) for v in (-90 + 15 * (torch.arange(-3, 15) + 0.5), 15.0 * torch.arange(-3, 27)))
    assert torch.allclose(y, la.cos()[:, None] * lo.cos()[None], atol=1e-6)


def test_the_net_turns_with_the_globe():
    torch.manual_seed(0)
    net = Net(5, 4, "tiny").eval()
    maps = Maps(net.width, 3)
    torch.nn.init.normal_(maps.last.weight, std=0.1)
    x, n = torch.randn(2, 5, 120, 240), torch.randn(2, 4)
    with torch.no_grad():
        y = maps(net(x, n))
        z = maps(net(x.roll(16, -1), n))  # four tokens to the east
    assert y.shape == (2, 3, 120, 240)
    assert torch.allclose(y.roll(16, -1), z, atol=2e-5)
    assert (y[0] - y[1]).abs().max() > 1e-3


def test_everything_learns():
    torch.manual_seed(1)
    net = Net(3, 2, "tiny")
    maps = Maps(net.width, 2, hidden=8)
    torch.nn.init.normal_(maps.last.weight, std=0.1)
    loss = maps(net(torch.randn(1, 3, 120, 240), torch.randn(1, 2))).square().mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for m in (net, maps) for p in m.parameters())
    again = Net(3, 2, "tiny", save=True)
    again.load_state_dict(net.state_dict())
    x, n = torch.randn(1, 3, 120, 240), torch.randn(1, 2)
    net.zero_grad()
    for m in (net, again):
        m(x, n).square().mean().backward()
    assert all(torch.allclose(p.grad, q.grad, atol=1e-5, rtol=1e-3) for p, q in zip(net.parameters(), again.parameters()))


def test_sizes():
    with torch.device("meta"):
        n = {k: weights(Net(300, 40, k)) for k in SIZES}
    print({k: f"{v / 1e6:.1f} M" for k, v in n.items()})
    assert 20e6 < n["s"] < 45e6 and 100e6 < n["m"] < 160e6 and 250e6 < n["l"] < 400e6
    assert Turns(30, 60, 64).cos.shape == (1800, 32)
    assert Local(16, 8, 0.0)(torch.randn(1, 16, 30, 60), torch.randn(1, 8)).shape == (1, 16, 30, 60)
