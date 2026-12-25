"""The parts of the network that infers a day's end from its start (ncore/stochastic/panel.py)."""
import pytest
import torch

from ncore.stochastic.panel import UNet, network, pad, widened


def put_together(x):
    """What ``pad`` is to give, from pieces: periodic in longitude, over a pole the row across."""
    n = x.shape[-1] // 2
    x = torch.cat([torch.roll(x[:, :, :1], n, -1), x, torch.roll(x[:, :, -1:], n, -1)], 2)
    return torch.cat([x[..., -1:], x, x[..., :1]], 3)


@pytest.mark.parametrize("kind", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
@pytest.mark.parametrize("shape", [(3, 5, 8, 16), (2, 4, 3, 7), (1, 3, 1, 4)])
def test_the_row_and_the_column_around_the_globe_and_their_way_back(kind, layout, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=kind).to(memory_format=layout)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    y, z = pad(a), put_together(b)
    assert torch.equal(y, z)
    w = torch.randn(y.shape, dtype=kind).to(memory_format=layout)
    kept = w.clone()
    y.backward(w)
    z.backward(kept)
    assert torch.equal(w, kept)  # what came in is not touched
    assert torch.allclose(a.grad.float(), b.grad.float(), atol=6e-2 if kind == torch.bfloat16 else 1e-6)  # half: both as far from the exact one


def test_a_network_learns_the_same_with_either(monkeypatch):
    torch.manual_seed(1)
    net, x = UNet(6, 4, 8), torch.randn(2, 6, 8, 16)
    for p in net.parameters():  # its last layers start at 0
        torch.nn.init.normal_(p, std=0.1)
    grads = []
    for way in (pad, put_together):
        monkeypatch.setattr("ncore.stochastic.panel.pad", way)
        net.zero_grad()
        net(x).square().mean().backward()
        grads.append([p.grad.clone() for p in net.parameters()])
    assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in zip(*grads))


def test_a_network_does_not_look_at_maps_that_it_was_not_shown_before():
    torch.manual_seed(0)
    old, x, more = UNet(10, 4, 16), torch.randn(2, 10, 32, 64), torch.randn(2, 5, 32, 64)
    torch.nn.init.normal_(old.last.weight)
    new = UNet(15, 4, 16)
    new.load_state_dict(widened(old.state_dict(), 5))
    assert torch.allclose(new(torch.cat([x[:, :4], more, x[:, 4:]], 1)), old(x), atol=1e-6)


def test_every_grid_can_have_its_own_number_of_blocks():
    net = UNet(6, 4, 8, [3, 1, 2])
    assert [len(v) for v in net.down] == [3, 1, 2] and [len(v) for v in net.up] == [3, 1] and net(torch.randn(1, 6, 8, 16)).shape == (1, 4, 8, 16)
    assert UNet(6, 4, 8, 2).state_dict().keys() == UNet(6, 4, 8, [2, 2, 2]).state_dict().keys()
    one, all_ = network(6, 4, [8, 16], [1, [3, 1, 2]]), network(6, 4, [8, 16], 2)
    assert [[len(v) for v in n.down] for n in (*one.nets, *all_.nets)] == [[1, 1, 1], [3, 1, 2], [2, 2, 2], [2, 2, 2]]
