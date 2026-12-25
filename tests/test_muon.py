"""The steps of the first panel's networks (scripts/topo/muon.py)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "topo"))
from muon import Muon, nearest_orthogonal, paces, steps  # noqa: E402

from ncore.stochastic.panel import UNet  # noqa: E402


def test_every_direction_gets_the_same_length():
    g = torch.Generator().manual_seed(0)
    for shape in ((24, 90), (90, 24)):
        m = torch.randn(shape, generator=g) @ torch.diag(torch.logspace(0, -1, shape[1]))
        U, _, Vt = torch.linalg.svd(m, full_matrices=False)
        got = nearest_orthogonal(m)
        s = torch.einsum("ri,rc,ic->i", U, got, Vt)
        assert torch.allclose(got, U @ torch.diag(s) @ Vt, atol=1e-3)  # the same singular vectors
        assert 0.6 < s.min() and s.max() < 1.25  # Jordan's polynomials end near 1, not at 1


def test_the_kernels_inside_step_by_it_and_the_rest_by_adam():
    torch.manual_seed(0)
    net = UNet(5, 3, 16)
    adam = UNet(5, 3, 16)
    adam.load_state_dict(net.state_dict())
    a, b = steps(net, "muon", 1e-3, 0.02, 0.5), steps(adam, "adamw", 1e-3, 0.02)
    assert isinstance(a, Muon)
    was = {n: p.detach().clone() for n, p in net.named_parameters()}
    for n, p in net.named_parameters():
        p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(len(n)))
        dict(adam.named_parameters())[n].grad = p.grad.clone()
    a.step(), b.step()
    for (n, p), q in zip(net.named_parameters(), adam.parameters()):
        if p.ndim == 1 or n.split(".")[0] in ("first", "last"):
            assert torch.allclose(p, q, atol=1e-7), n
        else:
            d = p - was[n] * (1 - 0.5e-3 * 0.02)
            assert 0.6 * 0.5e-3 < d.square().mean().sqrt() < 1.25 * 0.5e-3, n
            u = nearest_orthogonal(p.grad.flatten(1))  # a first step goes along the gradient
            assert torch.allclose(d, -0.5e-3 * max(u.shape) ** 0.5 * u.view(p.shape), atol=1e-6), n


def test_the_schedule_follows_what_has_been_seen():
    assert paces(16, 3) == ([16, 16, 16], [1, 1, 1])
    sizes, ahead = paces([4, 8, 16], 6)
    assert sizes == [4, 4, 8, 8, 16, 16] and ahead == [1, 1, 2, 2, 4, 4]


def test_a_fit_goes_on_where_it_was_stopped():
    def problem():
        torch.manual_seed(1)
        net = UNet(4, 2, 8)
        o = steps(net, "muon", 2e-3, 0.0, 5.0)
        return net, o, torch.optim.lr_scheduler.OneCycleLR(o, max_lr=[g["lr"] for g in o.param_groups], total_steps=30)

    x = torch.randn(3, 4, 8, 16, generator=torch.Generator().manual_seed(2))
    y = x[:, :2].roll(1, -1)

    def go(net, o, sched, n):
        for _ in range(n):
            o.zero_grad()
            loss = (net(x) - y).square().mean()
            loss.backward()
            o.step()
            sched.step()
        return float(loss)

    one = problem()
    first = go(*one, 1)
    assert go(*one, 24) < 0.8 * first
    two = problem()
    go(*two, 9)
    saved = [k.state_dict() for k in two]
    three = problem()
    for k, s in zip(three, saved):
        k.load_state_dict(s)
    go(*three, 16)
    for p, q in zip(one[0].parameters(), three[0].parameters()):
        assert torch.allclose(p, q, atol=1e-5)
