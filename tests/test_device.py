"""The GPU port's tools (design.md §64): saving on the host, seeded draws that match the CPU, the device check."""
import os
import tempfile

import torch

from ncore.device import host, save_host
from ncore.devcheck import DeviceCheck
from ncore.stochastic import rng


def test_host_keeps_the_nesting_and_saves():
    obj = {"a": torch.ones(2), "b": [torch.zeros(1), 3], "c": (torch.arange(3), "x")}
    h = host(obj)
    assert set(h) == {"a", "b", "c"} and isinstance(h["c"], tuple) and h["b"][1] == 3
    p = os.path.join(tempfile.mkdtemp(), "t.pt")
    save_host(obj, p)
    back = torch.load(p, weights_only=False)
    assert torch.equal(back["c"][0], torch.arange(3))


def test_seeded_draw_is_the_same_wherever_it_goes():
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    a = rng.randn(3, 4, generator=g1, dtype=torch.float64)
    b = rng.randn(3, 4, generator=g2, dtype=torch.float64, device=torch.device("cpu"))
    assert torch.equal(a, b)


def test_device_check_finds_a_host_table_meeting_a_module():
    net = torch.nn.Linear(3, 4).double()
    p = os.path.join(tempfile.mkdtemp(), "t.pt")
    torch.save({"s": torch.ones(4, dtype=torch.float64)}, p)
    with DeviceCheck() as chk:
        net.to(torch.device("cpu"))  # on a GPU: the move
        s = torch.load(p)["s"]  # host data
        x = torch.ones(2, 3, dtype=torch.float64).to(torch.device("cpu"))
        y = net(x)
        _ = y * s[None, :]  # would fail on a GPU
        _ = y * s.to(y.device)[None, :]  # the fix
    rep = chk.report()
    assert rep.count("mul:") == 1, rep


def test_device_check_is_quiet_on_clean_code():
    net = torch.nn.Linear(3, 4).double()
    with DeviceCheck() as chk:
        net.to(torch.device("cpu"))
        x = torch.ones(2, 3, dtype=torch.float64, device=torch.device("cpu"))
        (net(x) * 2).sum().backward()
    assert chk.report() == "no device mixing found"
