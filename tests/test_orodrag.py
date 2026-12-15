"""Subgrid orographic drag (design.md §49): it only slows the wind, only over rough columns, and its wave part
stops at a critical level."""
import torch

from ncore.physics.orodrag import GRAVITY, OrographicDrag


def _columns(u_profile, std=(0.0, 800.0), slope=(0.0, 0.03)):
    L = len(u_profile)
    ph = torch.linspace(5000.0, 100000.0, L + 1)
    p = 0.5 * (ph[1:] + ph[:-1])
    temp = 288.0 * (p / 1e5) ** 0.19  # ~6.5 K/km lapse rate (stable)
    # heights from the hypsometric relation, top → bottom
    lnp = torch.log(torch.cat([p, ph[-1:]]))
    z = torch.zeros(L)
    acc = 0.0
    for k in range(L - 1, -1, -1):
        acc = acc + 287.04 * temp[k] / GRAVITY * (lnp[k + 1] - lnp[k])
        z[k] = acc
    V = len(std)
    rep = lambda a: a[None, :, None].expand(1, -1, V).clone()  # noqa: E731
    u = torch.zeros(1, L, V, 3)
    u[..., 0] = torch.as_tensor(u_profile, dtype=torch.float32)[None, :, None]
    drag = OrographicDrag(torch.tensor(std), torch.tensor(slope), blocking=1.0, gwd=1.0)
    return drag, u, rep(temp), rep(p), ph[None, :, None].expand(1, -1, V).clone(), rep(z), (ph[1:] - ph[:-1])


def test_drag_only_slows_and_only_over_rough_columns():
    drag, u, temp, p, ph, z, dp = _columns([30, 25, 20, 15, 12, 10, 10, 8, 8, 6])
    du, diag = drag(u, temp, p, ph, z, 5400.0)
    assert torch.all(du[:, :, 0] == 0)  # the smooth column (ocean) is untouched
    rough = du[:, :, 1]
    assert rough.abs().sum() > 0
    # kinetic energy of every layer falls, the wind never reverses
    ke0 = (u[:, :, 1] ** 2).sum(-1)
    ke1 = ((u[:, :, 1] + rough) ** 2).sum(-1)
    assert torch.all(ke1 <= ke0 + 1e-6)
    assert torch.all((u[:, :, 1, 0] + rough[..., 0]) >= -1e-6)
    assert float(diag["oro_tau0"][0, 1]) > 0 and float(diag["oro_tau0"][0, 0]) == 0


def test_wave_stress_stops_at_a_critical_level():
    # wind reverses in the upper layers: the wave is absorbed where U_p ≤ 0 and nothing reaches above it
    drag, u, temp, p, ph, z, dp = _columns([-10, -5, 2, 8, 10, 10, 10, 10, 10, 10])
    drag.blocking = 0.0
    du, diag = drag(u, temp, p, ph, z, 5400.0)
    assert torch.all(du[0, :2, 1] == 0)  # nothing above the critical level
    # the stress the column takes equals at most the launched stress
    taken = -(du[0, :, 1, 0] * dp / GRAVITY).sum() / 5400.0
    assert taken <= float(diag["oro_tau0"][0, 1]) * (1 + 1e-4)
