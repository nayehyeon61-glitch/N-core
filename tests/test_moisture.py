import torch

from ncore.dynamics.moisture import LATENT_HEAT, q_sat, saturation_adjustment
from ncore.dynamics.primitive import CP_DRY


def test_q_sat_reference_values():
    # 20 C at 1000 hPa: ~14.7 g/kg; -53 C at 200 hPa: ~0.13 g/kg (over liquid water)
    assert abs(float(q_sat(torch.tensor(293.15), torch.tensor(1e5))) - 14.7e-3) < 0.3e-3
    assert abs(float(q_sat(torch.tensor(220.15), torch.tensor(2e4))) - 1.3e-4) < 0.1e-4


def test_saturation_adjustment_removes_excess_and_conserves_moist_enthalpy():
    p = torch.tensor([[2e4], [5e4], [8.5e4]], dtype=torch.float64)
    t = torch.tensor([[220.0, 225.0], [255.0, 260.0], [285.0, 280.0]], dtype=torch.float64)
    qs = q_sat(t, p)
    q = qs * torch.tensor([[5.0, 0.5], [1.5, 0.9], [1.2, 0.3]], dtype=torch.float64)
    q1, t1 = saturation_adjustment(q, t, p, n_iter=3)
    sup = q > qs
    # supersaturated points end exactly saturated; the others are untouched
    assert torch.allclose(q1[sup], q_sat(t1, p).expand_as(q1)[sup], rtol=1e-6)
    assert torch.equal(q1[~sup], q[~sup]) and torch.equal(t1[~sup], t[~sup])
    # c_p T + L q is conserved, and condensation warms
    assert torch.allclose(CP_DRY * t1 + LATENT_HEAT * q1, CP_DRY * t + LATENT_HEAT * q, rtol=1e-12)
    assert (t1[sup] > t[sup]).all()


def test_q_max_caps_stratospheric_vapour():
    p = torch.tensor([[5e3], [2e4]], dtype=torch.float64)
    t = torch.tensor([[210.0], [220.0]], dtype=torch.float64)
    q_max = torch.tensor([[4e-6], [1e-3]], dtype=torch.float64)  # binds at 50 hPa only
    q = torch.tensor([[3e-5], [5e-5]], dtype=torch.float64)
    q1, t1 = saturation_adjustment(q, t, p, n_iter=3, q_max=q_max)
    assert torch.allclose(q1[0], q_max[0]) and t1[0] > t[0]
    assert torch.equal(q1[1], q[1])  # sub-saturated and under the cap
    assert torch.allclose(CP_DRY * t1 + LATENT_HEAT * q1, CP_DRY * t + LATENT_HEAT * q, rtol=1e-12)
