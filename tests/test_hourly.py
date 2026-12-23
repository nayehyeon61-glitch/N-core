"""Steps shorter than a day (design.md §65.30): the Π field's forcing is a rate and does not depend on the step."""
import importlib.util
import math
import os

import numpy as np
import pytest
import torch

from ncore.dynamics.sigma import SigmaPrimitiveEquations, SigmaState
from ncore.manifold import ManifoldOperators, SphereMesh
from ncore.stochastic.pifield import PiField

F64 = torch.float64
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    spec = importlib.util.spec_from_file_location("hourly", os.path.join(ROOT, "scripts", "topo", "hourly.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_law_in_four_steps_of_six_hours_is_the_law_of_the_day():
    mesh = SphereMesh.icosahedral(2)
    ops = ManifoldOperators(mesh, dtype=F64)
    ops.coboundary_form = True
    core = SigmaPrimitiveEquations(ops, torch.zeros(ops.mass.shape[0], dtype=F64))
    core.flux_continuity = core.exact_harmonic = True
    L, V, n_max = len(core.sigma), ops.mass.shape[0], 4
    P = 2 * L + 1
    g = torch.Generator().manual_seed(0)
    B = -0.3 * torch.eye(P, dtype=F64).expand(n_max + 1, P, P).clone()
    pi = PiField(core, {"n_max": n_max, "xbar": torch.zeros(3, P, V, dtype=F64), "src": 1e-6 * torch.randn(3, P, V, generator=g, dtype=F64),
                        "B": B, "Q": torch.eye(P, dtype=F64).expand(n_max + 1, P, P).clone(), "sx": torch.ones(P, dtype=F64), "sd": torch.ones(P, dtype=F64)},
                 evolution="flow", noise=0.0)
    lat = torch.tensor(mesh.lat, dtype=F64)
    z = torch.zeros(2, L, V, dtype=F64)
    s = SigmaState(3e-5 * torch.sin(2 * lat) * torch.ones_like(z), z, core.t_ref[:, None] + 15 * torch.cos(lat) * torch.ones_like(z), z.clone(),
                   torch.full((2, V), math.log(1e5), dtype=F64))
    doy = torch.tensor([30, 200])
    day, part = pi.forcing(core, s, doy, 86400.0, 16), pi.forcing(core, s, doy, 21600.0, 4)
    assert part.seconds == day.seconds and part.n_steps == day.n_steps and part._dt == day._dt
    assert float(day.f["zeta"].abs().max()) > 0
    for f in day.f:
        assert torch.allclose(part.f[f], day.f[f])


def test_clock_gives_every_hour_its_own_mean_and_annual_cycle():
    h = load()
    C = h.clock(1460)
    assert C.shape == (1460, 12) and int(torch.linalg.matrix_rank(C)) == 12
    hour = torch.arange(1460) % 4
    y = torch.tensor([1.0, -2.0, 0.5, 3.0])[hour] * (1 + 0.3 * torch.cos(2 * np.pi * torch.arange(1460) / 4 / 365.25))
    left = y - C @ torch.linalg.lstsq(C, y[:, None]).solution[:, 0]
    assert float(left.abs().max()) < 1e-4


def test_square_error_is_the_area_mean():
    h = load()
    lat = np.linspace(-87.1875, 87.1875, 32)
    x = {"t": torch.zeros(2, 13, 32, 64), "sp": torch.zeros(2, 32, 64)}
    y = {"t": x["t"] + 2.0, "sp": x["sp"] - 3.0}
    assert h.square_error(y, x, ("t", 4), lat) == pytest.approx([4.0, 4.0])
    assert h.square_error(y, x, ("sp", None), lat) == pytest.approx([9.0, 9.0])
