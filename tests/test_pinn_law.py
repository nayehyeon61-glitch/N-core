"""design.md §54: a Π law whose random force carries the Itô part brings its own reservoir (route "pi") on the dual
core, and the reservoir's release drives the random force."""
import numpy as np
import torch

LAT = np.linspace(-90 + 2.8125, 90 - 2.8125, 32)
LON = np.arange(64) * 5.625
F64 = torch.float64


def _model(**kw):
    from ncore.model.riemann_gcm import RiemannianGCM

    return RiemannianGCM([250, 500, 850], LAT, LON, step_hours=6.0, n_substeps=4, mesh_level=2, vertical="sigma",
                         orography=np.zeros((32, 64)), initialization=None, structure_preserving=True,
                         input_remap="face", output_remap="face", dual_variables={"scalar_order": 2, "pv_order": 2},
                         **kw).eval()


def _tables(core, n_max=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    L, V = len(core.sigma), core.ops.mass.shape[0]
    P = 2 * L + 1
    A = torch.randn(n_max + 1, P, P, generator=g, dtype=F64)
    Q = A @ A.transpose(1, 2) / P + 0.1 * torch.eye(P, dtype=F64)
    sd = torch.cat([torch.full((L,), 1e-6), torch.full((L,), 0.5), torch.tensor([1e-3])]).to(F64)
    sx = torch.cat([torch.full((L,), 1e-5), torch.full((L,), 3.0), torch.tensor([5e-3])]).to(F64)
    return {"n_max": n_max, "xbar": torch.zeros(3, P, V, dtype=F64), "src": torch.zeros(3, P, V, dtype=F64),
            "flow": {"B": 0.05 * torch.randn(n_max + 1, P, 2 * P, generator=g, dtype=F64), "Q": Q, "Q_residual": 2 * Q,
                     "sx": torch.cat([sx, 2 * sx]), "sd": sd, "regressors": ["x", "dx"]}}


def test_driven_law_brings_its_own_reservoir():
    core = _model().core
    tb = _tables(core)
    split = {"share": torch.linspace(0.3, 1.0, 5, dtype=F64), "abar": torch.ones(5, dtype=F64), "kappa": 0.2, "rbar": 0.5}
    m = _model(pi_field={"tables": tb, "evolution": "flow", "members": 2, "noise_q": "residual",
                         "noise_drive": {"split": split}})
    assert m.exchange is not None and m.exchange.route == "pi" and m.exchange.members == 2
    assert m.core.pi._exchange and m.core.pi._exchange[0] is m.exchange
    assert m.core.pi.drive == {"kappa": 0.2, "rbar": 0.5, "cap": 4.0}
    assert m.exchange.prefill == 0.5 and m.exchange._prefill_left == 0.5  # starts with the climatological reservoir
    none = _model(pi_field={"tables": tb, "evolution": "flow", "noise_drive": {"split": split, "reservoir": False}})
    assert none.exchange is None
    plain = _model(pi_field={"tables": tb, "evolution": "flow"})
    assert plain.exchange is None


def test_full_closure_builds_a_pathwise_reservoir_and_pays_the_law():
    """§55: closure "full" builds the reservoir with ledger "pathwise" and needs the whole law."""
    core = _model().core
    tb = _tables(core)
    split = {"share": torch.linspace(0.3, 1.0, 5, dtype=F64), "abar": torch.ones(5, dtype=F64), "kappa": 0.2,
             "rbar": 0.5}
    m = _model(pi_field={"tables": tb, "evolution": "flow", "members": 2, "noise_q": "residual",
                         "noise_drive": {"split": split, "closure": "full"}})
    assert m.exchange.ledger == "pathwise" and m.core.pi.drive["closure"] == "full"
    import pytest
    with pytest.raises(ValueError):
        _model(pi_field={"tables": tb, "evolution": "flow", "law_parts": ["conversion"],
                         "noise_drive": {"split": split, "closure": "full"}})
