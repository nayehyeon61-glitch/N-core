import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])


@pytest.fixture(scope="session")
def mesh():
    from ncore.manifold import SphereMesh

    return SphereMesh.icosahedral(4)


@pytest.fixture(scope="session")
def ops(mesh):
    from ncore.manifold import ManifoldOperators

    return ManifoldOperators(mesh)


@pytest.fixture(scope="session")
def ops64(mesh):
    import torch

    from ncore.manifold import ManifoldOperators

    return ManifoldOperators(mesh, dtype=torch.float64)


@pytest.fixture(scope="session")
def core(ops):
    from ncore.dynamics import PressurePrimitiveEquations

    return PressurePrimitiveEquations(ops, LEVELS)
