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


# ---------------------------------------------------------------------- the + version at 1.5° (test_plus_*.py)
def smooth(sphere, n, g, power=2.0):
    """[n, C, H, W]: maps that are balanced in nothing, but smooth and with winds that a sphere can have."""
    from ncore.plus.closure import Coefficients
    from ncore.plus.store import C

    f = Coefficients(sphere)
    return f.grid(sphere.draw(n, C, generator=g) * (sphere.degree + 3.0) ** -power)


@pytest.fixture(scope="session")
def plus_sphere():
    from ncore.plus.sphere import Harmonics
    from ncore.plus.store import H, W

    return Harmonics(H, W, H - 1)


@pytest.fixture(scope="session")
def plus_root(tmp_path_factory, plus_sphere):
    """(directory, times, states) of a made-up year: 20 states in a row, 16 of them with a need that is a tenth of the truth's own departure at
    every degree above 20, and a standing map."""
    import torch

    from ncore.plus.closure import DAY, Coefficients
    from ncore.plus.store import C, H, Store, Units, W, first_of

    d, g, sphere = str(tmp_path_factory.mktemp("store")), torch.Generator().manual_seed(0), plus_sphere
    st, unit = Store(d), np.linspace(1, 3, C).astype(np.float32)
    np.savez(st.path("norm.npz"), centre=np.full((C, H, W), 5.0, np.float32), unit=unit)
    np.savez(st.path("fixed.npz"), **{n: np.zeros((H, W), np.float32) for n in ("orography", "land", "spread")})
    np.save(st.path("need_unit.npy"), 0.1 * unit)
    ks = np.arange(20) + first_of(2015) + 40
    x = smooth(sphere, len(ks), g)
    x = x / x.std()
    st.create("state", 2015)
    st.write("state", ks, x.numpy().astype(np.float16))
    st.mark("state", ks)
    u, f = Units(d), Coefficients(sphere)
    standing = 0.05 * u.unit * smooth(sphere, 1, g)[0]
    states = u.state(torch.from_numpy(st.read("state", ks)))
    need = f.grid(f(states[DAY:] - states.mean(0)) * (sphere.degree >= 20)) * -0.1 + standing
    st.create("need", 2015)
    st.write("need", ks[:-DAY], u.pack(need).numpy())
    st.mark("need", ks[:-DAY])
    torch.save(torch.cat([states.mean(0)[None], torch.zeros(4, C, H, W)]).expand(4, 5, C, H, W).clone(), st.path("climate.pt"))
    return d, ks, x
