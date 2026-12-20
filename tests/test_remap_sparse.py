"""The sparse form of the bilinear grid ↔ mesh remap (large grids, design.md §63) holds the dense form's weights."""
import numpy as np
import torch

from ncore.manifold.mesh import SphereMesh
from ncore.manifold.remap import LatLonRemap


def test_sparse_remap_equals_the_dense_one():
    mesh = SphereMesh.icosahedral(3)
    lat = np.linspace(-87.1875, 87.1875, 32)
    lon = np.arange(64) * 5.625
    dense = LatLonRemap(mesh, lat, lon)
    sparse = LatLonRemap(mesh, lat, lon, sparse_above=0)
    assert not dense.sparse and sparse.sparse
    assert torch.allclose(sparse.to_mesh_S.to_dense(), dense.to_mesh_T.T, atol=1e-6)
    assert torch.allclose(sparse.to_grid_S.to_dense(), dense.to_grid_T.T, atol=1e-6)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 5, 32, 64, generator=g)
    xm = dense.scalar_to_mesh(x)
    assert torch.allclose(sparse.scalar_to_mesh(x), xm, atol=1e-5)
    assert torch.allclose(sparse.scalar_to_grid(xm), dense.scalar_to_grid(xm), atol=1e-5)
    u, v = torch.randn(2, 5, 32, 64, generator=g), torch.randn(2, 5, 32, 64, generator=g)
    w = dense.vector_to_mesh(u, v)
    assert torch.allclose(sparse.vector_to_mesh(u, v), w, atol=1e-5)
    for a, b in zip(sparse.vector_to_grid(w), dense.vector_to_grid(w)):
        assert torch.allclose(a, b, atol=1e-5)


def test_factored_face_spectral_remap_equals_the_dense_one():
    from ncore.manifold.face_spectral import FaceSpectralRemap

    mesh = SphereMesh.icosahedral(3)
    lat = np.linspace(-87.1875, 87.1875, 32)
    lon = np.arange(64) * 5.625
    dense = FaceSpectralRemap(mesh, lat, lon, nmax=12, stokes=True, dtype=torch.float64)
    lean = FaceSpectralRemap(mesh, lat, lon, nmax=12, stokes=True, dtype=torch.float64, lean_above=0)
    assert not dense.lean and lean.lean

    def close(a, b):
        return float((a - b).abs().max()) <= 1e-7 * float(b.abs().max())

    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 32, 64, generator=g, dtype=torch.float64)
    u, v = (torch.randn(2, 3, 32, 64, generator=g, dtype=torch.float64) for _ in range(2))
    xm = dense.scalar_to_mesh(x)
    assert close(lean.scalar_to_mesh(x), xm)
    assert close(lean.scalar_to_grid(xm), dense.scalar_to_grid(xm))
    assert close(lean.scalar_to_crossings(x), dense.scalar_to_crossings(x))
    for a, b in zip(lean.winds_to_mesh(u, v), dense.winds_to_mesh(u, v)):
        assert close(a, b)
    z, d = dense.winds_to_mesh(u, v)
    for a, b in zip(lean.vortdiv_to_grid(z, d), dense.vortdiv_to_grid(z, d)):
        assert close(a, b)
    for a, b in zip(lean.winds_to_edges(u, v), dense.winds_to_edges(u, v)):
        assert close(a, b)
