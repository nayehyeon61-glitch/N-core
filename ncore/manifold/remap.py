"""Linear maps between the ERA5 lat-lon grid and the manifold mesh (precomputed sparse weights).

* ``latlon → mesh``: bilinear in (lat, lon), periodic in longitude; beyond the outermost latitude
  rows the field is continued to the pole by the row's zonal mean. Vectors are remapped through
  their Cartesian components (smooth across the poles) and projected on the target tangent plane.
* ``mesh → latlon``: piecewise-linear (barycentric) evaluation — the same P1 space the solver uses.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ncore.manifold.mesh import SphereMesh


def _bilinear_weights(lat_grid, lon_grid, lat_pts, lon_pts):
    """Rows: target points; columns: grid cells flattened (lat-major) + 2 pole pseudo-points."""
    H, W = len(lat_grid), len(lon_grid)
    lat_ext = np.concatenate([[-np.pi / 2], lat_grid, [np.pi / 2]])
    dlon = lon_grid[1] - lon_grid[0]
    rows, cols, vals = [], [], []
    for p, (la, lo) in enumerate(zip(lat_pts, lon_pts)):
        i = np.clip(np.searchsorted(lat_ext, la) - 1, 0, H)
        width = lat_ext[i + 1] - lat_ext[i]
        # a grid that already has a pole row makes the pseudo-pole interval zero-width: use the real row
        t = (la - lat_ext[i]) / width if width > 0 else (1.0 if i == 0 else 0.0)
        x = ((lo - lon_grid[0]) % (2 * np.pi)) / dlon
        j0 = int(np.floor(x)) % W
        s = x - np.floor(x)
        j1 = (j0 + 1) % W
        for ii, wi in ((i, 1 - t), (i + 1, t)):
            if ii == 0:  # south pole pseudo-point
                rows.append(p), cols.append(H * W), vals.append(wi)
            elif ii == H + 1:
                rows.append(p), cols.append(H * W + 1), vals.append(wi)
            else:
                r = ii - 1
                rows += [p, p]
                cols += [r * W + j0, r * W + j1]
                vals += [wi * (1 - s), wi * s]
    return np.array(rows), np.array(cols), np.array(vals)


class LatLonRemap(nn.Module):
    """Remap [..., H, W] lat-lon fields (south→north, lon from ``lon0`` eastward) to/from the mesh."""

    def __init__(self, mesh: SphereMesh, lat_deg: np.ndarray, lon_deg: np.ndarray, dtype=torch.float32):
        super().__init__()
        lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
        H, W = len(lat), len(lon)
        if not np.all(np.diff(lat) > 0):
            raise ValueError("latitudes must be increasing (south → north); flip the grid before remapping")
        V = mesh.n_vertices
        # latlon (+2 poles) → mesh
        r, c, v = _bilinear_weights(lat, lon, mesh.lat, mesh.lon)
        A = np.zeros((V, H * W + 2))
        np.add.at(A, (r, c), v)
        # pole pseudo-points = zonal mean of the outermost rows
        E = np.zeros((H * W + 2, H * W))
        E[: H * W] = np.eye(H * W)
        E[H * W, :W] = 1 / W
        E[H * W + 1, (H - 1) * W :] = 1 / W
        to_mesh = A @ E  # [V, HW]
        # mesh → latlon (barycentric)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
        to_grid = np.zeros((H * W, V))
        xyz = mesh.xyz / mesh.radius
        p0, p1, p2 = xyz[mesh.faces[:, 0]], xyz[mesh.faces[:, 1]], xyz[mesh.faces[:, 2]]
        e1, e2 = p1 - p0, p2 - p0
        for k, r in enumerate(pts):
            # ray r·t hits plane p0 + s e1 + w e2  (Möller–Trumbore)
            h = np.cross(r, e2)
            det = np.einsum("fi,fi->f", e1, h)
            inv = 1 / det
            sv = -p0
            s = np.einsum("fi,fi->f", sv, h) * inv
            q = np.cross(sv, e1)
            w = np.einsum("i,fi->f", r, q) * inv
            t = np.einsum("fi,fi->f", e2, q) * inv
            ok = (s >= -1e-12) & (w >= -1e-12) & (s + w <= 1 + 1e-12) & (t > 0)
            fi = np.flatnonzero(ok)[0]
            b = np.array([1 - s[fi] - w[fi], s[fi], w[fi]])
            to_grid[k, mesh.faces[fi]] = b / b.sum()
        self.H, self.W = H, W
        self.register_buffer("to_mesh_T", torch.as_tensor(to_mesh.T, dtype=dtype), persistent=False)
        self.register_buffer("to_grid_T", torch.as_tensor(to_grid.T, dtype=dtype), persistent=False)
        east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
        north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
        self.register_buffer("g_east", torch.as_tensor(east.reshape(-1, 3), dtype=dtype), persistent=False)
        self.register_buffer("g_north", torch.as_tensor(north.reshape(-1, 3), dtype=dtype), persistent=False)

    def scalar_to_mesh(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(-2) @ self.to_mesh_T

    def scalar_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.to_grid_T).unflatten(-1, (self.H, self.W))

    def vector_to_mesh(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Grid (east, north) → Cartesian vectors at mesh vertices [..., V, 3] (not yet projected)."""
        xyz = u.flatten(-2).unsqueeze(-1) * self.g_east + v.flatten(-2).unsqueeze(-1) * self.g_north
        return (xyz.movedim(-1, 0) @ self.to_mesh_T).movedim(0, -1)

    def vector_to_grid(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = (xyz.movedim(-1, 0) @ self.to_grid_T).movedim(0, -1)
        u = (g * self.g_east).sum(-1).unflatten(-1, (self.H, self.W))
        v = (g * self.g_north).sum(-1).unflatten(-1, (self.H, self.W))
        return u, v
