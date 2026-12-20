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

    def __init__(self, mesh: SphereMesh, lat_deg: np.ndarray, lon_deg: np.ndarray, dtype=torch.float32,
                 sparse_above: int = 2**26):
        super().__init__()
        lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
        H, W = len(lat), len(lon)
        if not np.all(np.diff(lat) > 0):
            raise ValueError("latitudes must be increasing (south → north); flip the grid before remapping")
        V = mesh.n_vertices
        self.H, self.W = H, W
        # Dense [V, HW] matrices up to the sizes the core has run with (the 5.625° grid on mesh level 4 is 5·10⁶
        # entries, and its numbers stay bit for bit); above that (the 1.5° grid: 28 560 points) the same weights as
        # sparse matrices: bilinear rows hold 4 entries, barycentric rows 3, and the dense build alone took 6 GB
        self.sparse = H * W * V > sparse_above
        if not self.sparse:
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
            self.register_buffer("to_mesh_T", torch.as_tensor(to_mesh.T, dtype=dtype), persistent=False)
            self.register_buffer("to_grid_T", torch.as_tensor(to_grid.T, dtype=dtype), persistent=False)
        else:
            import scipy.sparse as sp

            r, c, v = _bilinear_weights(lat, lon, mesh.lat, mesh.lon)
            south, north = c == H * W, c == H * W + 1
            inner = ~(south | north)
            rr, cc, vv = [r[inner]], [c[inner]], [v[inner]]
            for sel, first in ((south, 0), (north, (H - 1) * W)):  # pole pseudo-point = zonal mean of that row
                rr.append(np.repeat(r[sel], W))
                cc.append(np.tile(first + np.arange(W), int(sel.sum())))
                vv.append(np.repeat(v[sel] / W, W))
            to_mesh = sp.coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                                    shape=(V, H * W)).tocsr()
            la, lo = np.meshgrid(lat, lon, indexing="ij")
            pts = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
            xyz = mesh.xyz / mesh.radius
            # the face under a grid point is one of the faces around its nearest vertices
            from scipy.spatial import cKDTree

            around = [[] for _ in range(V)]
            for f, tri in enumerate(mesh.faces):
                for i in tri:
                    around[i].append(f)
            _, near = cKDTree(xyz).query(pts, k=3)
            gr, gc, gv = [], [], []
            for k, rdir in enumerate(pts):
                cand = np.unique(np.concatenate([around[i] for i in near[k]]))
                p0, p1, p2 = (xyz[mesh.faces[cand, j]] for j in range(3))
                e1, e2 = p1 - p0, p2 - p0
                h = np.cross(rdir, e2)
                inv = 1 / np.einsum("fi,fi->f", e1, h)
                sv = -p0
                sb = np.einsum("fi,fi->f", sv, h) * inv
                q = np.cross(sv, e1)
                wb = np.einsum("i,fi->f", rdir, q) * inv
                tb = np.einsum("fi,fi->f", e2, q) * inv
                ok = np.flatnonzero((sb >= -1e-12) & (wb >= -1e-12) & (sb + wb <= 1 + 1e-12) & (tb > 0))
                if not len(ok):
                    raise RuntimeError(f"no face under grid point {k}")
                fi = ok[0]
                bary = np.array([1 - sb[fi] - wb[fi], sb[fi], wb[fi]])
                gr += [k, k, k]
                gc += list(mesh.faces[cand[fi]])
                gv += list(bary / bary.sum())
            to_grid = sp.coo_matrix((gv, (gr, gc)), shape=(H * W, V)).tocsr()

            def st(m):
                m = m.tocoo()
                return torch.sparse_coo_tensor(np.stack([m.row, m.col]), torch.as_tensor(m.data, dtype=dtype),
                                               m.shape).coalesce()

            self.register_buffer("to_mesh_S", st(to_mesh), persistent=False)
            self.register_buffer("to_grid_S", st(to_grid), persistent=False)
        east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], -1)
        north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], -1)
        self.register_buffer("g_east", torch.as_tensor(east.reshape(-1, 3), dtype=dtype), persistent=False)
        self.register_buffer("g_north", torch.as_tensor(north.reshape(-1, 3), dtype=dtype), persistent=False)

    def _mul(self, x: torch.Tensor, to: str) -> torch.Tensor:
        """x [..., N_in] through the grid → mesh ("mesh") or mesh → grid ("grid") weights, [..., N_out]."""
        if not self.sparse:
            return x @ (self.to_mesh_T if to == "mesh" else self.to_grid_T)
        m = self.to_mesh_S if to == "mesh" else self.to_grid_S
        y = torch.sparse.mm(m, x.reshape(-1, x.shape[-1]).T.to(m.dtype)).T
        return y.reshape(*x.shape[:-1], m.shape[0]).to(x.dtype)

    def scalar_to_mesh(self, x: torch.Tensor) -> torch.Tensor:
        return self._mul(x.flatten(-2), "mesh")

    def scalar_to_grid(self, x: torch.Tensor) -> torch.Tensor:
        return self._mul(x, "grid").unflatten(-1, (self.H, self.W))

    def vector_to_mesh(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Grid (east, north) → Cartesian vectors at mesh vertices [..., V, 3] (not yet projected)."""
        xyz = u.flatten(-2).unsqueeze(-1) * self.g_east + v.flatten(-2).unsqueeze(-1) * self.g_north
        return self._mul(xyz.movedim(-1, 0), "mesh").movedim(0, -1)

    def vector_to_grid(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = self._mul(xyz.movedim(-1, 0), "grid").movedim(0, -1)
        u = (g * self.g_east).sum(-1).unflatten(-1, (self.H, self.W))
        v = (g * self.g_north).sum(-1).unflatten(-1, (self.H, self.W))
        return u, v
