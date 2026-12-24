"""What is created, with a covariance of its rows for every place and every band of scales.

One covariance per degree for the whole globe says that the wind at two heights, or the air of a deep layer and the surface pressure below
it, err together in the same way in a storm track, over a heated continent and in the trade winds. They do not: the errors of the storm
tracks reach through the whole depth of the air, those of the tropics do not, and the heights of 500 hPa hang on it. Data assimilation knows
the same of its background errors, and this is close to the form it found for them (Fisher 2004, 2006, "wavelet J_b" of the ECMWF): a
field is split into bands of degrees that overlap, and every band has a covariance of its own at every place:

    g = r ⊙ Σ_j [Σ_k s_k(x) L_jk] · ψ_j h,      Σ_j ψ_j(n)² = 1,   Σ_k s_k(x) = 1,   L_jk L_jkᵀ = C_jk.

``h`` are white numbers in the modes of the mesh, ``s_k`` hats around K places that are spread over the sphere (the points of a
coarser icosahedral mesh), and r(row, n) brings every row back to the variance that it has in every degree. J_b filters once more
behind the covariance, because it has to be symmetric; a draw does not, and without that filter the rows go together at every place
exactly as they should, whatever the bands (with it a band can follow the places only as closely as it is wide)."""
from __future__ import annotations

import numpy as np
import torch

KNOTS = (1, 6, 13, 25)


def bands(N: int, knots=KNOTS) -> np.ndarray:
    """ψ [J, N + 1]: ψ_j² are the hat functions between the ``knots``; the degrees beyond the last knot are a band of their own."""
    knots, n = [k for k in knots if k <= N], np.arange(N + 1)
    psi = [np.sqrt(np.interp(n, knots, np.eye(len(knots))[j])) * ((n >= knots[0]) & (n <= knots[-1])) for j in range(len(knots))]
    return np.stack(psi + ([(n > knots[-1]).astype(float)] if N > knots[-1] else []))


def around(xyz: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """(cells [K, m], share [K, m]): the points of the mesh around each of its first K points and their hats, which sum to one at every
    point of the mesh; a place with fewer points than m is filled up with zeros."""
    apart = lambda a, b: np.arccos(np.clip(a @ b.T, -1, 1))  # noqa: E731
    near = np.sort(apart(xyz[:K], xyz[:K]), 1)[:, 1:6]
    s = np.clip(1 - apart(xyz[:K], xyz) / (1.25 * near.mean()), 0, None) ** 2
    if not (s.sum(0) > 0).all():
        raise ValueError(f"the first {K} points of the mesh do not cover the sphere")
    s /= s.sum(0)
    cells = np.argsort(-s, 1, kind="stable")[:, :(s > 0).sum(1).max()]
    return cells, np.take_along_axis(s, cells, 1)


class Places:
    """White numbers [B, R, M] → draws [B, R, M]. ``law``: what ``fit`` gives: "L" [J, K, R, R], "psi", "cells", "share", "scale" [R, N + 1]."""

    def __init__(self, law: dict, inv, fwd, deg):
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))  # noqa: E731
        inv, fwd, deg = t(inv), t(fwd), np.asarray(deg)
        self.cells, self.share, self.scale = torch.as_tensor(np.asarray(law["cells"])).long(), t(law["share"]), t(law["scale"])[:, deg]
        self.bands = []
        for psi, L in zip(np.asarray(law["psi"]), t(law["L"])):
            on = torch.as_tensor(np.where(psi[deg] > 0)[0])
            p = t(psi[deg])[on]
            self.bands.append((on, inv[on] * p[:, None], L))
        self.fwd = fwd

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        (B, R, _), (K, m) = h.shape, self.cells.shape
        g = torch.zeros(K, R, B, m)
        for on, to, L in self.bands:
            x = (h[..., on] @ to)[:, :, self.cells].permute(2, 1, 0, 3).reshape(K, R, B * m)
            g += torch.bmm(L, x).reshape(K, R, B, m)
        g = (g * self.share[:, None, None]).permute(2, 1, 0, 3).reshape(B, R, K * m)
        return (torch.zeros(B, R, self.fwd.shape[0]).index_add_(2, self.cells.reshape(-1), g) @ self.fwd) * self.scale


def fit(rows, days: np.ndarray, xyz: np.ndarray, inv, fwd, deg, K: int = 162, knots=KNOTS, lean: float = 2e4, draws: int = 1200, rounds: int = 1) -> dict:
    """The law of the rows ``rows(i)`` [n, R, M] of the ``days``. Every place leans on the mean of its latitude (15° wide) as if that were
    worth ``lean`` numbers of every row: the fewer modes a band has, the less a place alone knows (on the unseen days of 2017 the best
    share of the latitude's law, for 487 days, is .8 for n 1–3, .5 for 2–7, .2 for 5–12 and none from 9 on). The hats and the bands blur
    what is seen from place to place, so ``draws`` of the law are looked at as the rows were, and every row of L_jk is brought to the
    variance that its row has in that band at that place, in so many ``rounds``."""
    inv, fwd, deg = np.asarray(inv, np.float32), np.asarray(fwd, np.float32), np.asarray(deg)
    psi, (cells, share), V, size = bands(int(deg.max()), knots), around(xyz, K), inv.shape[1], np.bincount(deg)
    t = lambda x: torch.from_numpy(np.asarray(x, np.float32))  # noqa: E731
    power = lambda x: np.stack([(x[..., deg == n].astype(np.float64) ** 2).sum((0, 2)) for n in range(len(size))], 1) / size  # noqa: E731
    to_one = lambda p: np.where(p > 0, 1 / np.sqrt(np.where(p > 0, p, 1)), 0.0)  # noqa: E731
    to = []  # of every band its modes and what makes them fields, of variance one where the modes are white
    for q in psi:
        on = np.where(q[deg] > 0)[0]
        b = inv[on] * q[deg][on, None]
        to.append((on, t(b / np.sqrt((b**2).sum(0).mean()))))
    area, lat, mids = t(fwd[:, 0] / fwd[:, 0].sum()), np.rad2deg(np.arcsin(np.clip(xyz[:, 2], -1, 1))), np.arange(-82.5, 90, 15.0)
    mean = lambda s: s * area / (s @ area)[:, None]  # noqa: E731  what takes the mean under the hats s [k, V]
    near = mean(torch.zeros(K, V).scatter_add_(1, torch.from_numpy(cells), t(share)))
    belt = t(np.stack([np.interp(lat, mids, e) for e in np.eye(len(mids))]))

    chunks = np.array_split(days, -(-len(days) // 32))
    p = sum(power(rows(i)) for i in chunks) / len(days)
    R, unit = len(p), to_one(p)[:, deg]
    seen = [torch.zeros(V, R, R) for _ in psi]
    for i in chunks:
        w = t(rows(i) * unit)
        for F, (on, b) in zip(seen, to):
            y = (w[..., on] @ b).permute(2, 1, 0)
            F.baddbmm_(y, y.transpose(1, 2), alpha=1 / len(days))
    L, there = [], []
    for F, q in zip(seen, psi):
        F, a = F.reshape(V, -1), lean / (lean + len(days) * float((q[deg] ** 2).sum()))
        C = (near @ ((1 - a) * F + a * (belt.T @ (mean(belt) @ F)))).reshape(K, R, R)
        there.append(C.diagonal(dim1=1, dim2=2))
        L.append(torch.linalg.cholesky(C.double() + 1e-5 * torch.eye(R)).float())
    law, rng = {"L": torch.stack(L).numpy(), "psi": psi, "cells": cells, "share": share.astype(np.float32)}, torch.Generator().manual_seed(0)
    for k in range(rounds + 1):
        draw = Places({**law, "scale": np.ones_like(p)}, inv, fwd, deg)
        x = [draw(torch.randn(16, R, len(deg), generator=rng)) for _ in range(-(-draws // 16))]
        unit = to_one(sum(power(v.numpy()) for v in x) / (16 * len(x)))
        for j, (on, b) in enumerate(to if k < rounds else []):
            v = sum((((v * t(unit)[:, deg])[..., on] @ b) ** 2).sum(0) for v in x) / (16 * len(x))  # [R, V]
            law["L"][j] *= (there[j] / (near @ v.T).clamp(min=1e-6)).sqrt().clamp(0.5, 2)[:, :, None].numpy()
    return {**law, "scale": (unit * np.sqrt(p)).astype(np.float32)}
