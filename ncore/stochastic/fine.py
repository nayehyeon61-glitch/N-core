"""The fine part: what the grid's fields hold beyond the state of the core (design.md §65.32 (9)).

The core lives on a mesh; what is handed out lives on the data's grid. A field x of an analysis is the state's own word for it
plus a rest that the mesh cannot hold, ρ(x) = x − D(E(x)) (E: grid → mesh, D: back). Until now a forecast carried the rest of its
start along unchanged: with the state of the next day exactly right the rms error was still 53 m²/s² in z500 and 0.54 K in T850,
40–50 % of the squared error of the first day. The rest is a part of the weather like any other, only that the core has no word
for it, so it is inferred (panel 1's task, from the coarse to the fine) and drawn:

    ρ′ of the day after = α_n ρ′ of the start + φ_n (the state's own word)′ + ε

with ′ the departure from the season of the place, a factor α_n and φ_n for every degree n of the harmonics on the grid and field
(α one more for what lies beyond them). α: what of the rest is still there a day later; φ: what the way over the mesh takes off
the scales that the mesh does hold, which is known and is put back. ε, what neither says, is taken from other days: what they
left, all fields and levels of one day together, so that the parts fit each other. There is one set for the end of the day, from
which the next day's start is made, and one for the mean of the day, which is handed out.

Putting back what a filter took is the approximate deconvolution of Stolz & Adams 1999 (Phys. Fluids 11, 1699); the draws are
a residual bootstrap.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
from torch import nn

from ncore.stochastic.panel import season

FIELDS = ("z", "t", "u", "v", "q", "sp")
SCALE = {"z": 100.0, "t": 1.0, "u": 1.0, "v": 1.0, "q": 1e-3, "sp": 100.0}  # the units the fine part is kept in


def stack(x: dict) -> torch.Tensor:
    """The fields [B, L, lat, lon] and sp [B, lat, lon] as channels [B, 5 L + 1, lat · lon] in the units of ``SCALE``."""
    return torch.cat([((x[k] if x[k].dim() == 4 else x[k][:, None]) / SCALE[k]).flatten(2) for k in FIELDS], 1).float()


def unstack(c: torch.Tensor, like: dict) -> dict:
    """The channels of ``stack`` as fields of the shape and type of ``like``."""
    out, i = {}, 0
    for k in FIELDS:
        n = like[k].shape[1] if like[k].dim() == 4 else 1
        out[k] = (c[:, i:i + n].to(like[k].dtype) * SCALE[k]).view_as(like[k])
        i += n
    return out


def harmonics(lat_deg, lon_deg, top: int = 31):
    """(to_coef [K, lat · lon], to_grid [lat · lon, K], degrees [K]) of the real harmonics up to ``top`` on the grid, by least
    squares with the area of the cells."""
    from ncore.manifold.face_spectral import real_sh
    la, lo = np.meshgrid(np.deg2rad(np.asarray(lat_deg, float)), np.deg2rad(np.asarray(lon_deg, float)), indexing="ij")
    Y, _, _, deg, _ = real_sh(top, (np.pi / 2 - la).ravel(), lo.ravel())
    w = np.cos(la).ravel() / np.cos(la).sum()
    A = Y.T @ (w[:, None] * Y)
    return np.linalg.solve(A + 1e-9 * np.eye(len(A)), (Y * w[:, None]).T), Y, np.asarray(deg)


class FinePart(nn.Module):
    """``forward(x, own, mean, end, doy)`` → (mean, end): the fields that a day hands out and those that the next day starts
    from, with the fine part of the start ``x`` replaced by what is known of theirs, and for every member a draw of the rest.

    ``x``: the fields the day started from; ``own``: the state's own word for them; ``mean``, ``end``: what the core made of the
    day on the grid with the fine part of the start carried along; ``doy``: the day of the year of the start. ``file``: what
    ``scripts/topo/fine_part.py fit`` keeps; beside it NAME_left.npy, what every day of the fit left [T, 2, C, lat · lon].
    ``draw``: False, no draws, the members share what is known. ``pi``: the Π field, whose random generator and number of
    members are used; the draws of the members of an initial state sum to zero."""

    def __init__(self, pi, file: str, draw: bool = True, window: int = 30):
        super().__init__()
        ck = torch.load(file, map_location="cpu", weights_only=False)
        self.pi, self.draw, self.window = [pi], bool(draw), int(window)  # in a list: the Π field is the core's module
        to_coef, to_grid, deg = harmonics(ck["lat"], ck["lon"], ck["top"])
        reg = lambda k, v: self.register_buffer(k, torch.as_tensor(np.asarray(v)).float(), persistent=False)  # noqa: E731
        reg("to_coef", to_coef.T)
        reg("to_grid", to_grid.T)
        for k in ("mean", "end"):  # of the day: the season of the fine part and of the state's own word, the factors
            reg(f"rest_{k}", ck["rest"][k])
            reg(f"own_{k}", ck["own"][k])
            reg(f"alpha_{k}", np.asarray(ck["alpha"][k])[:, deg])
            reg(f"phi_{k}", np.asarray(ck["phi"][k])[:, deg])
            reg(f"beyond_{k}", np.asarray(ck["beyond"][k])[None, :, None])
        reg("rest_start", ck["rest"]["start"])
        self.left = np.load(os.path.splitext(file)[0] + "_left.npy", mmap_mode="r") if self.draw else None
        self.days = np.asarray(ck["doy"])  # of the starts of the days in ``left``

    def _draws(self, doy: torch.Tensor):
        """[B, 2, C, lat · lon]: for every member what one of the days of the fit left, not farther from the date than the
        window; the members of an initial state get different days, and their sum is zero."""
        pi, B = self.pi[0], len(doy)
        M = int(pi.members) if B % int(pi.members) == 0 else 1
        out = []
        for d in doy[::M].tolist():
            near = np.where(np.abs((self.days - d + 182) % 365 - 182) <= self.window)[0]
            pick = near[torch.randperm(len(near), generator=pi.generator)[:M].numpy()]
            e = torch.from_numpy(np.stack([np.asarray(self.left[i], np.float32) for i in pick]))
            out.append((e - e.mean(0)) * math.sqrt(M / (M - 1)) if M > 1 else e)
        return torch.cat(out)

    @torch.no_grad()
    def forward(self, x: dict, own: dict, mean: dict, end: dict, doy: torch.Tensor, random: bool = True):
        S = torch.from_numpy(season(doy.cpu().numpy()))
        T = torch.from_numpy(season((doy.cpu().numpy() + 1) % 365))
        at = lambda c, s: torch.tensordot(s, c, 1)  # noqa: E731
        rest = stack(x) - stack(own)
        a = rest - at(self.rest_start, S)
        c = a @ self.to_coef
        beyond = a - c @ self.to_grid
        e = self._draws(doy) if self.draw and random else None
        out = []
        for i, (k, y) in enumerate((("mean", mean), ("end", end))):
            word = stack(y) - rest  # the state's own
            w = (word - at(getattr(self, f"own_{k}"), T)) @ self.to_coef
            new = at(getattr(self, f"rest_{k}"), T) + (getattr(self, f"alpha_{k}") * c + getattr(self, f"phi_{k}") * w) @ self.to_grid + getattr(self, f"beyond_{k}") * beyond
            f = unstack(word + new + (0 if e is None else e[:, i]), y)
            f["q"] = f["q"].clamp_min(0)
            out.append({**y, **f})
        return out[0], out[1]
