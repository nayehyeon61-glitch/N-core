"""The steps with which the networks of the first panel learn: AdamW, or Muon for the kernels inside a network.

Muon (Jordan et al. 2024, https://kellerjordan.github.io/posts/muon/) steps along the orthogonal matrix nearest to the momentum:
every direction in which a layer can turn its input is taken with the same length, also those that the gradient hardly
shows, where Adam's steps lie nearly all in a few. A kernel [out, in, k, k] is read as the matrix [out, in · k · k]
(https://arxiv.org/abs/2610.07103: as good as the exact form for convolutions). U-Cast, a convolutional network for the
weather, learns faster with it and ends lower (https://arxiv.org/abs/2604.09041). What reads the inputs, the last layer and the
biases keep AdamW.
"""
from __future__ import annotations

import torch

# the polynomials whose chain takes every singular value in (0, 1] near 1 in five steps (Jordan et al. 2024)
A, B, C = 3.4445, -4.7750, 2.0315


def nearest_orthogonal(m, steps: int = 5):
    """The matrix [r, c] with the singular vectors of ``m`` and singular values near 1. The polynomials are taken on the smaller
    of the matrices m mᵀ and mᵀ m, so the long side enters only twice."""
    wide = m.shape[0] <= m.shape[1]
    x = m if wide else m.T
    x = x / (x.norm() + 1e-12)
    G = x @ x.T
    one, all_ = torch.eye(len(G), dtype=G.dtype, device=G.device), None
    for k in range(steps):
        p = A * one + B * G + C * G @ G
        all_ = p if all_ is None else p @ all_
        if k < steps - 1:
            G = p @ G @ p
    x = all_ @ x
    return x if wide else x.T


class Muon(torch.optim.Optimizer):
    """Groups with ``orthogonal`` step by Muon, the others by AdamW. An orthogonal step changes a weight by ``lr`` (rms), whatever the
    size of the matrix (as in https://arxiv.org/abs/2502.16982)."""

    def __init__(self, groups, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, orthogonal=False))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            (b1, b2), lr = g["betas"], g["lr"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                s, d = self.state[p], p.grad
                if not s:
                    s["step"], s["m"] = 0, torch.zeros_like(p)
                    if not g["orthogonal"]:
                        s["v"] = torch.zeros_like(p)
                s["step"] += 1
                p.mul_(1 - lr * g["weight_decay"])
                s["m"].lerp_(d, 1 - b1)
                if g["orthogonal"]:
                    x = d.lerp(s["m"], b1).movedim(1, -1)  # Nesterov's look ahead; the inputs last, as a kernel lies in the memory (their order does not matter)
                    u = nearest_orthogonal(x.flatten(1))
                    p.add_(u.view(x.shape).movedim(-1, 1), alpha=-lr * max(u.shape) ** 0.5)
                else:
                    s["v"].lerp_(d.square(), 1 - b2)
                    p.addcdiv_(s["m"], (s["v"] / (1 - b2 ** s["step"])).sqrt_().add_(g["eps"]), value=-lr / (1 - b1 ** s["step"]))


def paces(batch, epochs):
    """What a step sees in every epoch (``batch``: a number, or several, each for its part of the epochs), and how many times the schedule goes on
    after it: the size of the steps follows what has been seen, not the number of the steps."""
    sizes = [batch] if isinstance(batch, int) else batch
    sizes = [sizes[ep * len(sizes) // epochs] for ep in range(epochs)]
    return sizes, [b // min(sizes) for b in sizes]


def steps(net, kind: str, lr: float, decay: float, faster: float = 1.0):
    """The optimiser of ``net``: ``kind`` adamw or muon, whose orthogonal steps are ``faster`` than the others."""
    if kind == "adamw":
        return torch.optim.AdamW(net.parameters(), lr, weight_decay=decay)
    inside = [p for n, p in net.named_parameters() if p.ndim > 1 and not any(k in ("first", "last") for k in n.split("."))]
    known = {id(p) for p in inside}
    return Muon([{"params": inside, "orthogonal": True, "lr": faster * lr}, {"params": [p for p in net.parameters() if id(p) not in known]}], lr, weight_decay=decay)
