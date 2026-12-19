"""Conditional Edit Flow over expression tokens (Havasi et al. 2025, arXiv:2506.09018; EditFlowSR-style editing).

A continuous-time Markov chain on variable-length token sequences with insert / delete / substitute moves. The model
reads the current sequence x_s, the generation time s ∈ [0, 1] (not the forecast time) and a condition vector (the
residual summary and the target unit) and returns per position deletion and substitution rates with a token
distribution, and per gap an insertion rate with a token distribution.

Training (the Edit Flow objective with an aligned coupling): x0 (random tokens or a corrupted / drafted expression) and
x1 (the answer) are aligned into z0, z1 of equal length with blanks ε; z_s takes z1's entry with probability κ(s) per
column; x_s = z_s without blanks; the loss is Σ rates − κ̇/(1 − κ) Σ_{columns with z_s ≠ z1} log(rate of the edit
that moves z_s toward z1 × its token probability).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from ncore.discovery.grammar import VOCAB

PAD, BOS = len(VOCAB), len(VOCAB) + 1
NV = len(VOCAB)
EPS = -1  # the blank in alignments


def align(a: list[int], b: list[int]) -> tuple[list[int], list[int]]:
    """Minimum-edit alignment of a and b into equal-length columns (EPS for gaps), no EPS–EPS column."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    za, zb, i, j = [], [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            za.append(a[i - 1]); zb.append(b[j - 1]); i -= 1; j -= 1  # noqa: E702
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            za.append(a[i - 1]); zb.append(EPS); i -= 1  # noqa: E702
        else:
            za.append(EPS); zb.append(b[j - 1]); j -= 1  # noqa: E702
    return za[::-1], zb[::-1]


def kappa(s):
    return 1 - (1 - s) ** 2  # κ(0) = 0, κ(1) = 1


def kappa_rate(s):
    return 2 / (1 - s).clamp_min(1e-3)  # κ̇ / (1 − κ) = 2(1 − s)/(1 − s)² = 2/(1 − s)


class EditFlowNet(nn.Module):
    def __init__(self, n_cond: int, d: int = 128, layers: int = 3, heads: int = 4, max_len: int = 40):
        super().__init__()
        self.tok = nn.Embedding(NV + 2, d)
        self.pos = nn.Embedding(max_len + 2, d)
        self.cond = nn.Sequential(nn.Linear(n_cond + 16, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(enc, layers)
        self.tok_head = nn.Linear(d, 2 + NV)  # λ_del, λ_sub, Q_sub
        self.gap_head = nn.Linear(2 * d, 1 + NV)  # λ_ins, Q_ins
        self.max_len = max_len

    @staticmethod
    def time_feat(s):
        f = torch.arange(8, dtype=torch.float32)
        ang = s[:, None] * (2.0 ** f)[None] * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], -1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, s: torch.Tensor, cond: torch.Tensor):
        """x [B, N] tokens (PAD beyond each length), mask [B, N] valid; returns per-token (λ_del, λ_sub, logQ_sub)
        [B, N], [B, N], [B, N, NV] and per-gap (λ_ins, logQ_ins) [B, N+1], [B, N+1, NV]."""
        B, N = x.shape
        c = self.cond(torch.cat([cond, self.time_feat(s)], -1))[:, None]  # [B, 1, d]
        bos = torch.full((B, 1), BOS, dtype=torch.long)
        xx = torch.cat([bos, x], 1)
        h = self.tok(xx) + self.pos(torch.arange(N + 1))[None] + c
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool), mask], 1)
        h = self.body(h, src_key_padding_mask=~m)
        ht = self.tok_head(h[:, 1:])
        lam_del = nn.functional.softplus(ht[..., 0])
        lam_sub = nn.functional.softplus(ht[..., 1])
        lq_sub = torch.log_softmax(ht[..., 2:], -1)
        # gap g sits between token g−1 and g (g = 0 after BOS, g = len after the last token)
        right = torch.cat([h[:, 1:], torch.zeros_like(h[:, :1])], 1)
        hg = self.gap_head(torch.cat([h, right], -1))
        lam_ins = nn.functional.softplus(hg[..., 0])
        lq_ins = torch.log_softmax(hg[..., 1:], -1)
        return lam_del, lam_sub, lq_sub, lam_ins, lq_ins


def batch_loss(net: EditFlowNet, pairs: list[tuple[list[int], list[int]]], cond: torch.Tensor,
               rng: np.random.Generator) -> torch.Tensor:
    B = len(pairs)
    s = torch.tensor(rng.uniform(0, 0.999, B), dtype=torch.float32)
    k = kappa(s).numpy()
    xs, targets = [], []
    for b, (x0, x1) in enumerate(pairs):
        z0, z1 = align(x0, x1)
        take = rng.random(len(z0)) < k[b]
        zt = [z1[i] if take[i] else z0[i] for i in range(len(z0))]
        x, edits, pos = [], [], 0  # pos = number of tokens of x_s before this column
        for i in range(len(zt)):
            a, t = zt[i], z1[i]
            if a != EPS:
                x.append(a)
            if a == t:
                if a != EPS:
                    pos += 1
                continue
            if a == EPS:
                edits.append(("ins", pos, t))
            elif t == EPS:
                edits.append(("del", pos, None)); pos += 1  # noqa: E702
            else:
                edits.append(("sub", pos, t)); pos += 1  # noqa: E702
        xs.append(x[: net.max_len])
        targets.append(edits)
    N = max(1, max(len(x) for x in xs))
    X = torch.full((B, N), PAD, dtype=torch.long)
    M = torch.zeros(B, N, dtype=torch.bool)
    for b, x in enumerate(xs):
        X[b, : len(x)] = torch.tensor(x, dtype=torch.long)
        M[b, : len(x)] = True
    ld, ls, lqs, li, lqi = net(X, M, s, cond)
    total = (ld + ls).masked_fill(~M, 0).sum(1)
    gm = torch.cat([torch.ones(B, 1, dtype=torch.bool), M], 1)
    total = total + li.masked_fill(~gm, 0).sum(1)
    w = kappa_rate(s)
    logp = torch.zeros(B)
    for b, edits in enumerate(targets):
        for kind, p, t in edits:
            if p > N or (kind != "ins" and p >= N):
                continue
            if kind == "ins":
                logp[b] = logp[b] + torch.log(li[b, p] + 1e-8) + lqi[b, p, t]
            elif kind == "del":
                logp[b] = logp[b] + torch.log(ld[b, p] + 1e-8)
            else:
                logp[b] = logp[b] + torch.log(ls[b, p] + 1e-8) + lqs[b, p, t]
    return (total - w * logp).mean()


@torch.no_grad()
def sample(net: EditFlowNet, x0: list[int], cond: torch.Tensor, rng: torch.Generator, s0: float = 0.0,
           steps: int = 40, max_len: int = 30) -> list[int]:
    """Euler simulation of the edit CTMC from x0 at time s0 to s = 1 (each move with probability rate·h, capped)."""
    x = list(x0)
    ts = torch.linspace(s0, 1.0, steps + 1)
    for i in range(steps):
        s, h = float(ts[i]), float(ts[i + 1] - ts[i])
        N = max(1, len(x))
        X = torch.full((1, N), PAD, dtype=torch.long)
        M = torch.zeros(1, N, dtype=torch.bool)
        if x:
            X[0, : len(x)] = torch.tensor(x)
            M[0, : len(x)] = True
        ld, ls, lqs, li, lqi = net(X, M, torch.tensor([s]), cond[None])
        new = []
        u = torch.rand(len(x) + 1, 3, generator=rng)
        for g in range(len(x) + 1):
            if float(u[g, 0]) < min(1.0, h * float(li[0, g])):
                new.append(int(torch.multinomial(lqi[0, g].exp(), 1, generator=rng)))
            if g < len(x):
                pd, ps = h * float(ld[0, g]), h * float(ls[0, g])
                tot = pd + ps
                if float(u[g, 1]) < min(1.0, tot):
                    if float(u[g, 2]) * tot < pd:
                        continue  # deleted
                    new.append(int(torch.multinomial(lqs[0, g].exp(), 1, generator=rng)))
                else:
                    new.append(x[g])
        x = new[:max_len]
    return x


def ids(tokens: list[str]) -> list[int]:
    return [VOCAB.index(t) for t in tokens]


def toks(ids_: list[int]) -> list[str]:
    return [VOCAB[i] for i in ids_ if 0 <= i < NV]


def corrupt(x1: list[int], rng: np.random.Generator, n_edits: int | None = None) -> list[int]:
    """A corrupted draft: term deletion (drop a random subtree span), token substitution, spurious insertion."""
    x = list(x1)
    n_edits = int(rng.integers(1, 4)) if n_edits is None else n_edits
    for _ in range(n_edits):
        r = rng.random()
        if r < 0.35 and len(x) > 1:
            i = int(rng.integers(len(x)))
            j = min(len(x), i + int(rng.integers(1, 4)))
            del x[i:j]
        elif r < 0.7 and x:
            x[int(rng.integers(len(x)))] = int(rng.integers(NV))
        else:
            x.insert(int(rng.integers(len(x) + 1)), int(rng.integers(NV)))
    return x


def random_tokens(rng: np.random.Generator) -> list[int]:
    return [int(t) for t in rng.integers(0, NV, int(rng.integers(1, 8)))]
