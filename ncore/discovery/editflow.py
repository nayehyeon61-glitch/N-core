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

from ncore.discovery.grammar import GATES, VOCAB

PAD, BOS = len(VOCAB), len(VOCAB) + 1
NV = len(VOCAB)
EPS = -1  # the blank in alignments
# The "+" version (design.md §63): the regimes' gates are tokens too, so an edit can put a term under a gate, and the
# network has a size for a GPU. A network keeps its own vocabulary (``net.vocab``); the functions below take it.
VOCAB_PLUS = VOCAB + GATES
SIZES = {"base": {"d": 128, "layers": 3, "heads": 4, "max_len": 40},
         "plus": {"d": 512, "layers": 8, "heads": 8, "max_len": 64}}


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
    def __init__(self, n_cond: int, d: int = 128, layers: int = 3, heads: int = 4, max_len: int = 40,
                 vocab: tuple = VOCAB):
        super().__init__()
        self.vocab = tuple(vocab)
        self.nv = nv = len(self.vocab)
        self.pad, self.bos = nv, nv + 1
        self.config = {"n_cond": n_cond, "d": d, "layers": layers, "heads": heads, "max_len": max_len,
                       "vocab": list(self.vocab)}
        self.tok = nn.Embedding(nv + 2, d)
        self.pos = nn.Embedding(max_len + 2, d)
        self.cond = nn.Sequential(nn.Linear(n_cond + 16, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(enc, layers)
        self.tok_head = nn.Linear(d, 2 + nv)  # λ_del, λ_sub, Q_sub
        self.gap_head = nn.Linear(2 * d, 1 + nv)  # λ_ins, Q_ins
        self.max_len = max_len

    @property
    def device(self):
        return self.tok.weight.device

    @staticmethod
    def time_feat(s):
        f = torch.arange(8, dtype=torch.float32, device=s.device)
        ang = s[:, None] * (2.0 ** f)[None] * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], -1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, s: torch.Tensor, cond: torch.Tensor):
        """x [B, N] tokens (PAD beyond each length), mask [B, N] valid; returns per-token (λ_del, λ_sub, logQ_sub)
        [B, N], [B, N], [B, N, NV] and per-gap (λ_ins, logQ_ins) [B, N+1], [B, N+1, NV]."""
        B, N = x.shape
        c = self.cond(torch.cat([cond, self.time_feat(s)], -1))[:, None]  # [B, 1, d]
        bos = torch.full((B, 1), self.bos, dtype=torch.long, device=x.device)
        xx = torch.cat([bos, x], 1)
        h = self.tok(xx) + self.pos(torch.arange(N + 1, device=x.device))[None] + c
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), mask], 1)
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
    dev = net.device
    X = torch.full((B, N), net.pad, dtype=torch.long)
    M = torch.zeros(B, N, dtype=torch.bool)
    for b, x in enumerate(xs):
        X[b, : len(x)] = torch.tensor(x, dtype=torch.long)
        M[b, : len(x)] = True
    X, M, s = X.to(dev), M.to(dev), s.to(dev)
    ld, ls, lqs, li, lqi = net(X, M, s, cond.to(dev))
    total = (ld + ls).masked_fill(~M, 0).sum(1)
    gm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), M], 1)
    total = total + li.masked_fill(~gm, 0).sum(1)
    w = kappa_rate(s)
    # the log rate of every edit that moves z_s toward z1, gathered in one go (a loop over the edits is slow on a GPU)
    idx = {"ins": [], "del": [], "sub": []}
    for b, edits in enumerate(targets):
        for kind, p, t in edits:
            if p > N or (kind != "ins" and p >= N):
                continue
            idx[kind].append((b, p, 0 if t is None else t))
    logp = torch.zeros(B, device=dev)

    def gather(kind, rate, logq):
        if not idx[kind]:
            return
        bi, pi, ti = (torch.tensor(v, dtype=torch.long, device=dev) for v in zip(*idx[kind]))
        val = torch.log(rate[bi, pi] + 1e-8)
        if logq is not None:
            val = val + logq[bi, pi, ti]
        logp.index_add_(0, bi, val)

    gather("ins", li, lqi)
    gather("del", ld, None)
    gather("sub", ls, lqs)
    return (total - w * logp).mean()


@torch.no_grad()
def sample(net: EditFlowNet, x0: list[int], cond: torch.Tensor, rng: torch.Generator, s0: float = 0.0,
           steps: int = 40, max_len: int = 30) -> list[int]:
    """Euler simulation of the edit CTMC from x0 at time s0 to s = 1 (each move with probability rate·h, capped)."""
    x = list(x0)[: net.max_len]  # a longer start has no positions in the net
    dev = net.device
    ts = torch.linspace(s0, 1.0, steps + 1)
    for i in range(steps):
        s, h = float(ts[i]), float(ts[i + 1] - ts[i])
        N = max(1, len(x))
        X = torch.full((1, N), net.pad, dtype=torch.long)
        M = torch.zeros(1, N, dtype=torch.bool)
        if x:
            X[0, : len(x)] = torch.tensor(x)
            M[0, : len(x)] = True
        out = net(X.to(dev), M.to(dev), torch.tensor([s], device=dev), cond[None].to(dev))
        ld, ls, lqs, li, lqi = (o.cpu() for o in out)  # the draws stay on the CPU generator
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


def ids(tokens: list[str], vocab: tuple = VOCAB) -> list[int]:
    return [vocab.index(t) for t in tokens]


def toks(ids_: list[int], vocab: tuple = VOCAB) -> list[str]:
    return [vocab[i] for i in ids_ if 0 <= i < len(vocab)]


def corrupt(x1: list[int], rng: np.random.Generator, n_edits: int | None = None, nv: int = NV) -> list[int]:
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
            x[int(rng.integers(len(x)))] = int(rng.integers(nv))
        else:
            x.insert(int(rng.integers(len(x) + 1)), int(rng.integers(nv)))
    return x


def random_tokens(rng: np.random.Generator, nv: int = NV) -> list[int]:
    return [int(t) for t in rng.integers(0, nv, int(rng.integers(1, 8)))]


def start_of(x1: list[int], rng: np.random.Generator, draft: list[int] | None = None, nv: int = NV) -> list[int]:
    """The start x0 of a training pair whose end is the answer ``x1``. Three couplings, a third each when a draft is
    there (else half and half): random tokens (generation from nothing), the answer with a few random edits (repair
    of small faults), and ``draft``: what the LLM itself wrote for this task. The third is what the search needs:
    the edit model then learns the LLM's own mistakes, and LLM + edit is trained as the pair it is used as (§63)."""
    r = rng.random()
    if draft is not None and r < 1 / 3:
        return list(draft)
    if r < (2 / 3 if draft is not None else 0.5):
        return random_tokens(rng, nv)
    return corrupt(x1, rng, nv=nv)


def save(net: EditFlowNet, path: str, **meta):
    torch.save({"config": net.config, "state": {k: v.cpu() for k, v in net.state_dict().items()}, **meta}, path)


def load(path: str, device: str = "cpu") -> tuple[EditFlowNet, dict]:
    """A saved edit model with its own size and vocabulary (a bare state dict is the first, small model)."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    if "config" not in ck:
        raise ValueError(f"{path} is a bare state dict: build the network of its experiment and load_state_dict")
    cfg = dict(ck["config"])
    net = EditFlowNet(cfg.pop("n_cond"), vocab=tuple(cfg.pop("vocab")), **cfg)
    net.load_state_dict(ck["state"])
    return net.to(device).eval(), {k: v for k, v in ck.items() if k not in ("config", "state")}


class RewardTuner:
    """Reinforcement of the edit model with a reward that cannot be differentiated (design.md §63.8): the score of a
    written term on the residual and, for the best of a round, what the term does inside the core.

    The update is reward-ranked self-imitation (priority-queue training, Abolafia et al. 2018; the risk-seeking rule
    of deep symbolic regression, Petersen et al. 2021: only the top share of a round counts, because the search wants
    the best expression, not a good average): the best distinct candidates so far are kept in a queue and the model
    is trained on them with its own flow-matching loss, from the same starts it is used from (noise, a corrupted
    copy, the LLM's draft that led to the candidate). It is NOT a likelihood-ratio policy gradient of the edit path.
    ``anchor`` holds the weights near the supervised model (relative squared distance): the place of the KL term
    of reward fine-tuning of discrete diffusion models (Wang et al. 2024; Zekri & Boullé 2025), without which a
    reward-trained generator collapses onto a few sequences."""

    def __init__(self, net: EditFlowNet, lr: float = 1e-4, queue: int = 32, top: float = 0.1, anchor: float = 1.0,
                 seed: int = 0):
        self.net, self.size, self.top, self.anchor = net, int(queue), float(top), float(anchor)
        self.ref = [p.detach().clone() for p in net.parameters()]
        self.ref_norm = float(sum(p.square().sum() for p in self.ref))
        self.opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
        self.queue: list[tuple[float, tuple, tuple | None, torch.Tensor]] = []
        self.rng = np.random.default_rng(seed)
        self.threshold = float("nan")

    def add(self, items: list[tuple[float, list[int], list[int] | None, torch.Tensor]]) -> int:
        """A round's candidates (reward, answer ids, the draft it was edited from or None, condition). Those at or
        above the round's (1 − top) quantile enter the queue (one entry per answer, its best reward). Returns how
        many entered."""
        ok = [it for it in items if np.isfinite(it[0]) and 0 < len(it[1]) <= self.net.max_len]
        if not ok:
            return 0
        self.threshold = float(np.quantile([it[0] for it in ok], 1 - self.top))
        best = {q[1]: q for q in self.queue}
        n = 0
        for r, x1, d, c in ok:
            if r < self.threshold:
                continue
            key = tuple(x1)
            if key not in best or r > best[key][0]:
                best[key] = (float(r), key, None if d is None else tuple(d), c.detach().float().cpu())
                n += 1
        self.queue = sorted(best.values(), key=lambda q: -q[0])[: self.size]
        return n

    def distance(self) -> torch.Tensor:
        """Relative squared distance of the weights from the supervised model."""
        return sum((p - p0).square().sum() for p, p0 in zip(self.net.parameters(), self.ref)) / self.ref_norm

    def step(self, steps: int = 10, batch: int = 16) -> float:
        """``steps`` updates on the queue; returns the last flow-matching loss (nan with an empty queue)."""
        if not self.queue:
            return float("nan")
        self.net.train()
        last = float("nan")
        # the queue is drawn by reward, w ∝ exp(2 (r − r_max) / std): with equal draws a queue that still holds the
        # supervised model's own answers keeps teaching them (the first toy run did not move)
        r = np.array([q[0] for q in self.queue])
        w = np.exp(2 * (r - r.max()) / (r.std() + 1e-8))
        w /= w.sum()
        for _ in range(steps):
            pick = self.rng.choice(len(self.queue), batch, p=w)
            pairs, cond = [], []
            for i in pick:
                _, x1, d, c = self.queue[int(i)]
                pairs.append((start_of(list(x1), self.rng, None if d is None else list(d), self.net.nv), list(x1)))
                cond.append(c)
            loss = batch_loss(self.net, pairs, torch.stack(cond), self.rng)
            total = loss + self.anchor * self.distance()
            self.opt.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            last = float(loss)
        self.net.eval()
        return last
