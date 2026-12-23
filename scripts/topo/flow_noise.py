"""The operator of the noise's shape (design.md §65.26 (7)): conditional flow matching of the innovation of the
small scales, on the core's own mesh.

감자 (12-23 14:20–14:31): what the resolution smears is held as a probability, the inference channel from the
resolved state to the unresolved one, and the shape of its noise is set by the flow-matching operator.

What is generated. The one-day residual δ of the law's world splits into what the forecast's own small scales
explain, −β f (the state tie, ``state_tie.py``), and the innovation ε = δ + β f: in the degrees ``--cut`` … ``--top``
it is what a day creates and no member knows. A random force draws it as a Gaussian field with a covariance per
degree. Here a flow carries such a draw x₀ (the partitioned noise: independent per degree, with the innovation's
covariance among the rows of that degree) to a draw x₁ of the real innovation given the day's forecast,

    x_t = cos(πt/2) x₀ + sin(πt/2) x₁        dx/dt = v_θ(x_t, t | forecast)
    loss = | v_θ − (π/2) (cos(πt/2) x₁ − sin(πt/2) x₀) |²

(conditional flow matching, Lipman et al. 2023, arXiv:2210.02747, on the trigonometric interpolant of Albergo &
Vanden-Eijnden 2023, arXiv:2209.15571). On this path a Gaussian innovation with the base's covariance has v = 0
exactly: the variance is kept at every t, and the network (whose last layer starts at zero) starts as the random
force that is there now. Whatever velocity it learns is what a Gaussian with the right spectrum lacks: where today's
flow puts the innovation, and its shape.

The network is local on the mesh: attention among a vertex and its neighbours. Per vertex it sees x_t of all rows,
the forecast's small scales and its large scales in all rows, the latitude, the season and a learned code of the
place.

The test is the second layer (as ``dual_structure.py increment``): the pairs of forecast + residual, with the small
scales of the residual replaced by −β f + the draw, counted by depth against the truth's, on the year the flow has
not seen. Beside it: how much of the place of the innovation's energy the draws find (correlation of the smoothed
squares with the truth's, the mean of every vertex removed).

  python scripts/topo/flow_noise.py fit --left-out 2 --name fm17
  python scripts/topo/flow_noise.py test --left-out 2 --name fm17
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dual_structure as ds  # noqa: E402
import pair_target as pt  # noqa: E402
from ncore.stochastic.combination import tables  # noqa: E402

T_FEATURES = 4  # sin and cos of πt/2 and of πt


class Block(nn.Module):
    """Attention among a vertex and its neighbours, then a feed-forward step; the flow's time enters every block."""

    def __init__(self, d: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.time = nn.Linear(T_FEATURES, d)
        self.scale = d ** -0.5

    def forward(self, x, tf, nb, mask):  # x [B, V, d]; tf [B, T_FEATURES]; nb, mask [V, 7]
        h = self.n1(x + self.time(tf)[:, None])
        k, v = self.k(h)[:, nb], self.v(h)[:, nb]  # [B, V, 7, d]
        att = (self.q(h).unsqueeze(2) * k).sum(-1) * self.scale
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        x = x + (att.unsqueeze(-1) * v).sum(2)
        return x + self.ff(self.n2(x))


class FlowNet(nn.Module):
    """v_θ(x_t, t | c): x [B, V, n_x], t [B], c [B, V, n_c] → [B, V, n_x]. The output layer starts at zero."""

    def __init__(self, n_x: int, n_c: int, tab: dict, n_vertices: int, d: int = 48, blocks: int = 3, place: int = 8):
        super().__init__()
        self.register_buffer("nb", tab["vnb"][0], persistent=False)
        self.register_buffer("mask", tab["vnb"][1], persistent=False)
        self.place = nn.Parameter(torch.zeros(n_vertices, place))
        self.embed = nn.Linear(n_x + n_c + place, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(blocks)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_x)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, c):
        th = 0.5 * math.pi * t
        tf = torch.stack([th.sin(), th.cos(), (2 * th).sin(), (2 * th).cos()], -1).to(x)
        h = self.embed(torch.cat([x, c, self.place[None].expand(x.shape[0], -1, -1)], -1))
        for b in self.blocks:
            h = b(h, tf, self.nb, self.mask)
        return self.out(self.norm(h))


def interpolant(x0, x1, t):
    """(x_t, dx_t/dt) of the trigonometric path; t [B]."""
    th = (0.5 * math.pi * t).view(-1, 1, 1)
    return th.cos() * x0 + th.sin() * x1, 0.5 * math.pi * (th.cos() * x1 - th.sin() * x0)


@torch.no_grad()
def sample(net, x0, c, steps: int = 8):
    """Carry the base draws x0 [B, V, n_x] along the learned flow (Heun's method)."""
    x, h = x0, 1.0 / steps
    for i in range(steps):
        t0 = torch.full((x.shape[0],), i * h)
        v0 = net(x, t0, c)
        v1 = net(x + h * v0, t0 + h, c)
        x = x + 0.5 * h * (v0 + v1)
    return x


def load(a):
    """The board and, per collection, the forecast f and the residual δ (standing part removed) in the board's modes
    [T, R, M], and the 0-based day of the year."""
    g, pc = pt.board(a)
    R = len(pc.row_idx)
    stand = pt.standing(a, R)
    data = []
    for c in a.collections:
        f, d, doy = [], [], []
        for _, cx, dl, dy in pt.batches(a, c, pc, stand):
            f.append(cx[:, :R].float())
            d.append((dl @ pc.fwd).float())
            doy.append(dy)
        data.append((torch.cat(f), torch.cat(d), np.concatenate(doy)))
    return g, pc, R, data


def statistics(data, train, deg, part, R):
    """From the training collections: β [R, M] (δ ≈ −β f in the replaced degrees) and the Cholesky factor per degree
    of the innovation's covariance among the rows [N + 1, R, R]."""
    n = int(deg.max()) + 1
    cov, var_f = torch.zeros(R, n, dtype=torch.float64), torch.zeros(R, n, dtype=torch.float64)
    for ci in train:
        f, d, _ = data[ci]
        cov.index_add_(1, deg, (f.double() * d.double()).sum(0))
        var_f.index_add_(1, deg, f.double().square().sum(0))
    beta = (-cov / var_f.clamp_min(1e-300))[:, deg] * part  # [R, M]
    C, cnt = torch.zeros(n, R, R, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
    for ci in train:
        f, d, _ = data[ci]
        e = (d.double() + beta * f.double()) * part  # [T, R, M]
        C.index_add_(0, deg, torch.einsum("trm,tsm->mrs", e, e))
        cnt.index_add_(0, deg, torch.full((len(deg),), float(len(e)), dtype=torch.float64))
    C = C / cnt.clamp_min(1).view(-1, 1, 1)
    eye = torch.eye(R, dtype=torch.float64)
    chol = torch.zeros(n, R, R, dtype=torch.float64)
    for k in range(n):  # the rows have different units (ζ, T): factor the correlations, then put the amplitudes back
        sd = C[k].diagonal().clamp_min(0).sqrt()
        if cnt[k] > 0 and float(sd.min()) > 0:
            corr = C[k] / (sd[:, None] * sd[None, :])
            chol[k] = sd[:, None] * torch.linalg.cholesky((corr + 1e-6 * eye) / (1 + 1e-6))
    return beta, chol


def base_draw(chol, deg, part, inv, B, gen=None):
    """Draws of the partitioned Gaussian innovation on the vertices [B, R, V]: independent per mode, the rows of a
    degree with the innovation's covariance, only the replaced degrees."""
    R, M = chol.shape[1], len(deg)
    z = torch.randn(B, R, M, dtype=torch.float64, generator=gen)
    return (torch.einsum("mrs,bsm->brm", chol[deg], z) * part) @ inv


def prepare(a):
    """Everything on the vertices, in the units the network works in."""
    g, pc, R, data = load(a)
    deg = torch.as_tensor(g["deg"]).long()
    part = ((deg >= a.cut) & (deg <= a.top)).double()
    big = (deg <= 12).double()
    train = [i for i in range(len(data)) if i != a.left_out]
    beta, chol = statistics(data, train, deg, part, R)
    V = pc.inv.shape[1]
    w = torch.as_tensor(g["area"] / g["area"].sum()).double()

    def fields(ci):
        f, d, doy = data[ci]
        fd = f.double()
        e = ((d.double() + beta * fd) * part) @ pc.inv  # the innovation [T, R, V]
        return e.float(), ((fd * part) @ pc.inv).float(), ((fd * big) @ pc.inv).float(), doy

    F = {ci: fields(ci) for ci in range(len(data))}
    rms = lambda k: torch.sqrt(sum((F[ci][k].double().square() * w).sum(-1).sum(0) for ci in train)  # noqa: E731
                               / sum(len(F[ci][k]) for ci in train)).float().clamp_min(1e-30)  # [R]
    s_e, s_s, s_l = rms(0), rms(1), rms(2)
    xyz = torch.as_tensor(g["xyz"]).double()
    xyz = xyz / xyz.norm(dim=1, keepdim=True)
    lat = torch.asin(xyz[:, 2])
    geo = torch.stack([lat.sin(), lat.cos(), lat.sin().square()], -1).float()  # [V, 3]

    def cond(ci, ii):
        _, fs, fl, doy = F[ci]
        ang = torch.as_tensor(2 * np.pi * doy[ii] / 365.25).float()
        sea = torch.stack([ang.cos(), ang.sin()], -1)[:, None].expand(len(ii), V, 2)
        return torch.cat([(fs[ii] / s_s[:, None]).transpose(1, 2), (fl[ii] / s_l[:, None]).transpose(1, 2),
                          geo[None].expand(len(ii), V, 3), sea], -1)  # [B, V, 2R + 5]

    return dict(g=g, pc=pc, R=R, V=V, data=data, deg=deg, part=part, beta=beta, chol=chol, F=F, s_e=s_e, w=w.float(),
                train=train, cond=cond, n_c=2 * R + 5)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    p = prepare(a)
    pc, R, V, F, s_e, w = p["pc"], p["R"], p["V"], p["F"], p["s_e"], p["w"]
    net = FlowNet(R, p["n_c"], tables(p["g"]), V, d=a.width, blocks=a.blocks)
    print(f"{sum(q.numel() for q in net.parameters())} parameters; training collections {p['train']}, left out {a.left_out}",
          flush=True)
    index = [(ci, i) for ci in p["train"] for i in range(len(F[ci][0]))]
    held = [(a.left_out, i) for i in range(0, len(F[a.left_out][0]), 12)]
    gen_h = torch.Generator().manual_seed(1)
    x0_h = (base_draw(p["chol"], p["deg"], p["part"], pc.inv, len(held), gen_h).float() / s_e[:, None]).transpose(1, 2)
    t_h = torch.rand(len(held), generator=gen_h)

    def batch(pairs, x0=None, t=None):
        by = {}
        for k, (ci, i) in enumerate(pairs):
            by.setdefault(ci, []).append((k, i))
        x1, c = torch.zeros(len(pairs), V, R), torch.zeros(len(pairs), V, p["n_c"])
        for ci, ks in by.items():
            k_, i_ = [k for k, _ in ks], np.array([i for _, i in ks])
            x1[k_] = (F[ci][0][i_] / s_e[:, None]).transpose(1, 2)
            c[k_] = p["cond"](ci, i_)
        if x0 is None:
            x0 = (base_draw(p["chol"], p["deg"], p["part"], pc.inv, len(pairs)).float() / s_e[:, None]).transpose(1, 2)
            t = torch.rand(len(pairs))
        return x0, x1, t, c

    def loss_of(x0, x1, t, c):
        xt, u = interpolant(x0, x1, t)
        err = ((net(xt, t, c) - u).square() * w[None, :, None]).sum(1).mean()
        return err, (u.square() * w[None, :, None]).sum(1).mean()

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(index) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        order = np.random.permutation(len(index))
        tot = base = 0.0
        for j in range(0, len(order), a.batch):
            x0, x1, t, c = batch([index[k] for k in order[j:j + a.batch]])
            err, zero = loss_of(x0, x1, t, c)
            opt.zero_grad()
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, base = tot + float(err.detach()), base + float(zero)
        net.eval()
        with torch.no_grad():
            eh, zh = 0.0, 0.0
            for j in range(0, len(held), a.batch):
                x0, x1, t, c = batch(held[j:j + a.batch], x0_h[j:j + a.batch], t_h[j:j + a.batch])
                e_, z_ = loss_of(x0, x1, t, c)
                eh, zh = eh + float(e_) * len(x0), zh + float(z_) * len(x0)
        print(f"epoch {ep + 1}/{a.epochs}: loss / loss of v = 0: train {tot / base:.4f}, left-out year {eh / zh:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
        torch.save({"state": net.state_dict(), "width": a.width, "blocks": a.blocks, "cut": a.cut, "top": a.top,
                    "left_out": a.left_out, "collections": a.collections, "epoch": ep + 1,
                    "held": eh / zh, "train": tot / base}, os.path.join(out, a.name + ".pt"))


def local_energy(x, nb, mask, rounds: int = 3):
    """The square of fields [B, R, V], smoothed by ``rounds`` means over a vertex and its neighbours."""
    e, m = x.square(), mask.to(x.dtype)
    for _ in range(rounds):
        e = (e[..., nb] * m).sum(-1) / m.sum(-1)
    return e


def test(a):
    """The pairs by depth on the left-out year, and the place of the innovation's energy."""
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    p = prepare(a)
    pc, R, V, F, s_e, deg, part, beta = p["pc"], p["R"], p["V"], p["F"], p["s_e"], p["deg"], p["part"], p["beta"]
    ck = torch.load(os.path.join(ROOT, a.out, a.name + ".pt"), weights_only=False)
    tab = tables(p["g"])
    net = FlowNet(R, p["n_c"], tab, V, d=ck["width"], blocks=ck["blocks"])
    net.load_state_dict(ck["state"])
    net.eval()
    ci = a.left_out
    f, d, doy = p["data"][ci]
    co = p["train"][0]
    f_o, d_o, doy_o = p["data"][co]
    VARIANTS = ["truth", "base", "flow", "other"]
    days = np.arange(0, len(f), a.every)
    hist = torch.zeros(len(VARIANTS), 2, 2, R, len(ds.EDGES) - 1, dtype=torch.float64)
    daily = torch.zeros(len(VARIANTS), 2, len(days), R, dtype=torch.float64)
    kept = torch.zeros(len(VARIANTS), R, dtype=torch.float64)
    nb, mask = tab["vnb"]
    E = {v: [] for v in VARIANTS}  # smoothed squares of the innovation of two rows, per day
    show = [7, R // 2 + 10]  # ζ at σ 0.5 and T at σ 0.83
    # the mean of ``--mean-draws`` draws against the truth (what of the innovation the state fixes), and their
    # variance about that mean against the truth's distance from it
    err2, tru2, var2 = (torch.zeros(R, dtype=torch.float64) for _ in range(3))
    t0, j0 = time.time(), 0
    for i0 in range(0, len(days), a.days):
        ii = days[i0:i0 + a.days]
        fd, dd = f[ii].double(), d[ii].double()
        keep = (fd + dd * (1 - part) - beta * fd) @ pc.inv  # the forecast, the residual outside, the tie
        truth = F[ci][0][ii].double()  # ε on the vertices
        x0 = base_draw(p["chol"], deg, part, pc.inv, len(ii))
        x1 = sample(net, (x0.float() / s_e[:, None]).transpose(1, 2), p["cond"](ci, ii), a.steps)
        back = lambda x: (((x.transpose(1, 2) * s_e[:, None]).double() @ pc.fwd) * part) @ pc.inv  # noqa: E731
        flow = back(x1)
        if a.mean_draws > 1:
            more = [flow] + [back(sample(net, (base_draw(p["chol"], deg, part, pc.inv, len(ii)).float()
                                               / s_e[:, None]).transpose(1, 2), p["cond"](ci, ii), a.steps))
                             for _ in range(a.mean_draws - 1)]
            more = torch.stack(more)  # [draws, B, R, V]
            mu = more.mean(0)
            wv = p["w"].double()
            err2 += ((truth - mu).square() * wv).sum((0, 2))
            tru2 += (truth.square() * wv).sum((0, 2))
            var2 += (more.var(0) * wv).sum((0, 2))
        near = [int(np.argmin(np.abs((doy_o - doy[i] - np.random.randint(-10, 11) + 182.6) % 365.25 - 182.6))) for i in ii]
        other = ((d_o[near].double() + beta * f_o[near].double()) * part) @ pc.inv
        for k, s in enumerate((truth, x0, flow, other)):
            kept[k] += s.square().mean((0, 2)) / truth.square().mean((0, 2)) * len(ii)
            ds.count(pc, keep + s, hist, daily, k, j0)
            E[VARIANTS[k]].append(local_energy(s[:, show].float(), nb, mask))
        j0 += len(ii)
        if a.verbose:
            print(f"{j0}/{len(days)} days, {time.time() - t0:.0f} s", flush=True)
    a.cmd, a.draws = "flow_noise test", 1
    ds.report(a, VARIANTS, hist, daily, kept, len(days), R)
    if a.mean_draws > 1:
        K = a.mean_draws
        print(f"\nthe mean of {K} draws: share of the innovation's variance it explains (corrected for the {K} draws: "
              "1 − (error² − variance/K) / truth²) | variance of the draws / (error² − variance/K)")
        L = R // 2
        for name, rows in (("zeta top", range(0, 3)), ("zeta troposphere", range(3, 10)), ("zeta near ground", range(10, L)),
                           ("T top", range(L, L + 3)), ("T troposphere", range(L + 3, L + 10)), ("T near ground", range(L + 10, R))):
            rows = list(rows)
            e, t, v = (float((x[rows] / tru2[rows]).mean()) for x in (err2, tru2, var2))
            print(f"  {name:17s} {1 - (e - v / K):+.3f} | {v / max(e - v / K, 1e-30):.2f}")
    print("\nplace of the innovation's energy: correlation of the smoothed squares with the truth's over days and "
          "vertices (log, the mean of every vertex removed) | zeta sigma 0.5, T sigma 0.83")
    lt = torch.cat(E["truth"]).clamp_min(1e-30).log()
    lt = lt - lt.mean(0, keepdim=True)
    for v in VARIANTS[1:]:
        lv = torch.cat(E[v]).clamp_min(1e-30).log()
        lv = lv - lv.mean(0, keepdim=True)
        r = [float((lv[:, k] * lt[:, k]).sum() / (lv[:, k].square().sum() * lt[:, k].square().sum()).sqrt()) for k in range(2)]
        print(f"  {v:6s} {r[0]:+.3f} {r[1]:+.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "test"])
    ap.add_argument("--out", default="runs/topo/flow_noise")
    ap.add_argument("--name", default="fm")
    ap.add_argument("--collections", nargs="+", default=pt.COLLECTIONS)
    ap.add_argument("--left-out", type=int, default=2, help="the collection the flow does not see")
    ap.add_argument("--geo", default="runs/topo/turnover/geo.npz")
    ap.add_argument("--tables", default="runs/topo/memory_all/ph_level.pt")
    ap.add_argument("--cut", type=int, default=13, help="the first degree label of the innovation that is generated")
    ap.add_argument("--top", type=int, default=25, help="the last one (25: the scales the data's grid holds)")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--steps", type=int, default=8, help="test: steps of the flow")
    ap.add_argument("--mean-draws", type=int, default=4, help="test: draws per day for the mean the state fixes (1: none)")
    ap.add_argument("--every", type=int, default=3, help="test: every this many days of the left-out collection")
    ap.add_argument("--days", type=int, default=8, help="days per batch of the data and of the test")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    {"fit": fit, "test": test}[a.cmd](a)


if __name__ == "__main__":
    main()
