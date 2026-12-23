"""A combinatorial-complex network on the core's own mesh: which combination of structures a place is in, and what
that combination asks of the noise (design.md §65.23)

After Wachira, Liu, Su, Tong, Wang & Wei 2026 (arXiv:2609.25453): the Hodge components of the data are the channels,
messages pass among the 0-cells and among the 2-cells of a combinatorial complex with attention, and the two branches
are fused by a gate. Here the complex is the icosahedral mesh itself: its vertices are the 0-cells (5 or 6 neighbours
over the edges), its triangles the 2-cells (3 neighbours over the shared edges; their features are pushed forward from
their three vertices and pulled back to the vertices they touch). The channels are what the core carries: on the
sphere a wind has no harmonic part, its divergence-free part is the vorticity of every layer, and the scalars
(temperature, surface pressure, moisture) come as they are; the collections hold no divergence.

The network gives every vertex a soft membership z in K combinations, and every combination a factor on the variance
of the noise of each target (a band of a field) relative to the cover of latitude and season:
    log σ²(target) = cover(latitude, season) + log Σ_k z_k exp(level[k, target]).
It is fitted by the likelihood of the one-day residual of the law world (standing part removed), on two years, and
scored on the third like ``turnover_probe.py fit`` (the share of the variance of the log local residual energy).

    python -I scripts/topo/combo_net.py build --out runs/topo/turnover
    python -I scripts/topo/combo_net.py fit --out runs/topo/turnover --left-out 2
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts/topo"))
import turnover_probe as tp  # noqa: E402
from ncore.stochastic.combination import ComboNet, tables  # noqa: E402

KEYS = [(f, b) for f in tp.FIELDS for b in tp.BANDS]


def build(a):
    """The channels of every start day of the collections [T, C, V] (anomalies of the large scales of seven
    parameters, the whole large-scale flow and temperature, the local energy of the small scales) beside the
    features of ``turnover_probe.py build``."""
    g = tp.geometry(a)
    M = tp.Mesh(g)
    xbar = torch.load(os.path.join(ROOT, a.tables), map_location="cpu")["xbar"].double().numpy()
    g2m = g["g2m"].astype(np.float64)
    for c in a.collections:
        name = os.path.basename(c.rstrip("/"))
        Z = np.load(os.path.join(ROOT, c, "residual.npz"), allow_pickle=True)
        X = np.load(os.path.join(ROOT, c, "state_reg.npy"), mmap_mode="r")
        inv = Z["inv"].astype(np.float64)
        days = [dt.date.fromisoformat(str(d)) for d in Z["dates"]]
        start = [d - dt.timedelta(days=1) for d in days]
        doy = np.array([(d - dt.date(d.year, 1, 1)).days + 1 for d in start])
        ang = 2 * np.pi * doy / 365.25
        seas = np.stack([np.ones_like(ang), np.cos(ang), np.sin(ang)], 1)
        xv = {r: np.asarray(X[:, 0, r], dtype=np.float64) @ inv for r in (4, 7, 10, 20, 23, 26)}
        q8, _ = tp.moisture(a, start, M, g2m)
        qa = q8 - seas @ np.linalg.lstsq(seas, q8, rcond=None)[0]
        ch, names = [], []

        def add(n, f):
            names.append(n)
            ch.append(np.asarray(f, dtype=np.float32))
        for n, r, s in (("zeta25", 4, 1e5), ("zeta50", 7, 1e5), ("zeta83", 10, 1e5), ("t50", 20, 1.0), ("t83", 23, 1.0),
                        ("lnps", 26, 1e2)):
            add(n, M.band(xv[r], 0, 12) * s)
        add("q85", M.band(qa, 0, 12) * 1e3)
        for n, r in (("psi50_whole", 7), ("psi83_whole", 10)):  # with the seasonal mean: the jets
            add(n, M.inv_lap(M.band(xv[r] + seas @ xbar[:, r], 0, 12)) * 1e-7)
        add("t83_whole", (M.band(xv[23] + seas @ xbar[:, 23], 0, 12) - 270.0) / 10.0)
        for fn, r in tp.FIELDS.items():
            for lo, hi in ((6, 12), (13, 20), (21, 30)):
                e = M.smooth(M.band(xv[r], lo, hi) ** 2)
                add(f"logE_{fn}_n{lo}-{hi}", 0.5 * np.log(np.maximum(e, 1e-3 * e.mean())))
        np.savez(os.path.join(a.out, f"chan_{name}.npz"), channels=np.stack(ch, 1), names=np.array(names), doy=doy)
        print(name, np.stack(ch, 1).shape, flush=True)


def fit(a):
    torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
    torch.manual_seed(a.seed)
    g = tp.geometry(a)
    M = tp.Mesh(g)
    names = [os.path.basename(c.rstrip("/")) for c in a.collections]
    C = [dict(np.load(os.path.join(a.out, f"chan_{n}.npz"), allow_pickle=True)) for n in names]
    D = [dict(np.load(os.path.join(a.out, f"feat_{n}.npz"), allow_pickle=True)) for n in names]
    k = a.left_out
    tr_i = [i for i in range(len(names)) if i != k]
    floor = lambda e: np.maximum(e, 1e-3 * e.mean())  # noqa: E731
    cov = [tp.cover(M.lat, d["doy"][:-1]) for d in D]  # [T, V, 12]
    # the targets: the residual of every key without its standing part (fit years), and the cover's log variance
    R, S, L = [], [], []
    for field, band in KEYS:
        rs = [d[f"y_{field}_{band}"].astype(np.float64)[:-1] for d in D]
        sb = [np.stack([np.ones(len(x) - 1), np.cos(2 * np.pi * x[:-1] / 365.25), np.sin(2 * np.pi * x[:-1] / 365.25)], 1)
              for x in (d["doy"] for d in D)]
        c = np.linalg.lstsq(np.concatenate([sb[i] for i in tr_i]), np.concatenate([rs[i] for i in tr_i]), rcond=None)[0]
        rs = [r - b @ c for r, b in zip(rs, sb)]
        r_fit = np.concatenate([rs[i].reshape(-1) for i in tr_i])
        Xf = np.concatenate([cov[i].reshape(-1, 12) for i in tr_i]).astype(np.float32)
        sub = np.random.default_rng(0).random(len(r_fit)) < 0.3
        s_all = tp.nll_fit(Xf[sub], r_fit[sub], np.concatenate([x.reshape(-1, 12) for x in cov]).astype(np.float32))[1]
        cut = np.cumsum([0] + [x.shape[0] * x.shape[1] for x in cov])
        S.append([s_all[cut[i]:cut[i + 1]].reshape(cov[i].shape[:2]) for i in range(len(names))])
        R.append(rs)
        L.append([np.log(floor(M.smooth(r * r))) for r in rs])
    own = [n for n in C[0]["names"].tolist() if "n13-20" in n or "n21-30" in n]
    use = [i for i, n in enumerate(C[0]["names"].tolist()) if (a.own or n not in own) and n not in a.drop]
    X = [np.concatenate([c["channels"][:-1, use].transpose(0, 2, 1), cv.astype(np.float32)], -1) for c, cv in zip(C, cov)]
    mu = np.concatenate([X[i].reshape(-1, X[i].shape[-1]) for i in tr_i]).mean(0)
    sd = np.concatenate([X[i].reshape(-1, X[i].shape[-1]) for i in tr_i]).std(0) + 1e-6
    T = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    Xt = [T((x - mu) / sd) for x in X]
    Rt = [T(np.stack([R[j][i] for j in range(len(KEYS))], -1)) for i in range(len(names))]   # [T, V, 4]
    St = [T(np.stack([S[j][i] for j in range(len(KEYS))], -1)) for i in range(len(names))]
    net = ComboNet(Xt[0].shape[-1], len(KEYS), tables(g), d=a.width, blocks=a.blocks, combos=a.combos)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-5)
    idx = [(i, t) for i in tr_i for t in range(len(Xt[i]))]
    n_steps = a.epochs * (len(idx) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=n_steps)

    def nll(i, ts):
        z, f = net(Xt[i][ts])
        s = St[i][ts] + f
        return 0.5 * (s + Rt[i][ts] ** 2 * torch.exp(-s)).mean((0, 1)), z, s
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        order = rng.permutation(len(idx))
        tot = 0.0
        for b in range(len(idx) // a.batch):
            pick = [idx[j] for j in order[b * a.batch:(b + 1) * a.batch]]
            loss = 0.0
            for i in tr_i:
                ts = [t for ii, t in pick if ii == i]
                if ts:
                    loss = loss + nll(i, ts)[0].sum() * len(ts) / len(pick)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss)
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / (len(idx) // a.batch):.4f}", flush=True)
    net.eval()

    def predict(i):
        with torch.no_grad():
            out = [nll(i, list(range(t0, min(t0 + 32, len(Xt[i])))))[1:] for t0 in range(0, len(Xt[i]), 32)]
        return torch.cat([o[0] for o in out]).numpy(), torch.cat([o[1] for o in out]).numpy()
    pred = {i: predict(i) for i in range(len(names))}
    res = {"left_out": names[k], "channels": [C[0]["names"].tolist()[i] for i in use] + ["cover"] * 12, "keys": {},
           "combos": a.combos, "own": bool(a.own)}
    for j, (field, band) in enumerate(KEYS):
        s_fit = np.concatenate([pred[i][1][..., j].reshape(-1) for i in tr_i])
        L_fit = np.concatenate([L[j][i].reshape(-1) for i in tr_i])
        c_fit = np.concatenate([S[j][i].reshape(-1) for i in tr_i])
        sub = np.random.default_rng(1).random(len(s_fit)) < 0.3
        r_test = R[j][k].reshape(-1)
        res["keys"][f"{field} {band}"] = {
            "cover": tp.score(c_fit[sub], L_fit[sub], S[j][k].reshape(-1), L[j][k].reshape(-1), r_test),
            "network": tp.score(s_fit[sub], L_fit[sub], pred[k][1][..., j].reshape(-1), L[j][k].reshape(-1), r_test)}
    z = pred[k][0]  # [T, V, K]
    res["occupancy"] = z.mean((0, 1)).tolist()
    res["level"] = net.level.detach().numpy().tolist()
    res["membership_sharpness"] = float(z.max(-1).mean())
    print(json.dumps(res["keys"], indent=1))
    print("occupancy", np.round(res["occupancy"], 3).tolist())
    print("variance factor of every combination and target\\n", np.round(np.exp(net.level.detach().numpy()), 2))
    tag = f"combo_net_{names[k]}{'_own' if a.own else ''}{a.tag}"
    json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "channels": res["channels"], "args": vars(a)},
               os.path.join(a.out, tag + ".pt"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["build", "fit"])
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/topo/turnover"))
    ap.add_argument("--collections", nargs="+", default=tp.COLLECTIONS)
    ap.add_argument("--world", default=os.path.join(ROOT, "runs/topo/law.arg"))
    ap.add_argument("--tables", default="runs/topo/memory_all/pi_cmap2JMq.pt")
    ap.add_argument("--data", default=os.path.join(ROOT, "data/era5_5p625_daily"))
    ap.add_argument("--left-out", type=int, default=2)
    ap.add_argument("--own", action="store_true", help="fit: also give the local energy of the small scales themselves")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--combos", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", nargs="*", default=[], help="fit: channels to leave out (q85: the core's state holds no "
                    "moisture on pressure levels)")
    ap.add_argument("--tag", default="", help="fit: appended to the names of the result files")
    a = ap.parse_args()
    {"build": build, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
