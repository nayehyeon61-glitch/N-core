"""The core's response to a constant source in the moving frame (design.md §65.30): what a push leaves is carried along by
the wind of its day. ``day_frame.py response`` regresses the change after 6 … 24 h on the push where it was put; here on
the push where the day's own flow has brought it,

    T_h f = (1/h) ∫₀ʰ S_{h−s} f ds,        S_τ: transport over τ by the rotational wind of the row's own layer,

(semi-Lagrangian: departure points on the mesh, linear interpolation in the triangles, six-hour steps, the first one with
its middle), so that the matrices R_h(n) hold what is left: growth, damping, and what one row makes in the others.

    python scripts/topo/moving_response.py test                # share of the response explained, fixed and moving frame
    python scripts/topo/moving_response.py flows --part 0/4    # the flows of all days of the collection (parts in parallel)
    python scripts/topo/moving_response.py fit                 # → <collection>/response_moving.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402

ROOT = df.ROOT
HOURS = (6, 12, 18, 24)


def carried(f, inv, fwd, flow3, flow6, layers):
    """The push where the flow has brought it, the mean over the first 6, 12, 18, 24 h: f [T, P, M] → [T, 4, P, M].
    ``flow3``, ``flow6``: (corners, weights) [T, L, V, 3] over three and six hours; ``layers`` [P]: a row's layer, −1 for one
    that stays (ln pₛ)."""
    T, P, M = f.shape
    out = np.zeros((T, 4, P, M), np.float32)
    on = layers >= 0
    lay = layers[on]
    for t in range(T):
        x = f[t][on] @ inv  # [p, V]
        r = np.arange(len(lay))[:, None, None]

        def S(q, flow):
            return (q[r, flow[0][t][lay]] * flow[1][t][lay]).sum(-1)

        first = 0.25 * x + 0.5 * S(x, flow3) + 0.25 * S(x, flow6)
        mean, gone = first, first
        out[t, 0][on] = mean @ fwd
        for k in range(1, 4):
            gone = S(gone, flow6)
            mean = (mean * k + gone) / (k + 1)
            out[t, k][on] = mean @ fwd
        out[t][:, ~on] = f[t][~on]
    return out


class Collection:
    """Days of a collection of one-day forecasts without holding them all: ``err`` [4, P, M] and ``start`` [P, M] of day i."""

    def __init__(self, out):
        ps = df.parts(out)
        b = [np.load(os.path.join(p, "basis.npz"), allow_pickle=True) for p in ps]
        self.dates = [str(d) for x in b for d in x["dates"]]
        self.at = {d: i for i, d in enumerate(self.dates)}
        self.z = {k: b[0][k] for k in ("inv", "fwd", "deg")}
        self.rows = json.loads(str(b[0]["rows"]))
        self.maps = {k: [np.load(os.path.join(p, f"{k}.npy"), mmap_mode="r") for p in ps] for k in ("err", "start")}
        self.first = np.cumsum([0] + [len(x) for x in self.maps["err"]])

    def get(self, what, i):
        k = int(np.searchsorted(self.first, i, "right")) - 1
        x = self.maps[what][k][i - self.first[k]]
        return np.asarray(x[0] if what == "start" else x)

    def vorticity(self, a, days):
        """The flow's vorticity on the days [T, L, M]: the mean of the day's first state and the next day's, whole."""
        r = slice(*self.rows["zeta"])
        x = np.stack([0.5 * (self.get("start", i) + self.get("start", i + 1 if self.follows(i) else i)) for i in days])
        return (x + climate(a, [self.dates[i] for i in days], self.z["fwd"].astype(np.float32)))[:, r]

    def follows(self, i):
        import datetime as dt
        return i + 1 < len(self.dates) and dt.date.fromisoformat(self.dates[i + 1]) - dt.date.fromisoformat(self.dates[i]) == dt.timedelta(days=1)


def flows(a):
    """The flows of all days of the collection → flow_corners.npy, flow_weights.npy [T, 2, L, V, 3]."""
    from ncore.stochastic.response import Carrier
    C = Collection(a.out)
    out = os.path.join(ROOT, a.out)
    T, L, V = len(C.dates), C.rows["zeta"][1] - C.rows["zeta"][0], C.z["inv"].shape[1]
    k, n = (int(v) for v in a.part.split("/"))
    files = [os.path.join(out, f"flow_{w}.npy") for w in ("corners", "weights")]
    if k == 0:
        for f, t in zip(files, (np.int16, np.float16)):
            np.lib.format.open_memmap(f + ".tmp", mode="w+", dtype=t, shape=(T, 2, L, V, 3)).flush()
            os.replace(f + ".tmp", f)
    while not all(os.path.exists(f) for f in files):
        time.sleep(0.2)
    A = [np.load(f, mmap_mode="r+") for f in files]
    car = Carrier(C.z["inv"], C.z["deg"])
    days = np.arange(T)[T * k // n:T * (k + 1) // n]
    t0 = time.time()
    for j in range(0, len(days), 16):
        for i, z in zip(days[j:j + 16], C.vorticity(a, days[j:j + 16])):
            A[0][i], A[1][i] = car.flow(z)
        if j % 128 == 0:
            print(f"{j + 16}/{len(days)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"DONE {len(days)} days ({time.time() - t0:.0f} s)")


def fit(a):
    """The matrices R_h(n) in the moving frame → response_moving.npz."""
    from ncore.manifold import SphereMesh
    C = Collection(a.out)
    out = os.path.join(ROOT, a.out)
    zp = df.load(a.pushed, ("err", "push"))
    sel = [i for i, d in enumerate(zp["dates"]) if str(d) in C.at]
    at = [C.at[str(zp["dates"][i])] for i in sel]
    f, deg, rows = zp["push"][sel], zp["deg"], zp["rows"]
    D = np.stack([C.get("err", j) for j in at]) - zp["err"][sel]
    T, _, P, M = D.shape
    sd = np.sqrt((f**2).mean((0, 2)))
    amp = np.stack([np.sqrt((f[:, :, deg == n].astype(np.float64) ** 2).mean((0, 2))) for n in range(int(deg.max()) + 1)], 1)
    f, D = f / sd[:, None], D / sd[:, None]
    c, w = (np.load(os.path.join(out, f"flow_{k}.npy"), mmap_mode="r") for k in ("corners", "weights"))
    c, w = c[at].astype(np.int64), w[at].astype(np.float32)
    layers = np.full(P, -1)
    for k in ("zeta", "temp"):
        layers[slice(*rows[k])] = np.arange(rows[k][1] - rows[k][0])
    G = carried(f, zp["inv"].astype(np.float32), zp["fwd"].astype(np.float32), (c[:, 0], w[:, 0]), (c[:, 1], w[:, 1]), layers)
    ops, N = df.operators(zp), int(deg.max())
    R = np.zeros((N + 1, 4 * P, len(df.KINDS) * P), np.float32)
    for h in range(4):
        F = df.read(G[:, h], ops)
        for n in range(1, N + 1):
            s = deg == n
            flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
            R[n, h * P:(h + 1) * P] = df.ridge(flat(F[..., s].transpose(0, 2, 1)).astype(np.float64), flat(D[:, h][..., s].transpose(0, 2, 1)).astype(np.float64), 1e-3)
    mesh = SphereMesh.icosahedral(int(round(np.log((zp["inv"].shape[1] - 2) / 10) / np.log(4))))
    np.savez(os.path.join(out, "response_moving.npz"), R=R, sd=sd, amp=amp, inv=zp["inv"], fwd=zp["fwd"], deg=deg, kinds=np.array(df.KINDS), layers=layers,
             mu=np.sin(np.asarray(mesh.lat)), days=T, rows=json.dumps(rows), tables=a.tables)
    print(f"response in the moving frame from {T} days → {a.out}/response_moving.npz")


def climate(a, dates, fwd):
    """The seasonal climate of the rows in the modes on the given days [T, 27, M] (what the anomalies are about)."""
    import datetime as dt
    import torch
    from ncore.stochastic.pifield import season_basis
    x = torch.load(os.path.join(ROOT, a.tables), map_location="cpu", weights_only=False)["xbar"].numpy() @ fwd
    S = season_basis(torch.tensor([min(dt.date.fromisoformat(d).timetuple().tm_yday - 1, 364) for d in dates])).numpy()
    return np.tensordot(S.astype(np.float32), x.astype(np.float32), 1)


def test(a):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    from ncore.stochastic.response import Carrier
    C = Collection(a.out)
    zp = df.load(a.pushed, ("err", "push"))
    sel = [i for i, d in enumerate(zp["dates"]) if str(d) in C.at][:: a.every]
    at = [C.at[str(zp["dates"][i])] for i in sel]
    D = np.stack([C.get("err", j) for j in at]) - zp["err"][sel]
    f, deg, rows = zp["push"][sel], zp["deg"], zp["rows"]
    inv, fwd = zp["inv"].astype(np.float32), zp["fwd"].astype(np.float32)
    T, _, P, M = D.shape
    sd = np.sqrt((f**2).mean((0, 2)))
    f, D = f / sd[:, None], D / sd[:, None]
    t0 = time.time()
    car = Carrier(zp["inv"], deg)
    fl = [car.flow(z) for z in C.vorticity(a, at)]
    f3, f6 = ((np.stack([x[0][k] for x in fl]).astype(np.int64), np.stack([x[1][k] for x in fl])) for k in (0, 1))
    layers = np.full(P, -1)
    r0, r1 = rows["zeta"]
    layers[r0:r1] = np.arange(r1 - r0)
    q0, q1 = rows["temp"]
    layers[q0:q1] = np.arange(q1 - q0)
    G = carried(f, inv, fwd, f3, f6, layers)
    print(f"{T} days, departures and transport {time.time() - t0:.0f} s", flush=True)
    ops = df.operators(zp)
    N = int(deg.max())
    fold = (np.arange(T) // 5) % 2
    sh = {}
    for name in ("fixed", "moving", "both"):
        e, tot = np.zeros((4, P, N + 1)), np.zeros((4, P, N + 1))
        for h in range(4):
            F = {"fixed": lambda: df.read(f, ops), "moving": lambda: df.read(G[:, h], ops),
                 "both": lambda: np.concatenate([df.read(G[:, h], ops), f], 1)}[name]()
            for n in range(1, N + 1):
                s = deg == n
                Y, X = D[:, h][..., s].transpose(0, 2, 1).astype(np.float64), F[..., s].transpose(0, 2, 1).astype(np.float64)
                flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
                for k in (0, 1):
                    A = df.ridge(flat(X[fold == k]), flat(Y[fold == k]), 1e-3)
                    e[h, :, n] += ((Y[fold != k] - X[fold != k] @ A.T) ** 2).sum((0, 1))
                    tot[h, :, n] += (Y[fold != k] ** 2).sum((0, 1))
        sh[name] = (e, tot)
    print("share of the response explained out of sample after 6 / 12 / 18 / 24 h: fixed frame | moving frame | both")
    for g, (p0, p1) in rows.items():
        for bn, (lo, hi) in df.rm.BANDS.items():
            print(f"  {g:5s} {bn:7s} " + " | ".join(" ".join(f"{1 - x[0][h, p0:p1, lo:hi + 1].sum() / x[1][h, p0:p1, lo:hi + 1].sum():.2f}" for h in range(4)) for x in sh.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["test", "flows", "fit"])
    ap.add_argument("--out", default="runs/topo/frame/it0")
    ap.add_argument("--pushed", default="runs/topo/frame/push")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--tables", default="runs/topo/memory_all/pi_cmap2JMq.pt", help="whose climate the collection's anomalies are about")
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    {"test": test, "flows": flows, "fit": fit}[a.mode](a)


if __name__ == "__main__":
    main()
