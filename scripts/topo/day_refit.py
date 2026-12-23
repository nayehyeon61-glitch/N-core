"""What repeats every year in the day's error, taken off at its two origins (design.md §65.30).

The yearly part of the errors after 6, 12, 18 and 24 h (mean, cosine, sine of the season per row and mode) is split into
what grows with the hour and what is there after six hours and stays,

    e_h = R_h J + b,

J a standing source of the Π field (what the core's day lacks; R the response to a constant source), b the offset between
nature's state and the core's own: what the start from an analysis turns into within hours. J goes into the core as a
source behind the transfer (``src_after``), b only into what is read off the core (``offset``). Both come from one ridge problem in
units of the pushes and of the error's own size.

The offset is exact, the source is only as good as R, and R, a mean over the days and places of a degree, says 0.4 of what a
standing source leaves after 24 h (measured with the world f1): so ``--parts offset`` is the default, and a source is
fitted on top of it only with its effect measured again (``--parts offset+source`` on the collection of the world that has
the offset, and so on).

    python scripts/topo/day_refit.py --collection runs/topo/frame/it0 --world runs/topo/subgrid/world.arg --name f2
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import day_frame as df  # noqa: E402

ROOT = df.ROOT


def split(C, R, size, lam, steps=200, tol=1e-4, source=True, offset=True):
    """C [3, 4P, M] → (J [3, P, M] per day, b [3, P, M]) and the share of C, in units of ``size`` [4P, N + 1], that both leave."""
    import torch
    P = R.P
    deg = torch.as_tensor(R.deg)
    w = torch.tensor(1.0 / np.where(size > 0, size, np.inf), dtype=torch.float32)[:, deg]
    amp = torch.tensor(R.amp, dtype=torch.float32)[:, deg] * float(source)
    off = torch.tensor(size[:P], dtype=torch.float32)[:, deg] * float(offset)
    amp[:, deg == 0], off[:, deg == 0] = 0, 0
    y = w * torch.tensor(C, dtype=torch.float32)
    A = lambda u: w * (R.forward(amp * u[:, :P]) + (off * u[:, P:]).repeat(1, 4, 1))  # noqa: E731

    def At(r):
        r = w * r
        return torch.cat([amp * R.transpose(r), off * r.view(len(r), 4, P, -1).sum(1)], 1)

    b = At(y)
    u, r, p = torch.zeros_like(b), b.clone(), b.clone()
    dot = lambda x, z: (x * z).sum((1, 2), keepdim=True)  # noqa: E731
    rr = dot(r, r)
    r0 = rr.clone()
    for k in range(steps):
        q = At(A(p)) + lam * p
        al = rr / dot(p, q)
        u, r = u + al * p, r - al * q
        new = dot(r, r)
        if float((new / r0).max()) < tol**2:
            break
        p, rr = r + new / rr * p, new
    left = y - A(u)
    parts = {"source": R.forward(amp * u[:, :P]) * w, "offset": (off * u[:, P:]).repeat(1, 4, 1) * w}
    return (amp * u[:, :P]).numpy(), (off * u[:, P:]).numpy(), {"steps": k + 1, "left": (dot(left, left) / dot(y, y)).flatten().tolist(),
                                                              **{n: (dot(v, v) / dot(y, y)).flatten().tolist() for n, v in parts.items()}}


def vapour(a, tr, S, z, deg):
    """The yearly part of the vapour's error after 24 h [3, L, V], as a source per day."""
    import torch
    q = np.concatenate([np.load(os.path.join(p, "err_q.npy"), mmap_mode="r") for p in df.parts(os.path.join(ROOT, a.collection))])[tr]
    T, L, V = q.shape
    y = np.concatenate([(q[i:i + 64].reshape(-1, V) @ z["fwd"]).reshape(-1, L, len(deg)) for i in range(0, T, 64)]).astype(np.float32)
    C = df.shrunk(df.yearly(y, S), S, y, deg)
    return torch.tensor(C @ z["inv"].astype(np.float64))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="runs/topo/frame/it0")
    ap.add_argument("--response", default="runs/topo/frame/it0/response.npz")
    ap.add_argument("--train", type=int, nargs="+", default=[2013, 2014, 2015, 2016])
    ap.add_argument("--world", required=True)
    ap.add_argument("--name", default="f1")
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--parts", default="offset", help="offset, source, vapour (its yearly error of 24 h as a standing source), joined by +")
    a = ap.parse_args()
    import torch
    from ncore.stochastic.response import DayResponse
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    z = df.load(a.collection, ("err",), handed=True)
    dates = [dt.date.fromisoformat(str(d)) for d in z["dates"]]
    tr = np.array([d.year in a.train for d in dates])
    S = df.rm.season([d.timetuple().tm_yday - 1 for d in dates])[tr]
    y = z.pop("err")[tr]
    T, _, P, M = y.shape
    y = y.reshape(T, 4 * P, M)
    C = df.yearly(y, S)
    deg = z["deg"]
    size = np.stack([np.sqrt((y[:, :, deg == n].astype(np.float64) ** 2).mean((0, 2))) for n in range(int(deg.max()) + 1)], 1)
    C = df.shrunk(C, S, y, deg)
    R = DayResponse(os.path.join(ROOT, a.response), z["inv"])
    parts = {p.strip() for p in a.parts.split("+")}
    J, b, info = split(C, R, size, a.lam, source="source" in parts, offset="offset" in parts)
    print(f"{T} days; the yearly part of the error (mean, cosine, sine) in units of the days' error: {info['steps']} steps; made by the source "
          + " ".join(f"{v:.2f}" for v in info["source"]) + ", by the offset " + " ".join(f"{v:.2f}" for v in info["offset"]) + ", left "
          + " ".join(f"{v:.2f}" for v in info["left"]), flush=True)
    js = json.loads(open(a.world).read().partition("=")[2])
    t = torch.load(js["pi_field"]["tables"], map_location="cpu", weights_only=False)
    inv = z["inv"].astype(np.float64)
    add = lambda k, v: torch.tensor(v @ inv, dtype=t["src"].dtype) + (t[k] if t.get(k) is not None else 0)  # noqa: E731
    if "source" in parts:
        t["src_after"] = add("src_after", J)
    if "offset" in parts:
        t["offset"] = add("offset", b)
    if "vapour" in parts:
        t["src_q"] = t["src_q"] + vapour(a, tr, S, z, deg).to(t["src_q"].dtype)
    t["frame"] = {"collection": a.collection, "response": a.response, "train": a.train, "lam": a.lam, "parts": sorted(parts), "info": info}
    path = f"runs/topo/frame/pi_{a.name}.pt"
    torch.save(t, os.path.join(ROOT, path))
    js["pi_field"]["tables"] = path
    js["day_means"] = 4
    open(os.path.join(ROOT, f"runs/topo/{a.name}.arg"), "w").write(f"{a.name}={json.dumps(js)}")
    print(f"tables → {path}\nworld → runs/topo/{a.name}.arg")


if __name__ == "__main__":
    main()
