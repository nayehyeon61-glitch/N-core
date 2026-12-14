"""What the core keeps of the scales the two-manifold input reads, with and without the spectral cover (design.md §36).

As ``dual_weakness.py mismatch`` (§35.3), for the worlds given: kinetic energy per degree n ≤ 40 of the mesh state on
day 0…DAYS against the analysis of the same day read by the same input, and the ∇⁴ loss of kinetic energy (W/m²) on
those days. All σ layers, mass-weighted; harmonics fitted at the 2,562 vertices.

Usage: python scripts/cover_retention.py OUT.json SUBSTEPS DAYS NAME=JSON [NAME=JSON …] -- DATE [DATE …]"""
import datetime as dt
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dual_weakness import real_basis  # noqa: E402
from ncore.forecast import Forecaster, core_r  # noqa: E402


def main():
    out, substeps, days = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    k = sys.argv.index("--")
    worlds = dict(a.split("=", 1) for a in sys.argv[4:k])
    dates = sys.argv[k + 1:]
    torch.set_grad_enabled(False)
    base = {key: v for key, v in core_r().items() if key != "transport_correction"}
    base["n_substeps"] = substeps
    specs = {name: "core:" + json.dumps({**base, **json.loads(js)}) for name, js in worlds.items()}
    fc = Forecaster("data/era5_5p625_daily", specs, substeps=substeps)
    first = fc.models[next(iter(specs))]
    core, a = first.core, float(first.mesh.radius)
    B, deg = real_basis(first.mesh.xyz / a, 40)
    P = np.linalg.pinv(B)
    w_lev = core.dsigma.numpy() * 1e5 / 9.81

    def ke_per_degree(s):
        cz = s.zeta[0].double().numpy() @ P.T
        e = 0.5 * (cz ** 2) * (a * a) / np.maximum(deg * (deg + 1.0), 1)[None] / (4 * np.pi)
        return [float((w_lev[:, None] * e[:, deg == n]).sum()) for n in range(41)]

    def loss_per_degree(m, s):
        psi, _ = m.core.streamfunctions(s)
        fz = m.core.hyper_forcing(s)[0][0].double().numpy()
        r = (psi[0].double().numpy() @ P.T) * (fz @ P.T) / (4 * np.pi)  # −dKE/dt = ⟨ψ, ∂ζ/∂t⟩
        return [float((w_lev[:, None] * r[:, deg == n]).sum()) for n in range(41)]

    res = {"dates": dates, "days": days, "substeps": substeps, "worlds": specs,
           "ke": {n: [] for n in [*specs, "analysis"]}, "loss": {n: [] for n in specs}}
    band = lambda r, lo, hi: sum(r[lo:hi + 1])  # noqa: E731
    for d in dates:
        ana = []
        for j in range(days + 1):
            dj = (dt.datetime.strptime(d, "%Y-%m-%d") + dt.timedelta(days=j)).strftime("%Y-%m-%d")
            xj, _ = fc.initial_state(dj)
            ana.append(ke_per_degree(first.balance(first.encode(xj), None)))
        res["ke"]["analysis"].append(ana)
        x0, t0 = fc.initial_state(d)
        for name, m in fc.models.items():
            m._last = None
            s = m.balance(m.encode(x0), None)
            ke, loss, st = [ke_per_degree(s)], [loss_per_degree(m, s)], x0
            for j in range(days):
                st = m(st, {"time": t0 + 86400.0 * j, "cosz_offsets_h": fc.cosz})
                ke.append(ke_per_degree(m._last[1]))
                loss.append(loss_per_degree(m, m._last[1]))
            res["ke"][name].append(ke)
            res["loss"][name].append(loss)
            print(d, name, "KE/analysis n13-24", [round(band(r, 13, 24) / band(ana[i], 13, 24), 2) for i, r in enumerate(ke)],
                  "n25-40", [round(band(r, 25, 40) / band(ana[i], 25, 40), 2) for i, r in enumerate(ke)],
                  "| ∇⁴ loss n13-40 W/m²", [round(band(r, 13, 40), 2) for r in loss], flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
