"""Data for the noise structure of the equation (design.md §62.16): what a world that holds the LLM equation leaves
after one day, and what the candidates of a noise amplitude g(x) can read.

For every start day (2016 = fit, 2017 = selection; 2018/2020 stay untouched for the forecast test) of the
deterministic world RUN (scripts/discovery/eq_ipinn.py: Π tables, transfer and equation):

  e        [N, L, V]  one-day temperature residual in K: balanced ERA5 of the next day − the world's day
  ctx      the features of the grammar at the start state (T, q, omega_p, p, Ta, Tz, Tm, Z, D, Pa), [N, L, V] each
  g_om, g_rest        the day's mean of the equation's two parts in K/s: the change of the static stability times
           ω/p, and the other terms (what the SPPT-form noise of §62.15 multiplies)

    python -I scripts/discovery/noise_data.py --run runs/eqipinn/kcomp2/best --q-cap --out runs/noise/data.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ncore.discovery import grammar as G  # noqa: E402
from ncore.discovery import periods  # noqa: E402
from ncore.discovery.eq_integral import Attached, EquationIntegral, q_saturation  # noqa: E402
from ncore.discovery.pi_target import PiTarget, r0_world  # noqa: E402
from ncore.device import save_host  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--run", required=True, help="a run of eq_ipinn.py (pi_field.pt, h.pt, eq.pt)")
ap.add_argument("--q-cap", action="store_true", help="a run saved before §62.12: cap the moisture its terms see")
ap.add_argument("--ref", action="store_true",
                help="also the residual of R0 (the integral PINN's world without the equation), e0: how much of the "
                     "stationary noise the equation has already explained")
ap.add_argument("--n-fit", type=int, default=72)
ap.add_argument("--n-val", type=int, default=36)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--out", default="runs/noise/data.pt")
ap.add_argument("--add-ops", action="store_true",
                help="only add the mesh operators (lap, dlam) to the existing file OUT, collected before they were saved")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
t_start = time.time()
P = PiTarget(a.data, r0_world(os.path.join(a.run, "pi_field.pt"), os.path.join(a.run, "h.pt")))
eq = EquationIntegral.load(P, torch.load(os.path.join(a.run, "eq.pt"), weights_only=False))
if a.q_cap:
    eq.q_cap = True
att = Attached(P, eq)
m, pi, fc, core = P.model, P.pi, P.fc, P.core
rows = pi.rows["temp"]


def mesh_operators() -> dict:
    """The A-cell Laplacian and ∂/∂λ as matrices (x @ M), as ``pi_data.py`` saves them: with them the candidates that
    use Lap / Dl are evaluated from the file alone (``grammar.LapOp``), and no world has to be built for the loop."""
    V = core.area_cell.shape[-1]
    with torch.no_grad():
        eye = torch.eye(V, dtype=core.dsigma.dtype)
        return {"lap": core.lap_cells(eye).double().contiguous().to_sparse(),
                "dlam": pi.rotate(core, eye).double().contiguous()}


if a.add_ops:
    res = torch.load(a.out, weights_only=False)
    res.update(mesh_operators())
    save_host(res, a.out)
    print(f"added lap, dlam to {a.out} ({time.time() - t_start:.0f} s)")
    sys.exit(0)
R0 = PiTarget(a.data) if a.ref else None


def dates(year, n):
    # one year as before; the fit days go over NCORE_FIT_YEARS when a longer record is named (periods.py)
    return periods.dates_over(year if isinstance(year, list) else [year], n)


@torch.no_grad()
def collect(dd):
    out = {"e": [], "g_om": [], "g_rest": [], "doy": [], **{k: [] for k in G.STATE}, **({"e0": []} if a.ref else {})}
    for i in range(0, len(dd), a.batch):
        d = dd[i:i + a.batch]
        s, doy, x0, t0 = P.states(d)
        f = P.context(s, doy)
        if eq.q_cap:  # as the terms see it: the moisture capped at saturation (§62.12)
            f["q"] = torch.minimum(f["q"], q_saturation(f["T"], f["p"]).to(f["q"].dtype))
        for k in G.STATE:
            out[k].append(f[k].expand_as(f["T"]).float())
        x1, _ = fc.initial_state([str(np.datetime64(x) + np.timedelta64(1, "D")) for x in d])
        truth = pi.pack_state(m.balance(m.encode({k: v.to(core.dsigma.dtype) for k, v in x1.items()})))[:, rows]
        att.doy, eq.acc = doy, {}
        pi.reset()
        y = m(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
        day = pi.pack_state(m._last[1] if getattr(m, "continuous_mesh", False) and m._last is not None
                            else m.encode(y))[:, rows]
        out["e"].append((truth - day).float())
        out["g_om"].append((eq.acc["om"] / eq.acc["n"]).float())
        out["g_rest"].append((eq.acc["rest"] / eq.acc["n"]).float())
        out["doy"].append(doy)
        eq.acc = None
        if R0 is not None:
            R0.pi.reset()
            R0.model(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            out["e0"].append((truth - R0.pi.pack_state(R0.model._last[1])[:, rows]).float())
        print(f"  {d[-1]}  e rms {float(out['e'][-1].square().mean().sqrt()):.3f} K  "
              f"({time.time() - t_start:.0f} s)", flush=True)
    return {k: torch.cat(v) for k, v in out.items()}


res = {"fit": collect(dates(periods.fit_years() if periods.is_set() else 2016, a.n_fit)), "val": collect(dates(periods.val_year(), a.n_val)),
       "area": eq.area.float(), "lat": torch.asin(torch.as_tensor(core.ops.unit_xyz)[:, 2].clamp(-1, 1)).float(),
       "bodies": eq.bodies, "run": a.run, "q_cap": eq.q_cap,
       "rows_temp": list(range(*rows.indices(pi.P))) if isinstance(rows, slice) else [int(r) for r in rows],
       "P": int(pi.P), "n_max": int(pi.n_max), **mesh_operators()}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
save_host(res, a.out)
print(f"saved {a.out} ({time.time() - t_start:.0f} s)")
