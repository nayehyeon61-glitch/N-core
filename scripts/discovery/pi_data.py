"""Experiment II data: states, the targets of a candidate term and its inputs, saved once so the search runs without the
core (2016 = fit, 2017 = selection; 2018/2020 stay untouched for the forecast test).

Targets (K/s on A's cells):
  y_res     what the EQUATIONS lack: the one-day temperature residual of the core alone (no Π), as a tendency,
            (balanced ERA5 of the next day − the core's day) / 86400. The target of the equation-first order of §62:
            the LLM forms the equation before any integral PINN is trained on it.
  y_res_pi  the same residual of the core with its trained integral PINN (R0): what is left for new terms.
  y_law, y_all   the trained integral PINN's temperature forcing (law part / all): the 12-19 target, where the LLM
            summarised the integral PINN instead of preceding it."""
import argparse, os, time
import numpy as np, torch
from ncore.discovery import periods
from ncore.discovery.pi_target import PiTarget

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("NCORE_DATA", "data/era5_5p625_daily"))
ap.add_argument("--out", default="runs/discovery/pi_data.pt")
ap.add_argument("--n-train", type=int, default=24)
ap.add_argument("--n-val", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
t0 = time.time()
P = PiTarget(a.data)
core = P.core


def dates(year, n):
    # one year as before; the fit days go over NCORE_FIT_YEARS when a longer record is named (periods.py)
    return periods.dates_over(year if isinstance(year, list) else [year], n)


def residual_T(x0, t0, dd):
    """(next day's balanced truth − the core's day) / 86400 in the temperature rows, without and with the Π field."""
    m, pi, fc = P.model, P.pi, P.fc
    nxt = [str(np.datetime64(d) + np.timedelta64(1, "D")) for d in dd]
    x1, _ = fc.initial_state(nxt)
    r = pi.rows["temp"]
    pack = lambda st: pi.pack_state(st)[:, r].double()  # noqa: E731
    with torch.no_grad():
        truth = pack(m.balance(m.encode({k: v.to(core.dsigma.dtype) for k, v in x1.items()})))
        out = []
        for with_pi in (False, True):
            core.pi = pi if with_pi else None
            pi.reset()
            m(x0, {"time": t0, "cosz_offsets_h": fc.cosz})
            out.append((truth - pack(m._last[1])) / m.step_seconds)
        core.pi = pi
    return out


def collect(dd):
    out = []
    for i in range(0, len(dd), 4):
        s, doy, x0, t0 = P.states(dd[i:i + 4])
        f = P.context(s, doy)
        y_res, y_res_pi = residual_T(x0, t0, dd[i:i + 4])
        out.append({**{k: f[k] for k in ("T", "q", "omega_p", "p", "Ta", "Tz", "Tm", "Z", "Pa", "D")},
                    **{g: f[g] for g in ("Gl", "Gt") if g in f},  # the regimes' static gates (§62.21, §63)
                    "y_all": P.forcing_T(s, doy), "y_law": P.forcing_T(s, doy) - P.source_T(doy),
                    "y_res": y_res, "y_res_pi": y_res_pi,
                    "w": core.area_cell * f["dp"], "dates": dd[i:i + 4]})
        out[-1] = {k: (v.double() if torch.is_tensor(v) else v) for k, v in out[-1].items()}
    return out


V = core.area_cell.shape[-1]
with torch.no_grad():
    lap = core.lap_cells(torch.eye(V, dtype=core.dsigma.dtype)).double().contiguous()  # row i = Δe_i, so x @ lap = Δx
from ncore.stochastic.pifield import mode_degrees  # noqa: E402
from ncore.device import save_host  # noqa: E402

with torch.no_grad():  # ∂/∂λ on A's cells (the generator of rotations about the axis, the Π law's "dx" regressor)
    dlam = P.pi.rotate(core, torch.eye(V, dtype=core.dsigma.dtype)).double().contiguous()
pack = {"dlam": dlam, "train": collect(dates(periods.fit_years() if periods.is_set() else 2016, a.n_train)), "val": collect(dates(periods.val_year(), a.n_val)), "lap": lap.to_sparse(),
        "fwd": core.hm_fwd.double(), "inv": core.hm_inv.double(), "deg": mode_degrees(core, P.pi.degree_map)}
save_host(pack, a.out)
print(f"saved {a.out} ({time.time() - t0:.0f} s)")
