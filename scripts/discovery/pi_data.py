"""Experiment II data: states, the integral PINN's temperature forcing and the inputs of a candidate term, saved once so
the search runs without the core (2016 = fit, 2017 = selection; 2018/2020 stay untouched for the forecast test)."""
import argparse, os, time
import numpy as np, torch
from ncore.discovery.pi_target import PiTarget
from ncore.dynamics.primitive import KAPPA

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/era5_5p625_daily")
ap.add_argument("--out", default="runs/discovery/pi_data.pt")
ap.add_argument("--n-train", type=int, default=24)
ap.add_argument("--n-val", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NCORE_THREADS", 4)))
t0 = time.time()
P = PiTarget(a.data)
core = P.core


def dates(year, n):
    return [str(np.datetime64(f"{year}-01-03") + np.timedelta64(int(d), "D")) for d in np.linspace(0, 355, n).astype(int)]


def collect(dd):
    out = []
    for i in range(0, len(dd), 4):
        s, doy, _, _ = P.states(dd[i:i + 4])
        cap = {}
        core.adiabatic_mode, core.adiabatic_fn = "candidate", lambda c: (cap.update(c), KAPPA * c["T"] * c["omega_p"])[1]
        with torch.no_grad():
            core.tendency(s)
        core.adiabatic_mode, core.adiabatic_fn = "original", None
        dp = core.layer_dp(torch.exp(s.lnps)) if core.hybrid is not None else \
            torch.exp(s.lnps).unsqueeze(-2) * core.dsigma[:, None]
        dp = core.layer_dp(torch.exp(s.lnps)) if core.hybrid is not None else \
            torch.exp(s.lnps).unsqueeze(-2) * core.dsigma[:, None]
        vv = core.vertex_view(s)
        xbar = P.pi.seasonal(P.pi.xbar, doy)
        lnp = torch.log(cap["p"].expand_as(s.temp))
        Ta = P.anomaly_T(s, doy)
        # column structure: ∂T/∂ln p (centred, one-sided at the ends) and the layer-mass mean of the anomaly
        Tz = torch.gradient(s.temp, dim=-2)[0] / torch.gradient(lnp, dim=-2)[0]
        Tm = ((Ta * dp).sum(-2, keepdim=True) / dp.sum(-2, keepdim=True)).expand_as(Ta)
        out.append({"T": cap["T"], "q": s.q, "omega_p": cap["omega_p"], "p": cap["p"].expand_as(s.temp),
                    "Tz": Tz, "Tm": Tm, "Z": vv.zeta,
                    "Pa": (s.lnps - xbar[:, P.pi.rows["lnps"]][:, 0])[:, None, :].expand_as(Ta),
                    "Ta": P.anomaly_T(s, doy), "D": core.DIV(s.u),
                    "y_all": P.forcing_T(s, doy), "y_law": P.forcing_T(s, doy) - P.source_T(doy),
                    "w": core.area_cell * dp, "dates": dd[i:i + 4]})
        out[-1] = {k: (v.double() if torch.is_tensor(v) else v) for k, v in out[-1].items()}
    return out


V = core.area_cell.shape[-1]
with torch.no_grad():
    lap = core.lap_cells(torch.eye(V, dtype=core.dsigma.dtype)).double().T.contiguous()  # x @ lap = Δx
from ncore.stochastic.pifield import mode_degrees  # noqa: E402

with torch.no_grad():  # ∂/∂λ on A's cells (the generator of rotations about the axis, the Π law's "dx" regressor)
    dlam = P.pi.rotate(core, torch.eye(V, dtype=core.dsigma.dtype)).double().T.contiguous()
pack = {"dlam": dlam, "train": collect(dates(2016, a.n_train)), "val": collect(dates(2017, a.n_val)), "lap": lap.to_sparse(),
        "fwd": core.hm_fwd.double(), "inv": core.hm_inv.double(), "deg": mode_degrees(core, P.pi.degree_map)}
torch.save(pack, a.out)
print(f"saved {a.out} ({time.time() - t0:.0f} s)")
