"""What a run of eq_ipinn.py learned about its equation (design.md §62): the coefficient profile of every term and
the integral transfer h⁽ᵏ⁾_nm the network gives it from its structure, by band of total wavenumber.

    python -I scripts/discovery/eq_report.py runs/eqipinn/j3s/eq.pt [--json out.json]

The last block answers "does the integral structure tell the terms apart?": the spread of log|h| and of the phase
across the terms, against their spread over the harmonics of one term. Needs no world (reads the saved tables only).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

BANDS = {"n1-5": (1, 5), "n6-12": (6, 12), "n13-20": (13, 20), "n21-30": (21, 30)}


def transfer(d: dict):
    """h⁽ᵏ⁾ [K, L, Kh] (complex) of an exported equation, as ``EquationIntegral.transfer`` computes it."""
    st = d["state"]
    feats, desc, nm = st["feats"], st["desc"], st["nm"]
    K, Kh, L = desc.shape[0], feats.shape[0], d["term_scale"].shape[-1]
    if d["cond"] == "none":
        return torch.ones(K, L, Kh, dtype=torch.complex128), nm
    comp = d["cond"] == "comp"
    x = feats if comp else torch.cat([feats[None].expand(K, Kh, -1), desc[:, None].expand(K, Kh, -1)], -1)
    for i in (0, 2, 4):
        x = x @ st[f"h_net.{i}.weight"].T + st[f"h_net.{i}.bias"]
        if i < 4:
            x = torch.tanh(x)
    if comp:  # log h = U_0 + Σ_j e_kj U_j
        parts = torch.cat([torch.ones_like(desc[:, :1]), desc], 1)
        out = torch.einsum("kd,hdl->klh", parts, x.view(Kh, desc.shape[1] + 1, 2 * L))
    else:
        out = x.permute(0, 2, 1)
    loga, phi = out[:, :L], out[:, L:]
    n = nm[:, 0]
    if d.get("center", False):
        loga = loga - loga[..., n > 0].mean(-1, keepdim=True)
    if d["cap_n"] > 0:
        loga = torch.where((n >= d["cap_n"])[None, None, :], loga.clamp(max=0.0), loga)
    return torch.polar(loga.exp(), phi), nm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eq")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    d = torch.load(a.eq, weights_only=False)
    st = d["state"]
    bodies = d["bodies"]
    prof = st["theta"] @ st["vb"].T  # [K, L] normalised
    coef = prof * d["t_scale"][None] / d["term_scale"]
    h, nm = transfer(d)
    n = nm[:, 0]
    out = {"cond": d["cond"], "terms": {}}
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print(f"cond = {d['cond']}, vertical basis {st['vb'].shape[1]}, bound on the static stability {d.get('gamma_clamp')}")
    for k, b in enumerate(bodies):
        rec = {"a": prof[k].tolist(), "coef": coef[k].tolist(), "sign": d.get("sign", [0] * len(bodies))[k]}
        print(f"\n{b}\n   a(σ, top → bottom): {prof[k].numpy()}")
        print(f"   c mid-layer: {float(coef[k, coef.shape[1] // 2]):.4g}")
        for name, (lo, hi) in BANDS.items():
            sel = (n >= lo) & (n <= hi)
            mod = h[k][:, sel].abs().mean()
            ph = torch.rad2deg(torch.angle(h[k][:, sel])).mean()
            rec[name] = {"mod": float(mod), "phase_deg": float(ph)}
        print("   |h| " + ", ".join(f"{nme} {rec[nme]['mod']:.3f}" for nme in BANDS)
              + ";  phase " + ", ".join(f"{nme} {rec[nme]['phase_deg']:+.1f}°" for nme in BANDS))
        out["terms"][b] = rec
    if d["cond"] != "none" and len(bodies) > 1:
        sel = n > 0
        la, ph = h[..., sel].abs().log(), torch.angle(h[..., sel])
        across = {"log|h|": float(la.std(0).mean()), "phase_deg": float(torch.rad2deg(ph.std(0).mean()))}
        within = {"log|h|": float(la.std(-1).mean()), "phase_deg": float(torch.rad2deg(ph.std(-1).mean()))}
        out["spread"] = {"across_terms": across, "within_term": within}
        print(f"\nspread of the transfer across the terms: log|h| {across['log|h|']:.4f}, phase {across['phase_deg']:.2f}°"
              f"   (over the harmonics of one term: {within['log|h|']:.4f}, {within['phase_deg']:.2f}°)")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
