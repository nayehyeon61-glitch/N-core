"""Where the mesh's group breaks the zonal group (design.md §58): A has a 5-fold axis at the poles, so the mesh is
invariant under C₅ ⊂ SO(2) only and couples Y_nm with Y_n,m±5k. Compares the complex one-day transfer g_nm and the
explained variance of the residual for m ≡ 0 (mod 5) against the other m, degree band by degree band.

    python -I scripts/ftc/so2_imprint.py --sums DIR/sums.pt
"""
import argparse

import torch

ROWS = {"zeta": slice(0, 13), "temp": slice(13, 26), "lnps": slice(26, 27)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sums", required=True)
    a = p.parse_args()
    acc = torch.load(a.sums, weights_only=False)["acc"]
    nm = acc["nm"]
    RP, PP, DR, DD, RR = (acc[k].sum(0) for k in ("yRP", "yPP", "yDR", "yDD", "yRR"))
    for lo, hi in ((5, 12), (13, 20), (21, 30)):
        band = (nm[:, 0] >= lo) & (nm[:, 0] <= hi) & (nm[:, 1] > 0)
        for f, r in ROWS.items():
            out = []
            for name, sel in (("m≡0 (5)", band & (nm[:, 1] % 5 == 0)), ("other m", band & (nm[:, 1] % 5 != 0))):
                g = RP[sel][:, r].sum(0) / PP[sel][:, r].sum(0)
                e = 1 - (DD[sel][:, r] - 2 * DR[sel][:, r].real + RR[sel][:, r]).sum() / DD[sel][:, r].sum()
                out.append(f"{name}: |g| {float(g.abs().mean()):.3f} realised expl {float(e):.3f}")
            print(f"n{lo}-{hi} {f:5s} " + " | ".join(out))


if __name__ == "__main__":
    main()
