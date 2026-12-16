"""Quadrature points on the orientation space SO(3)/I of the icosahedral mesh (design.md §51).

A function on the sphere that the mesh leaves behind as its own imprint is invariant under the icosahedral group I,
so it lives in the I-invariant harmonics h_l (l = 0, 6, 10, 12, 15, 16, 18, 20, …). Averaging forecasts made on K
orientations g_1 = 1, g_2, …, g_K multiplies the degree-l imprint by r_l = |Σ_k h_l∘g_k⁻¹| / (K |h_l|), so r_l = 0 for
every l ≥ 6 would be the full group integral over SO(3)/I (the Poincaré sphere S³/2I). With few points r_l cannot vanish
for all l; this script minimises Σ_l w_l r_l² over the K − 1 free rotations, with the kernel
⟨h_l, h_l∘g⟩ ∝ Σ_{R, R'∈I} P_l(Ra · gR'a) of a generic axis a.

    python scripts/orientation_design.py OUT.json [--K 2,4] [--trials 16] [--fixed ROTVECS.json]

``--fixed``: a JSON list of rotation vectors (the first [0, 0, 0]) kept as the first points; only the other K − len
points are optimised (nested designs: K = 8 that contains the K = 4 points already run).
"""
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
from ncore.manifold.symmetry import icosahedral_rotations  # noqa: E402

LS = (6, 10, 12, 15, 16, 18, 20)
W = {6: 1.0, 10: 1.0, 12: 0.5, 15: 0.3, 16: 0.3, 18: 0.2, 20: 0.2}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = {}
    it = iter(sys.argv[1:])
    for x in it:
        if x.startswith("--"):
            opt[x[2:]] = next(it)
    Ks = [int(k) for k in opt.get("K", "2,4").split(",")]
    trials = int(opt.get("trials", 16))
    fixed = [np.eye(3)]
    if "fixed" in opt:
        fixed = list(Rotation.from_rotvec(np.array(json.load(open(opt["fixed"])), dtype=float)).as_matrix())
    I = np.array(icosahedral_rotations())
    a = np.array([0.3, -0.5, 0.81])
    A = I @ (a / np.linalg.norm(a))

    def kern(l, g):
        return eval_legendre(l, A @ (A @ g.T).T).sum()

    k1 = {l: kern(l, np.eye(3)) for l in LS}

    def resid(rots):
        return {l: float(np.sqrt(max(sum(kern(l, p.T @ q) for p in rots for q in rots), 0) / (len(rots) ** 2 * k1[l])))
                for l in LS}

    def mats(p, K):
        return fixed + list(Rotation.from_rotvec(p.reshape(K - len(fixed), 3)).as_matrix())

    out = {"degrees": LS, "weights": W}
    for K in Ks:
        best = None
        for t in range(trials):
            p0 = Rotation.random(K - len(fixed), random_state=1000 * K + t).as_rotvec().ravel()
            r = minimize(lambda p: sum(W[l] * v ** 2 for l, v in resid(mats(p, K)).items()), p0, method="L-BFGS-B")
            best = r if best is None or r.fun < best.fun else best
        rots = mats(best.x, K)
        rnd = [resid(mats(Rotation.random(K - len(fixed), random_state=s).as_rotvec().ravel(), K)) for s in range(50)]
        rvec = [Rotation.from_matrix(m).as_rotvec().tolist() for m in rots]
        out[str(K)] = {"rotvec": rvec, "residual": resid(rots),
                       "random_mean": {l: float(np.mean([x[l] for x in rnd])) for l in LS},
                       "random_rotvec": [Rotation.from_matrix(m).as_rotvec().tolist() for m in fixed]
                       + Rotation.random(K - len(fixed), random_state=7).as_rotvec().tolist()}
        print(K, {l: round(v, 3) for l, v in out[str(K)]["residual"].items()}, "random",
              {l: round(v, 3) for l, v in out[str(K)]["random_mean"].items()}, flush=True)
    json.dump(out, open(args[0], "w"), indent=1)


if __name__ == "__main__":
    main()
