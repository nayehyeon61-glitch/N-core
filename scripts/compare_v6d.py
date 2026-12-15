"""design.md §41: core6dx4 (v6 on the dual core) against core6rx4 (v6 on the vertex core) on the same 48 dates of 2018,
paired by initial date (bootstrap of the date means), and the energy books of the two.

    python scripts/compare_v6d.py RESULT.json [OUT.json] [--key v6d] [--ref REF.json:v6r]

``--key``: the variant of RESULT.json; ``--ref``: the evaluation and variant it is compared with (§42: core6dkx4
against core6dx4, ``--key v6dk --ref docs/results/pifield/eval_2018_v6d.json:v6d``)."""
import json
import sys

import numpy as np

argv, opt = [], {"key": "v6d", "ref": "docs/results/pifield/eval_2018_v6r.json:v6r"}
it = iter(sys.argv[1:])
for x in it:
    if x.startswith("--"):
        opt[x[2:]] = next(it)
    else:
        argv.append(x)
ref_path, ref_key = opt["ref"].rsplit(":", 1)
new = json.load(open(argv[0]))
old = json.load(open(ref_path))
a, b = new[opt["key"]], old[ref_key]
assert new["meta"]["dates"] == old["meta"]["dates"]
rng = np.random.default_rng(0)
out = {}
for key in ("z500_mse_mean_ic", "z500_mse_member_ic", "z500_crps_centred_ic"):
    x, y = np.asarray(a[key]), np.asarray(b[key])
    f = np.sqrt if "mse" in key else (lambda v: v)
    rows = []
    for d in range(x.shape[1]):
        idx = rng.integers(0, len(x), (4000, len(x)))
        diff = f(x[idx, d].mean(1)) - f(y[idx, d].mean(1))
        rows.append([round(float(f(x[:, d].mean()) - f(y[:, d].mean())), 2), round(float(np.percentile(diff, 2.5)), 2),
                     round(float(np.percentile(diff, 97.5)), 2), int((x[:, d] < y[:, d]).sum())])
    out[key[5:-3]] = rows
print(json.dumps(out))
for v in ("z500", "t850", "u250", "q700"):
    print(v, "mean", [round(t, 3 if v != "z500" else 0) for t in a["rmse_mean"][v]])
    print(v, f"{ref_key:4s}", [round(t, 3 if v != "z500" else 0) for t in b["rmse_mean"][v]])
for lev in ("500",):
    for band in ("n1-5", "n6-12", "n13-24", "n25-40"):
        print("KE", lev, band, [round(t, 2) for t in a["ke_ratio"][lev][band]][::3], ref_key, [round(t, 2) for t in b["ke_ratio"][lev][band]][::3])
print("spread z500 d1/5/10", [round(a["spread"]["z500"][i]) for i in (0, 4, 9)], ref_key, [round(b["spread"]["z500"][i]) for i in (0, 4, 9)])
print("budget", a.get("budget_wm2"), f"\n  {ref_key}", b.get("budget_wm2"))
print("pi", {k: v for k, v in a.get("pi_wm2", {}).items() if not k.startswith("law_")}, f"\n  {ref_key}",
      {k: v for k, v in b.get("pi_wm2", {}).items() if not k.startswith("law_")})
print("failed", a["failed"], "seconds", a["seconds"], "limited", a.get("limited_steps"), b.get("limited_steps"))
json.dump(out, open(argv[1], "w"), indent=1) if len(argv) > 1 else None
