#!/bin/bash
# 20:00 KST: T6 search → in-core check of both the selected (simplest within 90 %) and the best-val formula → exp I
cd /home/user/N-core
while pgrep -f "scripts/discovery/exp2.py" >/dev/null; do sleep 20; done
readarray -t F < <(python -I -c '
import json
s = json.load(open("runs/discovery/exp2_T6/summary.json"))
for seed, v in s["seeds"].items():
    for m in ("LLM", "RANDOM"):
        r = v.get(m)
        if not r: continue
        print(f"{m}{seed}sel=" + r["selected"]["expr"])
        best = max(r["front"], key=lambda f: f["val"])
        if best["expr"] != r["selected"]["expr"]:
            print(f"{m}{seed}best=" + best["expr"])
')
[ -f runs/discovery/exp2_core_T6.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2_core.py --formula "${F[@]}" --out runs/discovery/exp2_core_T6.json > runs/discovery/exp2_core_T6.out 2>&1
sed -n '/^cd \/home\/user\/ncore_exp1/,$p' runs/discovery/q/exp1_queue.sh > /tmp/exp1_part.sh
sh /tmp/exp1_part.sh
