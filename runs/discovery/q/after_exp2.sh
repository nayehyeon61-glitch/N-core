#!/bin/bash
cd /home/user/N-core
while pgrep -f "scripts/discovery/exp2.py" >/dev/null 2>/dev/null; do sleep 20; done
readarray -t F < <(python -I -c '
import json
s=json.load(open("runs/discovery/exp2_T2/summary.json"))
for seed,v in s["seeds"].items():
    e=v.get("LLM",{}).get("selected")
    if e: print(f"LLM{seed}="+e["expr"])
')
F+=("LIB=Add(Mul(cz, Dl(Ta)), Add(Mul(cz, Dl(Tm)), Add(Mul(cz, Dl(Lap(Ta))), Add(Mul(cz, Dl(Pa)), Add(Mul(cz, Ta), Add(Mul(cz, Tm), Add(Mul(cz, Pa), Add(Mul(cz, Z), Mul(cz, Mul(Tz, omega_p))))))))))")
NCORE_THREADS=4 python -I scripts/discovery/exp2_core.py --formula "${F[@]}" --scales 0.5 1 1.5 2 --out runs/discovery/exp2_core.json > runs/discovery/exp2_core.out 2>&1
sh runs/discovery/q/exp1_queue.sh
