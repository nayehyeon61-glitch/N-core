#!/bin/bash
# 16:00 KST: exp II (base + 0.6B with / without LoRA) → in-core check of the selected formulas → exp I queue
cd /home/user/N-core
while pgrep -f "scripts/discovery/exp2.py" >/dev/null; do sleep 20; done
B=(--base "Dl(Pa)" "Ta" "Dl(Ta)" "Dl(Lap(Ta))")
[ -f runs/discovery/exp2_T4_nolora/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T4_nolora --library rot --lora "" "${B[@]}" > runs/discovery/exp2_T4_nolora.out 2>&1
[ -f runs/discovery/exp2_T5/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T5 --library rot --residual-prompt "${B[@]}" > runs/discovery/exp2_T5.out 2>&1
readarray -t F < <(python -I -c '
import json
for tag in ("exp2_T4", "exp2_T4_nolora", "exp2_T5"):
    s = json.load(open(f"runs/discovery/{tag}/summary.json"))
    for seed, v in s["seeds"].items():
        e = v.get("LLM", {}).get("selected")
        if e: print(f"{tag[5:]}_{seed}=" + e["expr"])
')
F+=("BASE4=Add(Mul(cz, Dl(Pa)), Add(Mul(cz, Ta), Add(Mul(cz, Dl(Ta)), Mul(cz, Dl(Lap(Ta))))))")
NCORE_THREADS=4 python -I scripts/discovery/exp2_core.py --formula "${F[@]}" --out runs/discovery/exp2_core_base.json > runs/discovery/exp2_core_base.out 2>&1
sed -n '/^cd \/home\/user\/ncore_exp1/,$p' runs/discovery/q/exp1_queue.sh > /tmp/exp1_part.sh
sh /tmp/exp1_part.sh
