#!/bin/bash
# 17:10 KST: exp II (T5) → in-core check (T4, T5, BASE4) → stage-1 LoRA on exp-II variables → exp II T6 → in-core → exp I
cd /home/user/N-core
while pgrep -f "scripts/discovery/exp2.py" >/dev/null; do sleep 20; done
B=(--base "Dl(Pa)" "Ta" "Dl(Ta)" "Dl(Lap(Ta))")
formulas() {  # NAME=EXPR lines of the LLM selections of the given runs
  python -I -c '
import json, sys
for tag in sys.argv[1:]:
    s = json.load(open(f"runs/discovery/{tag}/summary.json"))
    for seed, v in s["seeds"].items():
        e = v.get("LLM", {}).get("selected")
        if e: print(f"{tag[5:]}_{seed}=" + e["expr"])
' "$@"
}
readarray -t F < <(formulas exp2_T4 exp2_T4_nolora exp2_T5)
F+=("BASE4=Add(Mul(cz, Dl(Pa)), Add(Mul(cz, Ta), Add(Mul(cz, Dl(Ta)), Mul(cz, Dl(Lap(Ta))))))")
[ -f runs/discovery/exp2_core_base.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2_core.py --formula "${F[@]}" --out runs/discovery/exp2_core_base.json > runs/discovery/exp2_core_base.out 2>&1
[ -f runs/discovery/stage1_pi/holdout.json ] || NCORE_THREADS=4 python -I scripts/discovery/stage1_pi.py --out runs/discovery/stage1_pi > runs/discovery/stage1_pi.out 2>&1
[ -f runs/discovery/exp2_T6/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T6 --library rot --residual-prompt --lora runs/discovery/stage1_pi/lora.pt "${B[@]}" > runs/discovery/exp2_T6.out 2>&1
readarray -t F < <(formulas exp2_T6)
[ -f runs/discovery/exp2_core_T6.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2_core.py --formula "${F[@]}" --out runs/discovery/exp2_core_T6.json > runs/discovery/exp2_core_T6.out 2>&1
sed -n '/^cd \/home\/user\/ncore_exp1/,$p' runs/discovery/q/exp1_queue.sh > /tmp/exp1_part.sh
sh /tmp/exp1_part.sh
