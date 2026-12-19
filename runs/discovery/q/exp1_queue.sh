#!/bin/sh
# exp I, one process per (task, seed, method group): one long process grew to 14 GB and was OOM-killed twice
# exp II first (the main line): prompt with Dl correlations, with and without the stage-1 LoRA
cd /home/user/N-core
[ -f runs/discovery/exp2_T4/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T4 --library rot --base "Dl(Pa)" "Ta" "Dl(Ta)" "Dl(Lap(Ta))" > runs/discovery/exp2_T4.out 2>&1
[ -f runs/discovery/exp2_T4_nolora/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T4_nolora --library rot --lora "" --base "Dl(Pa)" "Ta" "Dl(Ta)" "Dl(Lap(Ta))" > runs/discovery/exp2_T4_nolora.out 2>&1
[ -f runs/discovery/exp2_T3/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T3 --library rot > runs/discovery/exp2_T3.out 2>&1
[ -f runs/discovery/exp2_T3_base/summary.json ] || NCORE_THREADS=4 python -I scripts/discovery/exp2.py --out runs/discovery/exp2_T3_base --library rot --lora "" > runs/discovery/exp2_T3_base.out 2>&1
cd /home/user/ncore_exp1
run() { # task seed methods...
  t=$1; s=$2; shift 2; tag=$(echo "$@" | tr ' ' '_')
  out=runs/discovery/exp1_$t/s${s}_$tag; mkdir -p $out
  [ -f $out/summary.json ] && grep -q '"failed"\|"selected"' $out/summary.json && return
  PYTHONPATH=/home/user/ncore_exp1 python scripts/discovery/exp1.py --task $t --seeds $s --methods "$@" \
    --out $out --stage1 runs/discovery/stage1 > $out.out 2>&1
}
run hidden_struct 7 C E; run hidden_struct 7 D E_noft
run original 7 C E; run original 7 D E_noft
run hidden_coef 7 E_noft
for s in 17 37; do for t in hidden_struct original hidden_coef; do run $t $s C E; run $t $s D E_noft; done; done
