#!/usr/bin/env bash
# Full N-core equation discovery with Qwen3-4B on a CUDA machine:
#   LLM (Qwen3-4B + LoRA, GPU, bf16)  →  T-equation terms on top of the existing equations
#   →  in the dual-icosahedral primitive-equation core + integral PINN (Π, ipinn8 s200), 2018 forecasts (CPU)
#   →  experiment I (masked κTω/p, hidden coefficient, hidden structure) with the frozen exp-I code (b86b26b).
# The core and Π run on the CPU (the core has no CUDA path); only the LLM uses the GPU.
#
# Needs (from the repository root, branch claude/project-thread-b9shgt):
#   pip install -e ".[test,forecast]" scipy sympy transformers peft accelerate
#   ERA5 daily means 2015–2018 in data/era5_5p625_daily (docs/USAGE.md §1) and data/orography
#   the integral-PINN tables: a copy of the project folder ncore-ipinn (v6do_ipinn8_pi_s200.pt,
#   v6do_ipinn8cap_h_s200.pt, v6do_world_ipinn8cap.json) at $NCORE_IPINN
#   about 16 GB of GPU memory (4B LoRA SFT at micro-batch 8), 16 GB RAM, ~6 h (exp II ~2 h, exp I ~4 h)
#
# usage: NCORE_IPINN=/path/to/ncore-ipinn bash scripts/discovery/run_full_gpu.sh [model_dir] [skip_exp1]
set -euo pipefail
MODEL=${1:-models/Qwen3-4B-Instruct-2507}
SKIP_EXP1=${2:-0}
export NCORE_IPINN=${NCORE_IPINN:-ncore-ipinn}
export NCORE_THREADS=${NCORE_THREADS:-4}
R=runs/discovery
mkdir -p "$R"
[ -f "$NCORE_IPINN/v6do_ipinn8_pi_s200.pt" ] || { echo "integral-PINN tables not found in $NCORE_IPINN"; exit 1; }

# 0. the model (plain HTTPS per file: the hub API rate-limits anonymous snapshot downloads from shared IPs)
if [ ! -f "$MODEL/config.json" ]; then
  mkdir -p "$MODEL"
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
           model.safetensors.index.json model-00001-of-00003.safetensors model-00002-of-00003.safetensors \
           model-00003-of-00003.safetensors; do
    curl -fsSL -o "$MODEL/$f" "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/main/$f"
  done
fi

# 1. the target: Π's temperature law on 2016 (fit) and 2017 (select) states of the R0 world (σ core + ipinn8 s200)
[ -f $R/pi_data.pt ] || python -I scripts/discovery/pi_data.py --out $R/pi_data.pt

# 2. stage-1 LoRA on the experiment-II variables and prompt
[ -f $R/stage1_pi_q4b/holdout.json ] || python -I scripts/discovery/stage1_pi.py --llm "$MODEL" --micro 8 \
  --out $R/stage1_pi_q4b

# 3. search: the larger-LLM terms are the existing equation, Qwen3-4B adds terms on top (3 seeds × 6 rounds × 32)
B=(--base "Dl(Pa)" "Ta" "Dl(Ta)" "Dl(Lap(Ta))")
[ -f $R/exp2_q4b/summary.json ] || python -I scripts/discovery/exp2.py --llm "$MODEL" --lora $R/stage1_pi_q4b/lora.pt \
  --library rot --residual-prompt "${B[@]}" --out $R/exp2_q4b

# 4. in the core: R0 (full Π), Rm (Π without its T law), R2 = Rm + each formula, 12 ICs × 3 days.
#    The offline score does not decide alone (on the CPU run the best offline formula was worse in the core, and one
#    random formula broke it): every seed's selected and best formula is run on 2017 (choose) and 2018 (report).
readarray -t F < <(python -I -c '
import json
s = json.load(open("runs/discovery/exp2_q4b/summary.json"))
for seed, v in s["seeds"].items():
    for m in ("LLM", "RANDOM"):
        r = v.get(m)
        if not r: continue
        print(f"{m}{seed}sel=" + r["selected"]["expr"])
        best = max(r["front"], key=lambda f: f["val"])
        if best["expr"] != r["selected"]["expr"]:
            print(f"{m}{seed}best=" + best["expr"])
')
F+=("BASE4=Add(Mul(cz, Dl(Pa)), Add(Mul(cz, Ta), Add(Mul(cz, Dl(Ta)), Mul(cz, Dl(Lap(Ta))))))")
for Y in 2017 2018; do
  [ -f $R/exp2_core_q4b_$Y.json ] || python -I scripts/discovery/exp2_core.py --year $Y --formula "${F[@]}" \
    --out $R/exp2_core_q4b_$Y.json | tee $R/exp2_core_q4b_$Y.out
done

# 5. experiment I (masked κTω/p, hidden coefficient, hidden structure) with the exp-I code as it ran on the CPU
if [ "$SKIP_EXP1" = "0" ]; then
  W=../ncore_exp1_b86b26b
  [ -d $W ] || git worktree add $W b86b26b
  ROOT=$(pwd)
  mkdir -p $W/runs
  [ -e $W/data ] || ln -s "$ROOT/data" $W/data
  [ -e $W/runs/discovery ] || ln -s "$ROOT/$R" $W/runs/discovery
  MODEL_ABS=$(cd "$MODEL" && pwd)
  # no `python -I` here: PYTHONPATH must put the worktree's (frozen) ncore ahead of the installed one
  (cd $W && export PYTHONPATH=$(pwd) &&
   { [ -f runs/discovery/truth/hidden_struct.pt ] || python scripts/discovery/make_truth.py; } &&
   for task in original hidden_coef hidden_struct; do
     for s in 7 17 37; do  # one process per seed: a single long CPU run grew to 14 GB
       [ -f runs/discovery/exp1q4b_$task/s$s/summary.json ] && continue
       python scripts/discovery/exp1.py --task $task --seeds $s --llm "$MODEL_ABS" --micro 8 \
         --stage1 runs/discovery/stage1_qwen4b --out runs/discovery/exp1q4b_$task/s$s
     done
   done)
fi
echo "done: $R/exp2_q4b/summary.json, $R/exp2_core_q4b_2017.json (choose), $R/exp2_core_q4b_2018.json (report), $R/exp1q4b_*/s*/summary.json"
