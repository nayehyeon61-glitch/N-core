#!/usr/bin/env bash
# Experiment I with the design's LLM (Qwen3-4B-Instruct-2507 + LoRA r16/α32, lr 1e-4) on a CUDA GPU.
# The N-core harness stays on the CPU (float32); only the LLM moves to the GPU in bf16 (llm.load picks cuda when present).
# Needs: pip install -e ".[test,forecast]" scipy sympy transformers peft accelerate, the ERA5 data of docs/USAGE.md §1
# (2015–2018 daily means + data/orography), and about 10 GB of GPU memory for LoRA SFT at micro-batch 8.
#
# usage: bash scripts/discovery/run_qwen4b_gpu.sh [model_dir]
set -euo pipefail
MODEL=${1:-models/Qwen3-4B-Instruct-2507}
if [ ! -f "$MODEL/config.json" ]; then
  mkdir -p "$MODEL"
  # plain HTTPS per file (the hub API rate-limits anonymous snapshot downloads from shared IPs)
  for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
           model.safetensors.index.json model-00001-of-00003.safetensors model-00002-of-00003.safetensors \
           model-00003-of-00003.safetensors; do
    curl -fsSL -o "$MODEL/$f" "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/main/$f"
  done
fi
export NCORE_THREADS=${NCORE_THREADS:-4}
# the simulated truth (48 ICs of 2016 × original / hidden coefficient / hidden structure), shared with the 0.6B run
[ -f runs/discovery/truth/hidden_struct.pt ] || python -I scripts/discovery/make_truth.py
for task in original hidden_coef hidden_struct; do
  python -I scripts/discovery/exp1.py --task "$task" --llm "$MODEL" --micro 8 \
    --stage1 runs/discovery/stage1_qwen4b --out "runs/discovery/exp1q4b_$task"
done
python -I scripts/discovery/report_exp1.py runs/discovery/exp1q4b_original runs/discovery/exp1q4b_hidden_coef \
  runs/discovery/exp1q4b_hidden_struct --out runs/discovery/report_qwen4b.md
