#!/usr/bin/env bash
# Day-1 experiment on one 96 GB GPU (asked 2026-12-20 23:36 KST; design.md §63.12): the + version's LLM, edit model and
# reinforcement, with a trained NeuralGCM as the reinforcement's host, on the core that already has its closure.
#
#   N  NeuralGCM: packages, the released checkpoint, and a CHECK (the model alone, four known terms one by one, three
#      of them as one ensemble, one long run). This is the first time this code meets the real checkpoint: read its
#      output before going on (what to expect is in docs/plus_day1.md).
#   D  ERA5 5.625° daily means 2015–2018 and the orography data
#   L  Qwen3-4B + LoRA rank 64 and the large edit model (stage 1), then the search: the LLM, its drafts through the
#      edit chain, the edit model alone, each with and without reinforcement. The reinforcement's reward comes from
#      N-core (one-day runs) and from NeuralGCM (the round's best terms as one ensemble, the best one for 30 days).
#   E  the pool of terms into the dual core, the equation's own integral structure, the integral PINN on the core
#      that contains the equation, 2017 / 2018 forecasts, the noise structure and the 780-condition ensembles
#
# Why not the 1.5° / mesh-level-5 core here: its closure (stage P of run_plus_gpu.sh) has never run and costs days of
# CPU. This script uses mesh level 4 and the closure tables of assets/ncore-ipinn, so the LLM, the edit model and the
# reinforcement, which are what the GPU is for, give results within the day. run_plus_gpu.sh can run beside it on
# the CPU cores (STAGES="D P"), and its stage L takes the same NGCM_CHECKPOINT.
#
# usage:  bash scripts/discovery/run_day1_gpu.sh [model_dir]        STAGES="N" … to run some stages only
set -euo pipefail
MODEL=${1:-models/Qwen3-4B-Instruct-2507}
STAGES=${STAGES:-"N D L E"}
has() { [[ " $STAGES " == *" $1 "* ]]; }
export RUNS=${RUNS:-runs/day1}
export NCORE_DATA=${NCORE_DATA:-data/era5_5p625_daily}
export NCORE_IPINN=${NCORE_IPINN:-assets/ncore-ipinn}
export NCORE_THREADS=${NCORE_THREADS:-$(nproc)}
export NCORE_DEVICE=${NCORE_DEVICE:-cuda}      # the N-core worlds, Π and the integral PINN on the GPU (design.md §64)
[ -f "${RUNS}/ncore_device" ] && NCORE_DEVICE=$(cat "${RUNS}/ncore_device")   # what stage N0 found
export NCORE_LORA_RANK=${NCORE_LORA_RANK:-64}
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}   # JAX must leave the GPU to torch too
export NGCM_CHECKPOINT=${NGCM_CHECKPOINT:-models/neuralgcm/stochastic_evap_2_8_deg.pkl}
NGCM_URL=${NGCM_URL:-https://storage.googleapis.com/neuralgcm/models/v1_precip/stochastic_evap_2_8_deg.pkl}
mkdir -p "$RUNS"

# ---------------------------------------------------------------------------------------------------------------- D
if has D; then
  Y="2015 2016 2017 2018"
  [ -f "$NCORE_DATA/2018/t.npy" ] || { python -m ncore.data.wb2_download --out data/era5_5p625_6h --years $Y
                                      python -m ncore.data.daily_mean --src data/era5_5p625_6h --out "$NCORE_DATA" --years $Y; }
  [ -f data/orography/era5_0p25_orography.npz ] || python scripts/orodrag_data.py
fi

# ---------------------------------------------------------------------------------------------------------------- N
if has N; then
  [ -f "$NCORE_DATA/2016/t.npy" ] || { echo "stage N needs the daily ERA5 files (stage D)"; exit 1; }
  # N0. the N-core world on the GPU against the same world on the CPU (design.md §64; never run on a GPU before):
  #     one day of the deterministic world and of the 780-level ensemble world. If the verdict is not OK the later
  #     stages keep the N-core worlds on the CPU (the LLM, Edit Flow and JAX stay on the GPU) and the log says why.
  mkdir -p "$RUNS"
  if [ "$NCORE_DEVICE" != "cpu" ]; then
    ok=1
    for W in r0 ensemble; do
      python -I scripts/gpu_check.py --world $W --days 1 --out "$RUNS/gpu_check_$W.json" 2>&1 | tee "$RUNS/gpu_check_$W.log"
      grep -q "verdict: OK" "$RUNS/gpu_check_$W.log" || ok=0
    done
    if [ $ok = 0 ]; then
      echo "WARNING: the N-core world differs on the GPU or did not run there; N-core stays on the CPU" \
           "(send runs/day1/gpu_check_*.log)" | tee -a "$RUNS/gpu_check_r0.log"
      echo cpu > "$RUNS/ncore_device"
      export NCORE_DEVICE=cpu
    else
      echo "$NCORE_DEVICE" > "$RUNS/ncore_device"
    fi
  fi
  python -c "import neuralgcm, gcsfs, zarr" 2>/dev/null || pip install -q neuralgcm gcsfs zarr
  python -c "import jax; assert jax.devices()[0].platform == 'gpu'" 2>/dev/null || \
    echo "WARNING: JAX does not see the GPU (pip install -U 'jax[cuda12]'); NeuralGCM will run on the CPU"
  if [ ! -f "$NGCM_CHECKPOINT" ]; then
    mkdir -p "$(dirname "$NGCM_CHECKPOINT")"
    curl -fsSL -o "$NGCM_CHECKPOINT" "$NGCM_URL"
  fi
  python -m ncore.discovery.ngcm_reward --checkpoint "$NGCM_CHECKPOINT" --data "$NCORE_DATA" --n-dates 2 --days 1 \
    --ensemble-days 3 --long-days 10 --cache "$RUNS/ngcm_cache" 2>&1 | tee "$RUNS/ngcm_check.log"
fi

# ---------------------------------------------------------------------------------------------------------------- L, E
export MICRO=${MICRO:-32}
export PI_DATA_ARGS=${PI_DATA_ARGS:-"--n-train 96 --n-val 32"}
export STAGE1_ARGS=${STAGE1_ARGS:-"--n 4000 --sft-batch 32 --gates --ef-steps 20000 --ef-size plus --ef-batch 256 --ef-drafts 2000"}
export METHODS=${METHODS:-"LLM LLM+EF LLM+EF-RL EF EF-RL RANDOM"}
export POOL_METHODS=${POOL_METHODS:-"LLM LLM+EF LLM+EF-RL EF EF-RL"}
# the reinforcement: the 4 best written terms of a round → one-day runs in N-core and, in NeuralGCM, a 3-day ensemble
# with a member per term (the edit model's distribution, sampled) and a 30-day run of the best one.
# "--env ncore" leaves NeuralGCM out; "--ngcm-mode add" adds a term on top of the learned physics instead of replacing
# the learned share along it.
ENV_ARGS=${ENV_ARGS:-"--env ncore+ngcm --ngcm-checkpoint $NGCM_CHECKPOINT --dist-days 3 --long-days 30 --long-top 1"}
export EXP2_ARGS=${EXP2_ARGS:-"--editflow $RUNS/discovery/stage1_pi_q4b/editflow.pt --gates --per-round 64 --rounds 8 --core-reward 4 --core-dates 4 --rl-steps 20 $ENV_ARGS"}
if has L || has E; then
  has E || export STOP_AFTER_SEARCH=1
  bash scripts/discovery/run_full_gpu.sh "$MODEL" 1
fi
