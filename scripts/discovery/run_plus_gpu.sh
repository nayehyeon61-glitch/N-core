#!/usr/bin/env bash
# N-core "+" version (design.md §63, asked 2026-12-20 20:16 KST): the chain of run_full_gpu.sh on high-resolution data
# with every part larger, for a machine with one 96 GB GPU.
#
#   data   ERA5 1.5° (240 × 119 after the two pole rows are left out), 13 levels, daily means;
#          32 years 1985–2016 fit, 2017 selection, 2018 report (the + version's reading of "32 years": change
#          FIRST_YEAR / LAST_YEAR / NCORE_VAL_YEAR / REPORT_YEAR)
#   core   dual-icosahedral σ core on mesh level 5 (10 242 cells, ~240 km; level 4 = 2 562, ~480 km), 64 sub-steps a
#          day, the grid → mesh spectral fit to degree 63 (was 30)
#   PINN   the Π field and its integral PINN refitted on THAT core (their tables hold fields on the mesh's cells, so
#          the level-4 tables cannot be loaded); nets 4 × wider, rank 4
#   LLM    Qwen3-4B, LoRA rank 64, micro-batch 32, 4 000 stage-1 tasks, gates in the grammar
#   Edit   Edit Flow "plus" (25.6 M parameters, was 0.6 M): trained in stage 1 on the same tasks with a third of its
#          starts taken from the LLM's own drafts, then used in the search: half of each round's candidates are LLM
#          drafts passed through the edit chain (LLM+EF), plus its own samples from noise (EF); and reinforced
#          (…-RL) by what its terms do inside two simulators, N-core and Dinosaur, the latter with the round's terms
#          as one ensemble and a 30-day run (ENV_ARGS; "--env ncore" to leave Dinosaur out)
#
# WHAT HAS RUN AND WHAT HAS NOT (12-20, a CPU container with 4 cores, 14 GB, no GPU):
#   run     the 1.5° download and daily means (2018 only), the remaps for large grids, the periods module, the edit
#           model's training and sampling at small size, this script's syntax (bash -n)
#   NOT run stage P (the closure refit: its commands are the ones of design.md §41, §50, §57–59 with the new sizes,
#           assembled here and never executed as a chain), anything with Qwen3-4B, anything on a GPU, any forecast
#           on mesh level 5 longer than the smoke test of design.md §63
#   The core has no CUDA path: it runs on the machine's CPU cores (NCORE_THREADS). Only the LLM and the edit model use
#   the GPU. A day of the level-5 core costs about 8 × a level-4 day (4 × the cells, 2 × the sub-steps), more where
#   dense V × V operators act (the Poisson and Helmholtz solves): budget days, not hours, for stages P, E and V.
#   Mesh level 6 (40 962 cells, ~120 km, the match of 1.5°) is NOT reachable with this code: the core keeps three
#   dense V × V operators (6.7 GB each in float32, and a full eigendecomposition of a 40 962² matrix to build them).
#
# usage:  bash scripts/discovery/run_plus_gpu.sh [model_dir]
#         STAGES="D P L" …   to run some stages only (default "D P L E"; L = LLM + edit model, E = the rest of
#                            run_full_gpu.sh: equation in the core, PINN with the equation, noise, ensembles)
set -euo pipefail
MODEL=${1:-models/Qwen3-4B-Instruct-2507}
STAGES=${STAGES:-"D P L E"}
FIRST_YEAR=${FIRST_YEAR:-1985}; LAST_YEAR=${LAST_YEAR:-2016}; REPORT_YEAR=${REPORT_YEAR:-2018}
export NCORE_VAL_YEAR=${NCORE_VAL_YEAR:-2017}
export NCORE_FIT_YEARS="$(seq -s ' ' "$FIRST_YEAR" "$LAST_YEAR")"
export NCORE_CLIM_YEARS="$NCORE_FIT_YEARS"
export NCORE_DATA=${NCORE_DATA:-data/era5_1p5_daily}
export NCORE_MESH_LEVEL=${NCORE_MESH_LEVEL:-5}
export NCORE_REMAP_NMAX=${NCORE_REMAP_NMAX:-63}
export NCORE_SUBSTEPS=${NCORE_SUBSTEPS:-64}  # 32 blows up within a day on level 5 (design.md §63.7)
export NCORE_LORA_RANK=${NCORE_LORA_RANK:-64}
export NCORE_IPINN_HIDDEN=${NCORE_IPINN_HIDDEN:-128}
export NCORE_THREADS=${NCORE_THREADS:-$(nproc)}
export NCORE_DEVICE=${NCORE_DEVICE:-cuda}      # the N-core worlds, Π and the integral PINN on the GPU (design.md §64)
export RUNS=${RUNS:-runs/plus}
PI_NMAX=${PI_NMAX:-30}          # degrees of the Π law. 63 is accepted by the fit; the PINN's reports end at 30
P=$RUNS/closure                 # stage P's work; its tables go to $NCORE_IPINN under the names the chain reads
export NCORE_IPINN=${NCORE_IPINN:-$RUNS/ipinn}
mkdir -p "$RUNS" "$P" "$NCORE_IPINN"
has() { [[ " $STAGES " == *" $1 "* ]]; }

# ---------------------------------------------------------------------------------------------------------------- D
# Data: one year at a time (6-hourly 1.5° is 11 GB a year, the daily means 2.7 GB: ~95 GB for 1985–2018)
if has D; then
  RAW=${RAW:-data/era5_1p5_6h}
  for Y in $NCORE_FIT_YEARS $NCORE_VAL_YEAR $REPORT_YEAR; do
    [ -f "$NCORE_DATA/$Y/t2m.npy" ] && continue
    python -m ncore.data.wb2_download --resolution 1.5 --out "$RAW" --years "$Y" --workers "${DL_WORKERS:-8}"
    python -m ncore.data.daily_mean --src "$RAW" --out "$NCORE_DATA" --years "$Y" --drop-poles
    rm -rf "${RAW:?}/$Y"
  done
  [ -f data/orography/era5_0p25_orography.npz ] || python scripts/orodrag_data.py
fi

# ---------------------------------------------------------------------------------------------------------------- P
# The closure on the new core: Π field (creation–annihilation law of the one-day residuals) → its transfer through
# the core → the integral PINN. The world is the one of the 780-level record (dual core, orographic drag, Itô
# exchange) with the mesh, sub-steps and remap degree of the environment above.
if has P; then
  python -I - "$P/core.json" <<'PY'
import json, sys
from ncore.forecast import core_v6do
w = core_v6do(4)
w.pop("pi_field")                      # the law is what this stage fits
json.dump(w, open(sys.argv[1], "w"))
PY
  # P1. one-day residuals of the core with its Itô exchange (4 members, pairs of consecutive days). COLLECT_STRIDE 16
  #     = a pair every 32 days: ~730 days of the 32 years (the level-4 fit used 549 days of 3 years)
  [ -f "$P/pifield/collect.done" ] || { python scripts/pi_field_fit.py collect --data "$NCORE_DATA" --out "$P/pifield" \
    --years $NCORE_FIT_YEARS --stride "${COLLECT_STRIDE:-16}" --paired --members 4 --batch "${COLLECT_BATCH:-12}" \
    --n-max "$PI_NMAX" --world "core:$(cat "$P/core.json")" && touch "$P/pifield/collect.done"; }
  [ -f "$P/pi_field.pt" ] || python scripts/pi_field_fit.py fit --data "$NCORE_DATA" --out "$P/pifield" \
    --tables "$P/pi_field.pt" --n-max "$PI_NMAX" --degree-map harmonic --world "core:$(cat "$P/core.json")"
  # P2. the world with the law. NOISE: the Π random force's scale that fills what the Itô ensemble leaves of the
  #     one-day residual; pi_field_fit.py fit prints it (0.86 on level 4). It is NOT read from the fit here: look at
  #     $P/pifield/fit.json and set PI_NOISE before trusting the ensembles of stage E.
  python -I - "$P/core.json" "$P/pi_field.pt" "${PI_NOISE:-0.86}" "$P/world_law.json" <<'PY'
import json, sys
w = json.load(open(sys.argv[1]))
w["pi_field"] = {"tables": sys.argv[2], "evolution": "flow", "noise": float(sys.argv[3]), "members": 4}
w["warm_start"] = True
json.dump(w, open(sys.argv[4], "w"))
PY
  # P3. what the law does through the core's day (the Duhamel integral), in true harmonics; its closed-form SO(2)
  #     inverse is the integral PINN's start
  LASTFIT=$LAST_YEAR; PREV=$((LAST_YEAR - 1))
  [ -f "$P/dt/sums.pt" ] || python -I scripts/ftc/dt_transfer.py --data "$NCORE_DATA" --world "$P/world_law.json" \
    --out "$P/dt" --years $PREV $LASTFIT --stride 4 --fit-sums --ynm "$PI_NMAX"
  [ -f "$P/h_so2.pt" ] || python -I scripts/ftc/dt_so2.py --sums "$P/dt/sums.pt" --out "$P/h_so2.pt"
  # P4. the integral PINN through the core: balance term (rank 4), balanced truth, |h| ≤ 1 from degree 13 (the three
  #     additions that made the level-4 world ipinn8cap), rank 4 and the wider nets of NCORE_IPINN_HIDDEN
  [ -f "$P/ipinn/h_ipinn.pt" ] || python -I scripts/ftc/ipinn.py --data "$NCORE_DATA" --world "$P/world_law.json" \
    --h0 "$P/h_so2.pt" --sums "$P/dt/sums.pt" --out "$P/ipinn" --steps "${IPINN_STEPS:-280}" --rank 4 --finv-rank 4 \
    --truth balanced --contract-n 13 --train-years $NCORE_FIT_YEARS
  # P5. under the names every later script reads ($NCORE_IPINN: r0_world() in ncore/discovery/pi_target.py)
  cp "$P/ipinn/pi_field_ipinn.pt" "$NCORE_IPINN/v6do_ipinn8_pi_s200.pt"
  cp "$P/ipinn/h_ipinn.pt" "$NCORE_IPINN/v6do_ipinn8cap_h_s200.pt"
  cp "$P/world_law.json" "$NCORE_IPINN/v6do_world_ipinn8cap.json"
fi

# ---------------------------------------------------------------------------------------------------------------- L, E
# The LLM and the edit model, then the equation in the core, the PINN with the equation, the noise and the ensembles:
# run_full_gpu.sh with the + sizes. Stage L alone stops that chain after the search (STOP_AFTER_SEARCH=1).
#   stage 1   4 000 tasks, a third under a gate; the edit model trains 20 000 steps at batch 256 on the GPU, a third
#             of its starts are 2 000 drafts sampled from the fine-tuned LLM (so that it learns to repair what this
#             LLM writes, not only random corruptions)
#   search    the LLM, the LLM's drafts through the edit chain, the edit model alone and the random control; the pool
#             that goes into the core holds the terms of the first three
#   core      192 residual days over the 32 years for the search, 32 + 16 days for the selection through the core,
#             240 training steps through the core
export PI_DATA_ARGS=${PI_DATA_ARGS:-"--n-train 192 --n-val 48"}
export MICRO=${MICRO:-32}
export STAGE1_ARGS=${STAGE1_ARGS:-"--n 4000 --sft-batch 32 --gates --ef-steps 20000 --ef-size plus --ef-batch 256 --ef-drafts 2000"}
#   reinforcement (design.md §63.8, asked 12-20 21:08 KST): the methods ending in -RL are the same proposers, and
#             between the rounds the edit model is trained on the best of what was written, ranked by a reward that
#             comes from the atmosphere itself: what the term explains of the one-day residual on the fit days, and,
#             for the 4 best of a round, what it does inside the core (one-day forecasts from 8 start days: error
#             gained, activity lost, −1 for a blow-up). LLM+EF and EF without -RL stay in the run as the controls.
export METHODS=${METHODS:-"LLM LLM+EF LLM+EF-RL EF EF-RL RANDOM"}
export POOL_METHODS=${POOL_METHODS:-"LLM LLM+EF LLM+EF-RL EF EF-RL"}
# The edit model's reinforcement (§63.8–63.10): the round's best 8 written terms meet two simulators, our dual core
# (one-day runs) and the Dinosaur spectral core (pip install -e <a dinosaur checkout>, or NCORE_DINOSAUR=<its path>;
# needs jax with CUDA), where the 8 run 5 days as ONE ensemble, a member per term (the edit model's distribution,
# sampled), and the best 2 run 30 days more. JAX must not take the whole GPU from torch:
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
# With NGCM_CHECKPOINT set (a released NeuralGCM .pkl; run_day1_gpu.sh's stage N fetches and checks one), the second
# simulator is that trained model instead of the bare Dinosaur core (design.md §63.12).
if [ -n "${NGCM_CHECKPOINT:-}" ]; then
  ENV_ARGS=${ENV_ARGS:-"--env ncore+ngcm --ngcm-checkpoint $NGCM_CHECKPOINT --dist-days 5 --long-days 30"}
else
  ENV_ARGS=${ENV_ARGS:-"--env both --env-grid T85 --dist-days 5 --long-days 30"}
fi
export EXP2_ARGS=${EXP2_ARGS:-"--editflow $RUNS/discovery/stage1_pi_q4b/editflow.pt --gates --per-round 64 --rounds 10 --core-reward 8 --core-dates 8 --rl-steps 20 $ENV_ARGS"}
export FIT_DAYS=${FIT_DAYS:-32} VAL_DAYS=${VAL_DAYS:-16} STEPS=${STEPS:-240}
export NOISE_DATA_ARGS=${NOISE_DATA_ARGS:-"--n-fit 192 --n-val 48"}
if has L || has E; then
  [ -f "$NCORE_IPINN/v6do_ipinn8_pi_s200.pt" ] || { echo "stage P has not made the closure tables in $NCORE_IPINN"; exit 1; }
  has E || export STOP_AFTER_SEARCH=1
  bash scripts/discovery/run_full_gpu.sh "$MODEL" 1   # 1 = without experiment I (its frozen code reads 5.625° data)
fi
