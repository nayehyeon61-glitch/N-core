#!/usr/bin/env bash
# Full N-core equation discovery with Qwen3-4B on a CUDA machine, in the order of design.md §62:
#   1  LLM (Qwen3-4B + LoRA, GPU, bf16) forms new terms of the temperature equation; its search target is what the
#      EQUATIONS lack (the one-day residual of the core alone), not the output of a trained integral PINN
#   2  the terms go INTO the dual-icosahedral core: stability screen and choice by their one-day integral response
#      through the core (eq_select.py), coefficients and per-term integral transfer fitted through the core
#   3  the integral PINN (Π law + transfer) is then trained on the core THAT CONTAINS the equation, together with the
#      equation's coefficients and its structure-conditioned transfer (eq_ipinn.py); the control is the same training
#      without an equation
#   4  2017 forecasts choose, 2018 forecasts report (eq_core.py)
#   5  experiment I (masked κTω/p, hidden coefficient, hidden structure) with the frozen exp-I code (b86b26b)
# Until 12-19 the order was the reverse (PINN trained without the equation, the LLM fitted the PINN's output, the
# formula replaced the PINN's temperature law); OLD_ORDER=1 still runs that chain for comparison.
# The core and Π run on the CPU (the core has no CUDA path); only the LLM uses the GPU.
#
# Needs (from the repository root, branch claude/project-thread-nzorxw):
#   pip install -e ".[test,forecast]" scipy sympy transformers peft accelerate
#   ERA5 daily means 2015–2018 in data/era5_5p625_daily (docs/USAGE.md §1) and data/orography
#   the integral-PINN tables: a copy of the project folder ncore-ipinn (v6do_ipinn8_pi_s200.pt,
#   v6do_ipinn8cap_h_s200.pt, v6do_world_ipinn8cap.json) at $NCORE_IPINN. Step 3 starts the Π field from these tables
#   (trained without an equation) and retrains it with the equation inside; a Π field trained from nothing on the
#   core with the equation needs scripts/ftc/ipinn.py's closed-form start files and is not part of this script.
#   about 16 GB of GPU memory (4B LoRA SFT at micro-batch 8), 16 GB RAM, ~8 h (LLM ~2 h, core ~2 h, exp I ~4 h)
#
# usage: NCORE_IPINN=/path/to/ncore-ipinn bash scripts/discovery/run_full_gpu.sh [model_dir] [skip_exp1]
set -euo pipefail
MODEL=${1:-models/Qwen3-4B-Instruct-2507}
SKIP_EXP1=${2:-0}
export NCORE_IPINN=${NCORE_IPINN:-ncore-ipinn}
export NCORE_THREADS=${NCORE_THREADS:-4}
# Sizes and places come from the environment, with the values this script has always used as defaults, so that
# run_plus_gpu.sh (design.md §63: 1.5° data, a finer mesh, larger models) runs the same chain with other sizes.
RUNS=${RUNS:-runs}                                   # root of every output
export NCORE_DATA=${NCORE_DATA:-data/era5_5p625_daily}   # every script's --data default
DATA=$NCORE_DATA
MICRO=${MICRO:-8}                                    # LoRA SFT micro-batch
STEPS=${STEPS:-160}                                  # training steps through the core (eq_ipinn.py)
FIT_DAYS=${FIT_DAYS:-16}; VAL_DAYS=${VAL_DAYS:-8}    # days of the selection through the core (eq_select.py)
N_ICS=${N_ICS:-48}                                   # start dates of the 780-level ensemble
METHODS=${METHODS:-"LLM RANDOM"}                     # proposers of the search (exp2.py --methods)
POOL_METHODS=${POOL_METHODS:-LLM}                    # whose terms go into the core
R=$RUNS/discovery
ENS=$RUNS/ens_q4b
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

E=$RUNS/eqipinn
mkdir -p $E

# 1. the LLM's target: the one-day temperature residual of the core alone (y_res) on 2016 (fit) and 2017 (select)
[ -f $R/pi_data.pt ] || python -I scripts/discovery/pi_data.py --out $R/pi_data.pt ${PI_DATA_ARGS:-}

# 2. stage-1 LoRA on the experiment-II variables and prompt
[ -f $R/stage1_pi_q4b/holdout.json ] || python -I scripts/discovery/stage1_pi.py --llm "$MODEL" --micro $MICRO \
  --data-file $R/pi_data.pt ${STAGE1_ARGS:-} --out $R/stage1_pi_q4b

# 3. search (3 seeds × 6 rounds × 32): the LLM proposes terms; the offline fit only keeps the pool of what it proposed
#    NEUTRAL=1 (default, §62.19): a candidate is scored by what it explains WITHOUT its part proportional to the
#    temperature anomaly, so a relaxation or a diffusion of T′ (which a squared loss rewards for calming the flow)
#    scores zero; NEUTRAL=0 is the 12-20-morning behaviour.
NEUTRAL=${NEUTRAL:-1}
NS=""; NQ=""; [ "$NEUTRAL" = "1" ] && NS="--neutral-score" && NQ="--neutral"
[ -f $R/exp2_q4b_res/summary.json ] || python -I scripts/discovery/exp2.py --llm "$MODEL" \
  --lora $R/stage1_pi_q4b/lora.pt --library rot --residual-prompt --target y_res $NS --data-file $R/pi_data.pt \
  --methods $METHODS ${EXP2_ARGS:-} --out $R/exp2_q4b_res

[ "${STOP_AFTER_SEARCH:-0}" = "1" ] && { echo "stopped after the search (STOP_AFTER_SEARCH=1)"; exit 0; }

# 4. the pool of every term the LLM proposed → the core. Stability first (a term with the right units can still blow
#    the integration up), then forward selection by the terms' one-day integral responses in the bare core
python -I - "$R/exp2_q4b_res/summary.json" "$E/pool_q4b.json" $POOL_METHODS <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
pool = []
for v in s["seeds"].values():
    for m in sys.argv[3:]:
        for t in (v.get(m) or {}).get("pool", []):
            if t not in pool:
                pool.append(t)
expr = f"Mul(cz, {pool[-1]})"
for t in reversed(pool[:-1]):
    expr = f"Add(Mul(cz, {t}), {expr})"
json.dump({"formulas": {"POOL": {"expr": expr}}, "terms": pool}, open(sys.argv[2], "w"), indent=1)
print(len(pool), "terms in the pool")
PY
[ -f $E/select_q4b/select.json ] || python -I scripts/discovery/eq_select.py --formula-json $E/pool_q4b.json:POOL \
  --no-pi --fit-days $FIT_DAYS --val-days $VAL_DAYS $NQ --out $E/select_q4b
N=${N_TERMS:-6}

# 5. A: the equation in the bare core (coefficient profiles and the terms' transfer through the core, no Π).
#    §62.10–62.11: each term's transfer is composed from the responses of its parts (--cond comp), a part of the steps
#    puts the loss at the end of the world's own 2…3-day integration, and the state kept (OUT/best) is the one with
#    the smallest own 3-day error on the validation days, not the last one.
ROLL="--pushforward 0.3 --push-days 3 --val-roll 3 --val-every 20"
[ -f $E/A_q4b/eq.pt ] || python -I scripts/discovery/eq_ipinn.py --formula-json $E/select_q4b/select.json:TOP$N \
  --coef-init json --no-pi --train eq --cond comp --vbasis 5 --steps $STEPS $ROLL $NQ --out $E/A_q4b
# 5b. step 1.5 (§62.15): the equation as selected (its coefficients frozen), and only its own integral structure (the
#     per-term transfer) is learned through the core. A15 is the equation the LLM and the selection made, integrated
#     with a learned integral structure; A (above) also moved the coefficients.
[ -f $E/A15_q4b/eq.pt ] || python -I scripts/discovery/eq_ipinn.py --formula-json $E/select_q4b/select.json:TOP$N \
  --coef-init json --no-pi --train transfer --cond comp --vbasis 5 --steps $STEPS $ROLL $NQ --out $E/A15_q4b
# 6. B: the integral PINN on the core that contains the equation (Π law and transfer, the equation's coefficients and
#    its structure-conditioned transfer, together); B2: step 2 after step 1.5 (the transfer of step 1.5 kept, the
#    equation's COEFFICIENTS and Π together); C: the same training without an equation (control).
#    B2 trained Π alone until 12-20 (--train pi). That is one sweep of a backfitting: the coefficients were fitted on
#    the bare core, the Π field on the core without the equation, so both held the same mean heating, and the world
#    was worse than the Π field alone (2017 one-day 0.688 against 0.666; 780-level condition 832 m against 801 m).
#    With the coefficients free beside Π it passed (0.651; §62.20, weakness 15).
[ -f $E/B_q4b/eq.pt ] || python -I scripts/discovery/eq_ipinn.py --formula-json $E/select_q4b/select.json:TOP$N \
  --eq-init $E/A_q4b/best/eq.pt --train eq pi --cond comp --vbasis 5 --steps $STEPS $ROLL $NQ --out $E/B_q4b
[ -f $E/B2_q4b/eq.pt ] || python -I scripts/discovery/eq_ipinn.py --formula-json $E/select_q4b/select.json:TOP$N \
  --eq-init $E/A15_q4b/best/eq.pt --train coef pi --cond comp --vbasis 5 --steps $STEPS $ROLL $NQ --out $E/B2_q4b
[ -f $E/C_q4b/h.pt ] || python -I scripts/discovery/eq_ipinn.py --train pi --steps $STEPS $ROLL --out $E/C_q4b

# 7. forecasts: 2017 chooses (number of terms, conditioning), 2018 reports. BARE = core alone, R0 = core + the
#    integral PINN trained without an equation, A@nopi = core + equation, B = core + equation + PINN trained with it
for Y in 2017 2018; do
  python -I scripts/discovery/eq_core.py --year $Y --bare --world A=$E/A_q4b/best@nopi B=$E/B_q4b/best \
    B2=$E/B2_q4b/best C=$E/C_q4b/best --out $E/core_q4b_$Y.json | tee $E/core_q4b_$Y.out
done

# The world of the 780-level ensemble (step 10) is ENS_RUN (default B_q4b). Rule of §62.20: a trained world goes to
# the ensemble only if its 2017 forecasts above beat C (the same training without an equation); if neither B nor B2
# does, the ensemble measures a world that is already known to be worse. ENS_RUN=B2_q4b takes the 1.5-step chain.
ENS_RUN=${ENS_RUN:-B_q4b}

# 8. chaos (§62.17): does the equation lower the model's own error (s) or only the growth rate (α)? Twin forecasts
#    give each world's Lyapunov exponent, time horizon and activity; the 10-day error curves give (α, s).
python -I scripts/discovery/eq_core.py --year 2018 --days 10 --n-ics 12 --world B=$E/B_q4b/best C=$E/C_q4b/best \
  --out $E/core10_q4b_2018.json | tee $E/core10_q4b_2018.out
python -I scripts/discovery/chaos_horizon.py --world B=$E/B_q4b/best C=$E/C_q4b/best --out $E/chaos_q4b.json \
  | tee $E/chaos_q4b.out
python -I scripts/discovery/error_growth.py --core $E/core10_q4b_2018.json --worlds R0 C B --base R0 \
  --chaos $E/chaos_q4b.json | tee $E/growth_q4b.out

# 9. the noise structure of the equation (§62.16): one-day residuals of the world that holds the equation → the LLM
#    proposes noise amplitudes g(x), scored by how well the residual's variance follows g² (no core run), with the
#    score and the still unexplained variance fed back as text → the selected structure becomes an ensemble world
#    GATES=1 (default, §62.22): the prompt names the regimes' gates (Gl land, Gt tropics), so a candidate may be an
#    amplitude that acts in one regime, Mul(Gl, g), and the feedback lists the excess error by regime.
NZ=$RUNS/noise_q4b
GATES=${GATES:-1}
NG=""; [ "$GATES" = "1" ] && NG="--gates"
[ -f $NZ/data.pt ] || python -I scripts/discovery/noise_data.py --run $E/$ENS_RUN/best --ref --out $NZ/data.pt ${NOISE_DATA_ARGS:-}
[ -f $NZ/loop/summary.json ] || python -I scripts/discovery/noise_loop.py --data-file $NZ/data.pt --llm $MODEL \
  --lora $R/stage1_pi_q4b/lora.pt --seeds 7 17 27 --rounds 6 --per-round 32 $NG --out $NZ/loop | tee $NZ/loop.out

# 10. the 780-level condition (§62.14): 4 members, Itô exchange and Π noise on, 2018, 48 dates. ip8 = the integral
#     PINN's world without the equation, eq = the equation inside the same world, eqn = with the selected noise
#     structure of the equation and the Π noise scaled to what the equation left
mkdir -p $ENS
python -I - <<PY
import json
w = json.load(open("$NCORE_IPINN/v6do_world_ipinn8cap.json"))
w["pi_field"].update(tables="$NCORE_IPINN/v6do_ipinn8_pi_s200.pt", transfer="$NCORE_IPINN/v6do_ipinn8cap_h_s200.pt")
base = json.loads(json.dumps(w))
eq = json.loads(json.dumps(w))
eq["pi_field"].update(tables="$E/$ENS_RUN/best/pi_field.pt", transfer="$E/$ENS_RUN/best/h.pt")
eq["equation"] = {"eq": "$E/$ENS_RUN/best/eq.pt", "q_cap": True}
open("$ENS/ip8.arg", "w").write("ip8=" + json.dumps(base))
open("$ENS/eq.arg", "w").write("eq=" + json.dumps(eq))
PY
python -I scripts/discovery/noise_world.py --summary $NZ/loop/summary.json --key LLM:7 --variant $ENS/eq.arg \
  --data-file $NZ/data.pt --name eqn --out $ENS/eqn
# REGIME_NOISE=1 (default, §62.22): the noise of the regimes. The one-day residual's variance by regime (3 layer bands
# × land / sea × tropics / extratropics) gives a factor on the stationary noise per regime and amplitudes of the state
# that act in one regime, each with its own random pattern; the Π noise keeps the share β₀ that the fit leaves to
# the stationary part, so the two are fitted to the same variance together. eqr = that world, eqs = the control with
# the state amplitudes alone (no regime). The patterns' horizontal scale and depth are the ones measured on the same
# residual and are the same in both worlds, so eqr − eqs is the regime part alone. PATTERNS=sppt (default since the
# 12-20 evening: the wide 1500 km pattern of SPPT, the same in all layers, did best in the core) | measured (one
# measured correlation length and layer correlation per regime field: did less, §62.22 weakness 18) | spectrum (the
# residual's own power per degree).
VARS=("$(cat $ENS/ip8.arg)" "$(cat $ENS/eq.arg)" "$(cat $ENS/eqn.arg)"); NAMES="eq eqn"
if [ "${REGIME_NOISE:-1}" = "1" ]; then
  python -I scripts/discovery/regime_noise.py --data-file $NZ/data.pt --out $NZ/regime_noise.json \
    --patterns ${PATTERNS:-sppt} --world-out $ENS/eqr_noise | tee $NZ/regime_noise.out
  python -I scripts/discovery/noise_world.py --summary $ENS/eqr_noise_summary.json --key REGIME \
    --fields $ENS/eqr_noise_fields.pt --variant $ENS/eq.arg --data-file $NZ/data.pt --name eqr \
    --out $ENS/eqr
  python -I scripts/discovery/noise_world.py --summary $ENS/eqr_noise_summary.json --key STATE \
    --variant $ENS/eq.arg --data-file $NZ/data.pt --name eqs --out $ENS/eqs
  VARS+=("$(cat $ENS/eqr.arg)" "$(cat $ENS/eqs.arg)"); NAMES="$NAMES eqr eqs"
fi
python -I scripts/ito_exchange.py --data $DATA --out $ENS/e48 --n-ics $N_ICS --members 4 --days 10 \
  --variants "${VARS[@]}" | tee $ENS/e48.out
# what the 4-member mean is made of (§62.20): the centre (many-member) error, the spread and their ratio. A world
# with less spread has a smaller 4-member-mean error at the same centre, so worlds are compared by the centre error,
# spread / centre (1 = reliable) and the fair CRPS; the 4-member mean is only the number the 780-level record is in.
python -I scripts/discovery/ens_centre.py $ENS/e48/result.json --base ip8 --names $NAMES \
  --json $ENS/e48/centre.json | tee $ENS/centre.out

# 11. (ROUND2=1, off by default; written on 12-20 and NOT run anywhere yet) the loop closes on the equation side
#     (§62.19–62.20): the variance budget of every term of the pool on the one-day residual of the world that now
#     holds the equation (what that term explains, how much of it is only a rescaling of the anomalies, what it does
#     to the variance) goes back to the LLM as text, and the second search only adds terms on top of the selected
#     equation (--base), scored without their anomaly-proportional part.
if [ "${ROUND2:-0}" = "1" ]; then
  python -I scripts/discovery/term_budget.py --data-file $NZ/data.pt --formula-json $E/pool_q4b.json:POOL --ref e \
    --out $NZ/budget_e.json | tee $NZ/budget_e.out
  readarray -t SEL < <(python -I -c '
import json, sys
s = json.load(open(sys.argv[1]))
for st in s["steps"][:int(sys.argv[2])]:
    print(st["term"])
' $E/select_q4b/select.json $N)
  [ -f $R/exp2_q4b_res2/summary.json ] || python -I scripts/discovery/exp2.py --llm "$MODEL" \
    --lora $R/stage1_pi_q4b/lora.pt --library rot --residual-prompt --target y_res $NS --base "${SEL[@]}" \
    --budget-file $NZ/budget_e.json --out $R/exp2_q4b_res2
fi

# 12. (REGIMES=1, off by default; the selection ran on the CPU on 12-20 with a pool made by hand, the chain behind it
#     has NOT run anywhere) experts by regime in the equation (§62.21): G(x) = Σ_r w_r(x) G_r(x) with the gates Gl
#     (land) and Gt (tropics). The pool = the selected terms, the regimes' constant heating (the gates alone) and
#     every selected term behind each gate; the same selection through the bare core with three vertical groups, and
#     regime_select.py says what the offsets and the gated terms add on held-out days. A term that is only a
#     relaxation of one regime's anomalies is projected out (weakness 14). The chain behind it is steps 5b and 6 with
#     --formula-json $E/select_gated_q4b/select.json:TOP$N (coefficients and Π together).
if [ "${REGIMES:-0}" = "1" ]; then
  python -I - $E/select_q4b/select.json $N $E/pool_gated_q4b.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
sel = [st["term"] for st in s["steps"][:int(sys.argv[2])]]
pool = ["Gl", "Gt", "Mul(Gl, Gt)"] + sel + [f"Mul({g}, {t})" for t in sel for g in ("Gl", "Gt") if t != "Ta"]
expr = f"Mul(cz, {pool[-1]})"
for t in reversed(pool[:-1]):
    expr = f"Add(Mul(cz, {t}), {expr})"
json.dump({"formulas": {"GATED": {"expr": expr}}, "terms": pool}, open(sys.argv[3], "w"), indent=1)
print(len(pool), "terms in the gated pool")
PY
  [ -f $E/select_gated_q4b/select.json ] || python -I scripts/discovery/eq_select.py \
    --formula-json $E/pool_gated_q4b.json:GATED --no-pi --neutral --groups 3 --kmax 12 --fit-days $FIT_DAYS --val-days $VAL_DAYS \
    --out $E/select_gated_q4b
  python -I scripts/discovery/regime_select.py --run $E/select_gated_q4b --k 4 6 8 10 | tee $E/regime_select_q4b.out
fi

if [ "${OLD_ORDER:-0}" = "1" ]; then
# the 12-19 chain: the LLM fits the trained PINN's temperature law (y_law) and the formula replaces that law
B=(--base "Dl(Pa)" "Ta" "Dl(Ta)" "Dl(Lap(Ta))")
[ -f $R/exp2_q4b/summary.json ] || python -I scripts/discovery/exp2.py --llm "$MODEL" --lora $R/stage1_pi_q4b/lora.pt \
  --library rot --residual-prompt "${B[@]}" --out $R/exp2_q4b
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
fi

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
echo "done: $E/select_q4b/select.json (terms), $E/core_q4b_2017.json (choose), $E/core_q4b_2018.json (report), $R/exp1q4b_*/s*/summary.json"
