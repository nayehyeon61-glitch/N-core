#!/usr/bin/env bash
# The + version of the three-layer world (w16/w17: probability, topology board, flow-matching operator) at 1.5° on one GPU of
# 96 GB (asked 2026-12-28 11:00 KST; design.md §65.75, how to use it: docs/plus_topology.md).
#
#   bash scripts/run_plus_topology.sh                       everything in turn; a second call goes on where the first was cut off (a check
#                                                           that came to its OK is not made again)
#   STAGES="check" bash scripts/run_plus_topology.sh        first of all: does this GPU do what the CPU does, and how long will it take?
#
#   check       six days of January 2015: the core on CPU and GPU, the whole chain with tiny networks, the pace of the real ones
#   data        ERA5 at 1.5°, 6-hourly, 13 levels (about 9 GB a year on the disk with all that is made of it), and the 0.25° heights
#   climate     the seasonal cycle
#   core        a day of the core (mesh level 5, 240 km) from every analysis: what it lacks
#   annihilate  bias and annihilation at every scale, in closed form
#   pairs       nature's boards: highs and lows (persistent homology) of every state
#   panel       layer 1, once for each of BASES: the probability of what is left
#   gauge       σ held to days that no base has seen; the covariance that creation begins from
#   word        layer 2: how likely every cell holds a high or low of each kind and depth in the coming day
#   operator    layer 3: flow matching, told layer 1 and the board
#   tune        how much is created, what the days add up to in the mean (2017)
#   verdict     ensembles of 2018 and 2019: rmse, CRPS, spread, z500 also as daily means at 5.625° (the scores of w16)
#
# WHAT HAS RUN AND WHAT HAS NOT (12-28, a machine with 4 cores, 14 GB and no GPU): every stage, on real days, with tiny networks and a
# coarser core, in full and in half precision; days of the core on levels 5 and 6. NOT run: anything on a GPU, networks of size s, m or l
# beyond a single step, more than a few weeks of data. The stage check is there for that.
set -euo pipefail
cd "$(dirname "$0")/.."
unset NCORE_STENCIL                      # the CPU's way to apply the core's stencils
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ROOT=${ROOT:-data/plus_1p5}              # the store: a fast local disk (every lesson reads 12 MB)
SIZE=${SIZE:-m}                          # tiny, s (33 M weights), m (145 M), l (366 M)
RUN=${RUN:-runs/plus_topology/$SIZE}     # networks, scores, logs
BASES=${BASES:-"a b"}                    # the base networks of layer 1; more of them can be added later (then remove temper.pt, seeds.pt)
if [ -z "${STAGES:-}" ]; then
  STAGES="check data climate core annihilate pairs panel gauge word operator tune verdict"
  if grep -qs "OK: with two bases" "$RUN/logs/check.log"; then STAGES=${STAGES#check }; fi
fi
ORO=${ORO:-data/orography/era5_0p25_orography.npz}
OPTS=(--root "$ROOT" --run "$RUN" --size "$SIZE" --orography "$ORO" --batch "${BATCH:-16}" --samples "${SAMPLES:-1e6}" --level "${LEVEL:-5}"
      --train "${TRAIN:-1979-2016}" --unseen "${UNSEEN:-2010,2013,2016}" --choose "${CHOOSE:-2017}" --judge "${JUDGE:-2018,2019}")
read -r -a MORE <<< "${MORE:-}"          # e.g. MORE="--compile --members 16"
mkdir -p "$RUN/logs"
exec 9> "$RUN/.lock"                     # held as long as this run or anything it has started lives
flock -n 9 || { echo "another run is at work in $RUN: this one ends here, the other goes on"; exit 1; }

stage() {  # stage NAME [options]: its words go to the screen and to the log
  local log="$RUN/logs/$1${3:+_$3}.log"
  echo "== $(date '+%m-%d %H:%M:%S') $* ($log)"
  python scripts/plus_topology.py "$1" "${OPTS[@]}" "${MORE[@]}" "${@:2}" 2>&1 | tee -a "$log"
}

for s in $STAGES; do
  if [[ $s == check || $s == data ]] && [ ! -f "$ORO" ]; then  # the drag of the mountains' detail; without it the core runs, but less well
    python scripts/orodrag_data.py "$ORO" 2>&1 | tee -a "$RUN/logs/orography.log"
  fi
  case $s in
    panel) for b in $BASES; do stage panel --base "$b"; done ;;
    *) stage "$s" ;;
  esac
done
echo "== $(date '+%m-%d %H:%M:%S') done: $STAGES"
