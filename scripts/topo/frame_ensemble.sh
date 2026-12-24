#!/bin/bash
# Ensembles in the 18 UTC frame (design.md §65.30): start = the calm 18 UTC analysis, output = the mean of the next day.
#
#     bash scripts/topo/frame_ensemble.sh YEAR WORLD…
#
# Every world (its line runs/topo/<world>.arg) runs 12 dates × 4 members × 10 days as four pieces of 3 dates side by side,
# one thread and 2.4 GB each (≈ 12 min on 4 cores), merged into runs/topo/<world>_<year>. A finished piece is skipped, so the
# same line goes on after a stop.
#   SEED=n    other random numbers: four more members, into runs/topo/<world>_<year>.s<n>
#   DAYS=n    a shorter forecast (a trial) from the same dates, into runs/topo/<world>_<year>.d<n>
#   ROWS=1    keep the parts of every member's day's end (0.45 GB a year)
cd "$(dirname "$0")/../.." || exit 1
echo 1000 > /proc/self/oom_score_adj 2>/dev/null
export OMP_NUM_THREADS=1 NCORE_THREADS=1 NCORE_STENCIL=csr
export NCORE_STARTS=$PWD/data/era5_5p625_18utc_calm NCORE_SIX=$PWD/data/era5_5p625_6h
year=${1:?year}; shift
days=${DAYS:-10}
failed=0
for world in "$@"; do
  out=runs/topo/${world}_$year${SEED:+.s$SEED}
  [ "$days" = 10 ] || out=$out.d$days
  for o in 0 4 8 12; do
    piece=$out.q$o
    [ -f "$piece/DONE" ] && continue
    (python -u scripts/ito_exchange.py --out "$piece" --year "$year" --n-ics 48 --ic-stride 16 --ic-offset $o --days "$days" --dates-of 10 \
       --members 4 --seed "${SEED:-0}" --save-fields z500 t850 u250 q700 sp --save-ends ${ROWS:+--save-rows} --verbose \
       --variants "$(cat "runs/topo/$world.arg")" > "$piece.log" 2>&1 && touch "$piece/DONE" || echo "$piece failed, see $piece.log") &
  done
  wait
  if [ -f "$out.q0/DONE" ] && [ -f "$out.q4/DONE" ] && [ -f "$out.q8/DONE" ] && [ -f "$out.q12/DONE" ]; then
    python scripts/topo/merge_pieces.py "$out" "$out.q0" "$out.q4" "$out.q8" "$out.q12" && echo "$out merged"
  else
    failed=1
  fi
done
exit $failed
