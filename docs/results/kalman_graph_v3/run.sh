#!/bin/bash
# Kalman graph of the best worlds (asked 23:54 KST): after core v6, run hybrid v4 + Π and the better of core v5 / v6
# on 2018 (test) and 2014 (fit) keeping the 4-member ensemble means, then blend (one CPU job at a time, resumable)
cd /home/user/N-core
R=/home/user/runs/kg3
D=/home/user/data/era5_5p625_daily
while pgrep -f "pifield_v6/chain.sh" > /dev/null; do sleep 20; done
echo "[$(TZ=Asia/Seoul date '+%H:%M:%S KST')] start" >> $R/chain.log
V4PI='{"pi_field": {"tables": "docs/results/pifield/pi_field_hybrid_v4.pt", "evolution": "flow", "noise": 1.2721}, "warm_start": true}'
for Y in 2018 2014; do
  tag=test; [ $Y = 2014 ] && tag=fit
  python scripts/ito_exchange.py --data $D --out $R/${tag}_v4pi --year $Y --n-ics 48 --members 4 --ic-batch 6 \
    --hybrid docs/results/papers/hybrid_v4_daily_checkpoint.pt --variants v4pi="$V4PI" >> $R/${tag}_v4pi.log 2>&1 || exit 1
  echo "[$(TZ=Asia/Seoul date '+%H:%M:%S KST')] v4pi $Y done" >> $R/chain.log
done
# the better pure core by its 2018 z500 ensemble-mean RMSE averaged over the 10 leads
BEST=$(python - <<'PY'
import json, numpy as np
v6 = json.load(open("/home/user/runs/pifield_v6/eval/result.json"))["v6"]
v5 = json.load(open("/home/user/runs/pifield/final/result.json"))["pi"]
s6, s5 = np.mean(v6["rmse_mean"]["z500"]), np.mean(v5["rmse_mean"]["z500"])
print("core6" if (s6 <= s5 and v6["failed"] == 0) else "core5")
PY
)
echo "[$(TZ=Asia/Seoul date '+%H:%M:%S KST')] best core $BEST" >> $R/chain.log
if [ "$BEST" = core6 ]; then
  NOISE=$(python -c "import json; print(json.load(open('/home/user/runs/pifield_v6/fit.json'))['energy_closing_noise'])")
  V="{\"energy_exchange\": {\"tau_b_h\": 24.0, \"band\": [6, 24], \"init\": \"zero\", \"members\": 4}, \"pi_field\": {\"tables\": \"docs/results/pifield/pi_field_v6.pt\", \"evolution\": \"flow\", \"noise\": $NOISE}, \"warm_start\": true}"
  N=v6
  mkdir -p $R/test_core && ln -sf /home/user/runs/pifield_v6/eval/v6.mean.npy $R/test_core/v6.mean.npy
  YEARS="2014"
else
  V='{"pi_field": {"tables": "docs/results/pifield/pi_field.pt", "evolution": "flow", "noise": 1.32}, "warm_start": true}'
  N=pi
  YEARS="2018 2014"
fi
for Y in $YEARS; do
  tag=test; [ $Y = 2014 ] && tag=fit
  python scripts/ito_exchange.py --data $D --out $R/${tag}_core --year $Y --n-ics 48 --members 4 --ic-batch 6 \
    --variants $N="$V" >> $R/${tag}_core.log 2>&1 || exit 1
  echo "[$(TZ=Asia/Seoul date '+%H:%M:%S KST')] $BEST $Y done" >> $R/chain.log
done
K=/home/user/runs/kalman_graph
K2=/home/user/runs/kalman_graph_v2
python scripts/kalman_graph_best.py --data $D --out $R/blend --truth "$K/run_{tag}_truth.npy" \
  --world "v3=$K/run_{tag}_hybrid.npy" "v4=$K2/run_{tag}_v4.npy" "core2=$K2/run_{tag}_core2.npy" "dw=$K/run_{tag}_dw.npy" \
          "clim=$K/run_{tag}_clim.npy" "v4pi=$R/{tag}_v4pi/v4pi.mean.npy" "$BEST=$R/{tag}_core/$N.mean.npy" \
  --sets prev=v3,v4,core2,dw,clim default=v3,v4,core2,clim best=v4pi,$BEST,clim best3=v3,v4pi,$BEST,clim \
         all=v3,v4,v4pi,core2,$BEST,dw,clim all-v4pi=v3,v4,core2,$BEST,dw,clim all-$BEST=v3,v4,v4pi,core2,dw,clim \
         all-v3v4=v4pi,core2,$BEST,dw,clim \
  --ref prev >> $R/blend.log 2>&1
echo "[$(TZ=Asia/Seoul date '+%H:%M:%S KST')] done rc=$?" >> $R/chain.log
