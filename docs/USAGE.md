# N-core 사용법: dynamic core, 하이브리드, Kalman graph

모든 명령은 저장소 루트(`N-core/`)에서 실행합니다. CPU 4코어 기준 시간입니다.

## 0. 설치

```bash
git clone https://github.com/nayehyeon61-glitch/N-core.git
cd N-core
git checkout claude/project-thread-cv8emn
pip install -e ".[test,forecast]"      # torch, numpy, xarray, netCDF4, pytest
pytest                                  # 65개 테스트
```

## 0.5 한눈에: 객체 하나, 설정 파일 하나, 보기 화면 하나 (design.md §53)

공개 코어들(NeuralGCM, SpeedyWeather, anemoi-inference, Earth2Studio, MPAS)과 같은 모양의 입구입니다.

```bash
pip install -e ".[forecast]"                 # xarray, netCDF4, pyyaml
python -m ncore worlds                       # 등록된 세계: v6do (§50, 4구성원), v6dh (§51), pure (§49 c3), climatology
python -m ncore config --world v6do > run.yaml
python -m ncore run run.yaml                 # → forecast.nc (+ forecast_scores.json, viewer.html)
python -m ncore run run.yaml --set dates=[2020-03-01,2020-03-08] --set lead_days=5 --set viewer=v.html
python -m ncore view forecast.nc --out viewer.html --data data/era5_5p625_daily \
    --baselines docs/results/verify/wb2_2020.json   # 지도·단면·점수 그래프·설정 만들기가 든 HTML 한 장
```

```python
from ncore.api import NCore
m = NCore("v6do", data="data/era5_5p625_daily")       # 세계 이름, "core:{JSON}", 또는 kwargs JSON 파일
ds = m.forecast(["2020-03-01"], days=10)              # xarray: time, prediction_timedelta, level, latitude, longitude
print(m.score(ds))                                    # z500 / t850 / u250의 RMSE·ACC (일평균, ERA5 대비)
x0, t0 = m.initial_state("2020-03-01"); s = m.encode(x0); y = m.step(x0, t0)   # 낮은 수준: 메시 상태, 하루
```

- 출력 변수와 차원 이름은 WeatherBench2와 같아서(geopotential, temperature …; time, prediction_timedelta) 그쪽 평가 도구에 바로 넣을 수 있습니다. 값은 유효 날짜의 일평균입니다.
- 설정 키: world, data, dates(목록 또는 {start, end, every_days}), lead_days, members, warm_start, seed, threads, output.path(.nc/.zarr), output.keep_members, verify, viewer.
- 기준선 표: `python -I scripts/wb2_baselines.py fetch --year 2020 --out DIR` 다음 `score --dir DIR --out TABLE.json --core NAME=MEAN.npy`.

## 1. 데이터 (ERA5 5.625°, WeatherBench2, 인증 불필요)

```bash
# 6시간 자료 (약 0.8 GB/년). 2014는 Kalman graph 가중치 적합용, 2015–2017은 학습·기후값, 2018은 시험
python -m ncore.data.wb2_download --out data/era5_5p625_6h --years 2014 2015 2016 2017 2018
# 일평균 자료 (모델의 한 걸음 = 하루)
python -m ncore.data.daily_mean --src data/era5_5p625_6h --out data/era5_5p625_daily --years 2014 2015 2016 2017 2018
```

예보만 할 때도 2015–2017은 필요합니다(기후값 세계와 E2 코어의 기후값 기준장).

## 2. 예보: Kalman graph 블렌드 (기본)

```bash
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --out forecast_20180701.nc
```

- 세계 4개를 하루 단위로 10일 돌리고 BLUE 가중치로 섞습니다(design.md §22.11). 날짜 하나에 약 3분이 걸립니다.
  - `v3`: 하이브리드 v3
  - `v4pi`: 하이브리드 v4 + 그 자신의 Π 장 (4 멤버, 출력은 멤버 평균)
  - `core6`: 코어 v6 = 구조 보존 동역학 + Itô 교환 + Π 장 (4 멤버 평균, 신경망 없음)
  - `clim`: 기후값
- 가중치는 `docs/results/kalman_graph_v3/kalman_blend.pt`이고, 2014년에 적합했습니다. 2018 IC 48개에서 z500 RMSE는 1 / 3 / 5 / 7 / 10일에 148 / 379 / 565 / 673 / 738 m²/s²입니다.
- 이전 그래프(v3, v4, E2 코어, 기후값; 결정론, 약 1분 40초, 155 / 389 / 576 / 685 / 751):
  `--blend docs/results/kalman_graph_v2/kalman_blend.pt`
- 출력은 NetCDF입니다.
  - 차원은 `(world, time, lead, level, lat, lon)`입니다(sp는 level 없음).
  - world 좌표는 `v3, v4pi, core6, clim, kalman`이고, `kalman`이 블렌드입니다.
- 자료 디렉터리에 검증 날짜가 있으면 세계별 z500·t850 RMSE를 출력합니다(`--no-score`로 끔).
- 날짜를 여러 개 주면 한 번에 돕니다: `--date 2018-07-01 2018-07-08 2018-07-15`.
- `--days`는 최대 10입니다(가중치가 10일까지).

결과 읽기:

```python
import xarray as xr
ds = xr.open_dataset("forecast_20180701.nc")
z500_kalman = ds.z.sel(world="kalman", level=500)       # [time, lead, lat, lon]
```

## 3. 예보: 세계 하나만 (블렌드 없음)

```bash
# 순수 리만 다양체 코어 (E2: 물리 + 기후값 포트, 학습 없음)
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --worlds core=core --no-blend

# 하이브리드 (코어 + 학습 물리)
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 \
    --worlds v4=docs/results/papers/hybrid_v4_daily_checkpoint.pt --no-blend

# 구조 보존 코어 (design.md §20: 공경계 연산자 + 질량 플럭스, 질량 fixer 없이 질량 보존; +mid = implicit midpoint)
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --worlds core_sp=core+sp --no-blend
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --worlds core_mid=core+sp+mid --no-blend

# Itô 에너지 교환 코어 (design.md §21: ∇⁴ 손실 → 저장고 → dW → 생성). +ito4 = 한 초기 상태의 4 멤버(증분 중심화,
# Σ ΔW = 0). 앙상블 세계는 날짜마다 멤버를 모두 돌리고 그 평균을 그 세계의 예보로 씁니다(날짜를 반복하지 않습니다)
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds ito=core+sp+ito4 --date 2018-07-01
# 멤버 하나(중심화 없음)는 +ito, 같은 에너지를 잡음 없이 돌려주는 대조군은 +bs
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --worlds bs=core+sp+bs --no-blend

# 코어 v5 (design.md §22.7: 구조 보존 동역학 + Π 장, dx = [Dyn(x) + Π(x, t)] dt. Π 장 = 과거 하루 예측 잔차에서
# 맞춘 생성·소멸 법칙, 신경망 없음). core5x4 = 한 초기 상태의 4 멤버(무작위 힘 중심화), 출력은 4 멤버 평균.
# 전날 자료가 있으면 Π 장이 전날 잔차로 시작합니다. 2018 z500 10일: 평균 RMSE 791, CRPS 333
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v5=core5x4 --date 2018-07-01
# 코어 v6 (design.md §22.10: + Itô 교환, Π 법칙은 Itô 앙상블이 남긴 잔차로 맞춤). 2018 z500 10일 평균 787
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v6=core6x4 --date 2018-07-01
# 코어 v6 + 바람–열 교환자 신경 연산자 (design.md §23.4–23.6: C(T) = J(ψ*, T) + ∇·(K∇T) − ΔF/Δσ, 가중치
# docs/results/heat/commutator_v.pt). 2018 t850 3일 2.32 → 2.26 K, 10일 3.27 → 3.23 K, z500 10일 785
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v6c=core6cx4 --date 2018-07-01
# 교환자 다시 학습: 코어 v6 결정론 부분의 하루 온도 잔차 수집(2015–2017 격일, 약 12분) → 학습(약 4분, 2017 검증)
W='core:{"casimir_tau_s": 3600, "zeta_hyper_scale": 0.5, "conservation": [], "column_physics": {"bl_scalars": false, "convection": false, "condensation": false, "radiation": false, "newtonian": true, "newtonian_ref": "climatology"}, "structure_preserving": true, "pi_field": {"tables": "docs/results/pifield/pi_field_v6.pt", "evolution": "flow", "noise": 0.0}}'
python scripts/commutator_fit.py collect --data data/era5_5p625_daily --world "$W" --out runs/commutator
python scripts/commutator_fit.py fit --data data/era5_5p625_daily --world "$W" --out runs/commutator --vertical \
    --weights docs/results/heat/commutator_v.pt
# 코어 v6 + 교환자 + 상태 의존 응결 (design.md §24.4: 상승 응결 RH_c 0.3, 행성 규모 n < 6 가열은 기후값 완화에 맡김,
# 지면 증발·현열 켬). 다른 응결 설정은 core:{...} 의 "condensation": {"scheme": "ascent", "rh_crit": 0.3, "gain": 1.0,
# "heat_min_degree": 6} 로 바꿉니다("omega_sd": "era5" = 일 내 ω 변동, "heat_clim": "era5" = 계절 평균 가열 빼기)
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v6m=core6mx4 --date 2018-07-01
# T→ω 인과 (design.md §24): QG ω 방정식 정적 진단(ERA5 연도 또는 멤버 배열), do(T) 개입 실험과 응결 매개 분해
python -I scripts/omega_causal.py static --data data/era5_5p625_daily --era5 2018 --out runs/omega/era5_2018.json
python -I scripts/omega_causal.py static --data data/era5_5p625_daily --members runs/heat/members/v6cv.npy --out runs/omega/v6cv.json
W='core:{"casimir_tau_s": 3600, "zeta_hyper_scale": 0.5, "conservation": [], "structure_preserving": true, "column_physics": {"bl_scalars": true, "convection": false, "condensation": false, "radiation": false, "newtonian": true, "newtonian_ref": "climatology"}, "condensation": {"scheme": "ascent", "rh_crit": 0.3, "gain": 1.0, "heat_min_degree": 6}}'
python -I scripts/omega_causal.py do --data data/era5_5p625_daily --world moist="$W" --n-ics 6 --out runs/omega/do.json
# 닫힌 고리 식별 (design.md §24.6, Ljung §13.5 간접 방식): 패턴 3 × 진폭 3 × 부호 2의 do(T), 1.5시간 부분 단계마다
# 대상 T→ω(δω 대 δω_QG)와 되먹임 ω→Q(λ)를 분리 (세계 둘, 6개 초기일 약 20분)
python -I scripts/omega_ident.py --data data/era5_5p625_daily --world moist="$W" --n-ics 6 --out runs/omega/ident.json
# 그림 (영문 라벨): 정적 기울기, 개입 매개 몫, 10일 시험, 2018 RMSE, 되먹임 λ, 종관 전환
python -I scripts/plot_omega.py --help
# 응결의 계절 평균 가열(ERA5 2015–2017 상태에서 진단, 약 1분) → docs/results/moist/heating_clim.npz
python -I scripts/condensation_clim.py --data data/era5_5p625_daily --years 2015 2016 2017
# 코어 v7 (design.md §25: 화살표 하나에 담당 하나): v6 + 교환자(T와 q를 같은 맴돌이 흐름으로 수송) + 지면 플럭스 +
# 상태 의존 응결의 잔차 closure(모델 자신의 계절 평균 가열 n ≤ 12만 완화에 돌려줌) + 그 코어의 잔차로 다시 맞춘 Π 표(pi_field_v7.pt)
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v7=core7x4 --date 2018-07-01
# 코어 v7.1 (§25.8): 잔차 closure가 리드를 따라감(heat_clim_lead), 10일 온난 표류 없음 — 권장
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v71=core71x4 --date 2018-07-01
# 연산자 중복 진단 (design.md §25.2): 각 연산자의 경향을 습윤 총에너지 노름의 Gram 행렬로(규모 띠별 ρ, 이상 수지, m 생성)
python -I scripts/operator_gram.py --data data/era5_5p625_daily --world core7 --out runs/operators/gram_v7.json
# 모델 자신의 응결 가열 기후값(훈련 연도 자유 예보, 36개 초기일 × 10일, 약 16분) → heat_clim: "model" 표
python -I scripts/condensation_clim.py --data data/era5_5p625_daily --years 2015 2016 2017 --world core6m --n-ics 36 --days 10 \
    --out docs/results/moist/heating_clim_model.npz
# 응결 설정 키: "heat_clim": "model" | "era5" | 경로, "heat_clim_max_degree": 12 (n ≤ 12만 빼기). 교환자 q 수송: core:{"commutator": {..., "carry_q": true}}
# 두 저장 앙상블 평균 배열의 초기일별 짝 비교(부트스트랩): 
python -I scripts/paired_eval.py --data data/era5_5p625_daily --a runs/operators/final/v7.mean.npy --b runs/heat/final/v6cv.mean.npy --out runs/operators/paired.json
# 그림 (영문 라벨)
python -I scripts/plot_operators.py --help
# ERA5 연직 속도·24시간 강수 내려받기(검증용; 기본 변수 대신 --extra 만 받음)
python -m ncore.data.wb2_download --out data/era5_5p625_6h --years 2017 2018 --extra vertical_velocity=w total_precipitation_24hr=tp24
python -m ncore.data.daily_mean --src data/era5_5p625_6h --out data/era5_5p625_daily --years 2017 2018 --vars w
# 온도 흐름·인과 진단 (design.md §23.1): ERA5 연도 또는 저장한 멤버 배열에서 열 수지, 온도풍, 에디 열수송, Liang 정보 흐름
python -I scripts/heat_flow.py era5 --years 2018 --out runs/heat/diag/era5_2018.npz
# 같은 것을 플래그로: +pi4 / +pi (멤버 하나), +pidet = 무작위 힘 없이 원천과 소멸 부분만
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --worlds pidet=core+sp+pidet --no-blend
# 법칙을 다시 맞추기: 훈련 연도의 하루 예측 잔차 수집(약 30분) → 맞춤(약 2분). 표는 docs/results/pifield/pi_field.pt
python scripts/pi_field_fit.py collect --data data/era5_5p625_daily --out runs/pifield
python scripts/pi_field_fit.py fit --data data/era5_5p625_daily --out runs/pifield --tables docs/results/pifield/pi_field.pt

# 코어 v8 (design.md §27): v7.1의 연산자 + 5개 장(ζ, δ, T, q, ln pₛ)의 라그랑지안 Π 법칙(pi_field_v8.pt).
# q700이 v7.1보다 24 % 좋고 바람·t500도 좋지만 t850과 z500 8–10일은 나쁨(§27.7)
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v8=core8x4 --date 2018-07-01
# 에너지 전환 진단 (§27.3): 연산자마다 저장고(KE_rot, KE_div, APE, LE, PS) × 규모 × 동서평균/에디에 한 일, ERA5 APE→KE 전환
python -I scripts/energy_conversion.py --world core71 --out runs/lagrangian/conversion_core71.json
# 5개 장 잔차 수집과 맞춤 (전환 Ω, 생성 Γ, 자발 생성, 원천이 평균에 한 일을 fit.json의 conversion_* 에 기록)
# (수집 세계 = v7.1의 연산자, Π 없음, 저장고 평형 시작: docs/results/lagrangian/world_collect.txt; 549일 약 100분)
python scripts/pi_field_fit.py collect --data data/era5_5p625_daily --out runs/pifield_v8 --fields zeta,div,temp,q,lnps \
    --world "$(cat docs/results/lagrangian/world_collect.txt)" --members 4 --stride 2 --paired --batch 6
python scripts/pi_field_fit.py fit --data data/era5_5p625_daily --out runs/pifield_v8 --tables docs/results/pifield/pi_field_v8.pt
# 접촉기하 검사 (§27.4): T–q 교환이 dm = 0(m = c_pT + Lq) 방향인가
python -I scripts/contact_check.py --samples runs/pifield_v8 --tables docs/results/pifield/pi_field_v8.pt --out runs/lagrangian/contact.json
# 그림 (영문 라벨)
python scripts/plot_lagrangian.py --help
# Π 법칙 키: "write": ["zeta", "temp", "lnps"] (쓰는 장만 고름), "latent": "convert" (법칙의 물 변화를 응결·증발 열로 함께; 시험용, §27.7)

# 코어 v6K (design.md §28): 신경망 없는 v6 + Π 법칙의 켈러 계량 부분(pi_field_v6k.pt, metric="kahler": 코어가 스스로 만든
# 변화량을 그 자리에서 양의 에르미트 M배). 1–4일은 모든 변수에서 v6보다 유의하게 좋고, 8–10일은 4멤버 평균 RMSE가
# 나쁨(z500 +4 %, t850 +2 %; §28.7–28.8)
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v6k=core6kx4 --date 2018-07-01
# 법칙의 회귀 변수 묶음을 골라 맞추기 (§28.4; 표본은 v6의 것 그대로): x, dx, ddx(자전 2차항), v, dv(켤레 운동량, 수명 --tau-p 일),
# c, dc(코어 자신의 변화량: 계량 부분). 묶음 하나는 쉼표로, 여러 묶음은 띄어서 주면 검증 연도에서 비교
python scripts/pi_field_fit.py fit --data data/era5_5p625_daily --out runs/pifield_v6 --ridges 0.05 --sets x,dx,c,dc \
    --tables docs/results/pifield/pi_field_v6k.pt --report docs/results/pifield/fit_v6k.json
# 법칙의 켈러 분해(전환·소멸·유도 생성·계량 부분, M이 양이 아닌 방향의 수)와 표본 위에서 각 부분이 한 일
python scripts/pi_complex.py --data data/era5_5p625_daily --samples runs/pifield_v6 --out runs/complex/structure.json \
    --laws v6=docs/results/pifield/pi_field_v6.pt k=docs/results/pifield/pi_field_v6k.pt --noise v6=1.4762 k=1.4762
# 두 앙상블 검증을 나란히(공정 CRPS, 퍼짐, 독립 멤버 식의 M → ∞ 평균 RMSE = 이득의 상한), 규모별 이상 상관(ACC)과 진폭.
# Π 앙상블의 멤버는 무작위 힘을 중심화해 두어서 공정 CRPS가 낮게 치우친다(§28.8): ito_exchange.py의 결과에는 짝 항
# crps_pair와 보정값 crps_centred가 함께 들어가고, ensemble_summary.py가 그 짝 비교도 낸다
python scripts/ensemble_summary.py --a runs/complex/final/result.json:kp --b runs/pifield_v6/eval/result.json:v6 --out runs/complex/eval.json
python -I scripts/scale_skill.py --data data/era5_5p625_daily --out runs/complex/scale_skill.json \
    --runs kp=runs/complex/final/kp.mean.npy v6=runs/pifield_v6/eval/v6.mean.npy
# 그림 (영문 라벨)
python scripts/plot_complex.py --help
# Π 법칙 키: "metric": "kahler" | "hermitian" | "full" | "trace" | "off", "metric_bounds": [0.5, 2.0] (M의 고유값 범위),
#   "metric_fields": ["zeta", "lnps"] (계량 부분을 이 장에만), "metric_gain": 1.0

# 코어 설정을 바꾸기: core:{RiemannianGCM 인자 JSON}. 예: 물리 없는 코어
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --no-blend \
    --worlds bare='core:{"conservation":["mass"]}'
```

Python에서:

```python
from ncore.forecast import Forecaster, KalmanBlend
kg = KalmanBlend.load("docs/results/kalman_graph_v3/kalman_blend.pt")
fc = Forecaster("data/era5_5p625_daily", kg.specs)  # v3, v4pi, core6, clim (저장소 루트에서 실행)
x0, t0 = fc.initial_state(["2018-07-01"])
fc.pi_warm_start(x0, t0, ensemble=True)           # Π 장이 전날 잔차로 시작
worlds = fc.run(x0, t0, days=10, ensemble=True)   # {이름: [N, 10, 66, 32, 64]} (u, v, t, z, q × 13층, sp); 앙상블은 평균
best = kg(worlds)                                 # fc.members_out[이름] = 멤버 [N, M, 10, 66, 32, 64]
```

### 균일하지 않은 분할로 돌리기 (design.md §29, 시험 단계)

꼭짓점 수는 그대로 두고 오차가 큰 곳을 촘촘히 나눈 분할이다. 순수 코어에서만 시험했다. Π와 교환자의 표는 균일
분할에서 맞춘 것이라 `core5`, `core6` 등에는 아직 쓸 수 없다.

```bash
# 고정 학습 분할: 하루 잔차 표본(pi_field_fit.py collect)에서 밀도 ρ ∝ (오차 제곱)^(1/3)
python scripts/partition_build.py static --samples runs/pifield/samples.pt --out runs/partition --cvt

# 감시 함수 비교와 신경 연산자 학습(상태 → 밀도), 2017년 검증
python scripts/partition_monitor.py --samples runs/pifield/samples.pt --out runs/partition/monitor

# 그날의 상태로 날짜별 분할 만들기
python scripts/partition_build.py state --monitor runs/partition/monitor/monitor_operator.pt \
    --data data/era5_5p625_daily --dates 2018-01-01 2018-03-12 --static-too --out runs/partition/state

# 순수 코어로 균일 분할과 비교 (물리 소산은 자동으로 균일 분할과 같게 맞춘다)
python scripts/ito_exchange.py --data data/era5_5p625_daily --out runs/partition/trial --n-ics 6 --members 1 \
    --variants base=none part='{"partition": "runs/partition/static_p033.npz"}'
```

`RiemannianGCM(partition="...npz")`가 분할을 읽는다. `partition_nu="grid"`로 두면 ∇⁴ 계수가 분할의 가장 작은
삼각형을 따라 줄어들어 분할의 효과와 소산의 효과가 섞인다. 대비가 큰 분할(양해법 ∇⁴의 안정수 Δt/τ_eff가 1.4 이상)은
지금의 90분 부분 단계에서 발산한다.

### 텐서 분할: 셀의 모양까지 정하기 (design.md §30, 시험 단계)

밀도 ρ는 셀의 크기만 정한다. 계량 M = ρ Â를 주면 모양도 정해진다. Â는 잔차의 구조 텐서나, 가상 차원
z = α × (지형 고도)를 더한 곡면의 계량에서 얻는다.

```bash
# 잔차의 모양, 지형 가상 dz의 모양과 밀도로 분할 만들기 (고정 학습 분할의 밀도와 꼭짓점에서 시작)
python scripts/partition_tensor.py --samples runs/pifield/samples.pt --data data/era5_5p625_daily \
    --static docs/results/partition/warp_p033.npz --out runs/partition/tensor

# 신경 연산자에 지형·육지·해안을 입력으로 더해 학습 (npz의 꼭짓점 장: height, slope, land, coast)
python scripts/partition_monitor.py --samples runs/pifield/samples.pt --out runs/partition/monitor_terrain \
    --static runs/partition/terrain_fields.npz --scale 12

# 예보 비교 (대비가 큰 분할은 부분 단계를 줄여야 돈다)
python scripts/ito_exchange.py --data data/era5_5p625_daily --out runs/partition/trial_tensor --n-ics 6 --members 1 \
    --core-kw '{"n_substeps": 24}' --variants base=none tres='{"partition": "runs/partition/tensor/tensor_res.npz"}'
```

코드에서는 `embedding_metric`(가상 차원의 계량), `ShapeField.fit`(모양 장), `metric_partition`(계량 길이 균등화와
변 뒤집기), `delaunay_flips`(Lawson 변 뒤집기)를 쓴다. 지형만으로 만든 가상 dz 분할(`dz_terrain`)은 가장 작은 셀이
티베트 고원 위에 놓여 20분 부분 단계(`n_substeps` 72)까지 줄여야 돈다.

### 적분량 수지 재기 (design.md §31)

core v6의 항마다 질량, 순환, 물, 열, 에너지가 얼마나 바뀌는지와, 격자 왕복에서 생기는 차를 잽니다(초기일 하나, 4멤버,
10일, 각 3분과 1분 30초쯤).

```bash
python scripts/integral_budget.py 2018-01-15 terms     integral_terms_2018-01-15.json      # 항별 수지 (메시 위)
python scripts/integral_budget.py 2018-01-15 interface integral_interface_2018-01-15.json  # 메시가 만든 변화 대 격자가 받은 변화
```

### 메시 위에서 이어서 적분하기, 면 스펙트럴 출력 (design.md §32, 시험 단계)

기본 예보는 날마다 메시 증가분을 격자로 보냈다가 다음 날 다시 메시로 옮깁니다. `continuous_mesh`는 상태를 메시 위에 두고
출력만 격자로 보내고, `output_remap="face"`는 출력 사상을 면 안의 3차 다항식과 ζ·δ 경로로 바꿉니다.

```bash
python scripts/ito_exchange.py --data data/era5_5p625_daily --out runs/cont --n-ics 6 --members 1 \
  --variants base=none cf='{"continuous_mesh": true, "output_remap": "face"}'
```

순수 코어에서는 2–7일 z500이 크게 좋아집니다(§32.4). v6의 Π 법칙은 날마다 왕복하는 예보의 잔차로 맞춘 것이라, v6에 쓰려면
Π를 다시 맞춰야 합니다.

### 수송 보정과 두 다양체 수송 시험

```bash
# 수송 방식별 속도, 보존량, 가장 빠른 진동수 (약 1분)
python scripts/dual_transport.py docs/results/integral/dual_transport.json
```

`RiemannianGCM(transport_correction=0.1443)`(= 1/(4√3))은 회전 수송 J(ψ, x)를 J(ψ, x + cKx)로 바꿔 같은 꼭짓점에서 위상
속도를 4차로 만든다(design.md §33.6). 시험 스크립트에서는 `--variants tc='{"transport_correction": 0.1443}'`로 쓴다. 가장 빠른
진동수가 1.43배가 되지만 90분 부분 단계(기본)에서도 2018년 6개 초기일 10일 예보가 안정했다.

### 두 다양체 입력 사상

```bash
python scripts/encode_gain.py docs/results/integral/encode_gain.json   # 입력 사상별 와도·발산 이득
```

`RiemannianGCM(input_remap="stokes")`는 바람을 삼각 분할과 쌍대의 마름모 위 1-형식으로 읽어 Stokes로 와도·발산을 구한다.
`input_remap="face"`는 스칼라와 지형도 구면조화로 옮긴다(design.md §33.7). 지금까지 가장 좋은 순수 코어 구성:

```bash
python scripts/ito_exchange.py --data data/era5_5p625_daily --out runs/newcore --n-ics 6 --members 1 --ic-batch 6 \
  --variants base=none new='{"transport_correction": 0.1443, "continuous_mesh": true, "output_remap": "face", "input_remap": "face"}'
```

### 새 코어와 그 위의 v6 (design.md §33.8)

```bash
# 새 순수 코어(corer: 수송 보정 + 이어서 적분 + 면 출력 + 두 다양체 입력, 맞춘 표 없음). 2018 z500 1/5/10일 171/643/875
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds corer=corer --date 2018-07-01
# 그 위의 v6(core6rx4: Itô가 돌려주는 몫 0.27 + 다시 맞춘 Π, 4멤버 평균). 2018 z500 1/5/10일 141/572/798, CRPS 67/239/329
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v6r=core6rx4 --date 2018-07-01
```

다시 맞추는 순서(잔차 수집 약 55분 → 맞춤 1분 → 2018년 검증 약 50분). 수집 세계 `W`는 `core6rx4`의 구성에서 Itô를
`"init": "equilibrium"`으로, `c_visc`·`c_ape` 없이 둔 것이다(design.md §33.8):

```bash
python scripts/pi_field_fit.py collect --data data/era5_5p625_daily --out runs/pifield_v6r --world "$W" --members 4 --stride 2 --paired --batch 6
python scripts/pi_field_fit.py fit --data data/era5_5p625_daily --out runs/pifield_v6r --tables docs/results/pifield/pi_field_v6r.pt \
  --ridges 0.05 0.2 --ens-scale 0.27   # 0.27 = 1 / (fit.json의 flow_ensemble_share_of_residual 최댓값, --ens-scale 없이 맞춘 것)
```

### 10일 근처를 위한 조건: 흡수층, 지표 결합, 17층 (design.md §34)

```bash
# corel: 새 순수 코어 + 뚜껑 아래 흡수층 + 모든 위도의 지표 결합(13층). 2018 z500 5/7/10일 643/771/875 → 635/755/852
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds corel=corel --date 2018-07-01
# corel17: 같은 조건 + 75–275 hPa의 네 층을 둘로 나눈 17층 + 건조 대류 조절. z500 5/7/10일 632/751/846.
#          대류권 3–10일은 조금 더 좋고, 첫날(+0.6)과 성층권(z50 5일 +58)은 corel보다 나쁘다
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds corel17=corel17 --date 2018-07-01
# corer17: 조건 없이 17층 + 건조 대류 조절만
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds corer17=corer17 --date 2018-07-01
```

조건만 따로 켜려면 `core:{JSON}`의 `column_physics`에 넣는다: `"top_relax_days": 5.0`(흡수층, 범위는 `"top_relax_sigma": 0.15`),
`"hs_lat_power": 0.0`(모든 위도의 지표 결합), `"dry_adjustment": true`(건조 대류 조절). 층을 바꾸려면 `"sigma_boundaries"`에
경계 목록을 준다. 17층을 건조 대류 조절 없이 돌리면 2018년 48개 날짜 가운데 1개에서 발산한다. v6(`core6rx4`)에는 이 조건들이
들어 있지 않다. `corel17` 위에서 Π와 Itô를 다시 맞춘 v6는 `core6l17x4`다(design.md §34.9): z500은 `core6rx4`와 같고
(10일 799 대 798) 48개 날짜 × 4멤버 가운데 두 멤버·일이 발산해 기후값으로 바뀌었으므로, v6로는 `core6rx4`를 권한다.

```bash
python -I scripts/forecast.py --data data/era5_5p625_daily --no-blend --worlds v6l17=core6l17x4 --date 2018-07-01
```

저장된 예보를 규모·위도·층별로 진단하려면(`scripts/ito_exchange.py`가 남긴 `NAME.mean.npy`, 첫 세계 대비 짝 차이 포함):

```bash
python scripts/longrange_diag.py runs/A/result.json corer=runs/A/core.mean.npy corel=runs/B/lr13.mean.npy out.json [--drop=2018-02-22]
python scripts/plot_longrange.py --out docs/results/longrange/longrange.png
```

## 4. Kalman graph 가중치 다시 적합 (세계 구성을 바꿀 때)

```bash
python -I scripts/kalman_fit.py --data data/era5_5p625_daily --fit-year 2014 --out runs/my_blend.pt \
    --worlds v3=docs/results/hybrid_v3_daily_checkpoint.pt \
             v4=docs/results/papers/hybrid_v4_daily_checkpoint.pt core=core clim=clim
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01 --blend runs/my_blend.pt
```

2014년 IC 48개 × 10일, 약 30분입니다(앙상블 세계는 멤버 수만큼 더 걸립니다: 지금 기본 그래프의 세계로는 약 2시간
30분). 새 하이브리드 체크포인트나 다른 코어 설정을 세계로 넣으려면 `--worlds`에 추가합니다. 지금 기본 그래프의 세계:
`v3=docs/results/hybrid_v3_daily_checkpoint.pt core6=core6x4 clim=clim
'v4pi=docs/results/papers/hybrid_v4_daily_checkpoint.pt|{"pi_field": {"tables": "docs/results/pifield/pi_field_hybrid_v4.pt", "evolution": "flow", "noise": 1.2721, "members": 4}}'`.
이미 돌려 둔 세계 배열(`scripts/ito_exchange.py`가 남기는 `NAME.mean.npy` 등)로 섞기만 하려면
`scripts/kalman_graph_best.py`를 씁니다(`docs/results/kalman_graph_v3/run.sh`).
시험 연도(2018)로 적합하지 마세요(점수가 낙관적이 됩니다).

## 5. 평가 (2018, IC 48개, 10일)

```bash
# 하이브리드 v3, v4 (공통 표본 채점, 쌍 비교, 스펙트럼)
python -I scripts/evaluate.py --data data/era5_5p625_daily --year 2018 --n-ics 48 --batch 8 --steps 10 \
    --checkpoint docs/results/hybrid_v3_daily_checkpoint.pt docs/results/papers/hybrid_v4_daily_checkpoint.pt \
    --saturation-adjustment --fixers dry_mass --skip-matching-cores --out runs/eval_hybrid_2018.json

# 순수 코어 E0 / E2 비교 (약 20분)
D='"bl_scalars":false,"convection":false,"condensation":false,"radiation":false'
C='"casimir_tau_s":3600,"zeta_hyper_scale":0.5'
python -I scripts/evaluate.py --data data/era5_5p625_daily --year 2018 --n-ics 48 --batch 8 --steps 10 \
    --core-init nnmi --fixers mass --skip-matching-cores \
    --sigma-variants "E0={$C,\"column_physics\":{$D}}" \
                     "E2={$C,\"column_physics\":{$D,\"newtonian\":true,\"newtonian_ref\":\"climatology\"}}" \
    --out runs/eval_core_2018.json

# Kalman graph 전체 실험 (dW 세계와 순환 분석 포함, 수 시간), 이어서 세계 교체 비교 (약 30분, design.md §19)
python -I scripts/kalman_graph_experiment.py --data data/era5_5p625_daily \
    --checkpoint docs/results/hybrid_v3_daily_checkpoint.pt --out runs/kalman_graph
python -I scripts/kalman_graph_refresh.py --reuse runs/kalman_graph --out runs/kalman_graph_v2 \
    --hybrid v4=docs/results/papers/hybrid_v4_daily_checkpoint.pt \
    --core-kw '{"casimir_tau_s":3600,"zeta_hyper_scale":0.5,"conservation":["mass"],"column_physics":{"bl_scalars":false,"convection":false,"condensation":false,"radiation":false,"newtonian":true,"newtonian_ref":"climatology"}}'

# Itô 에너지 교환 (design.md §21): 앙상블 평가(멤버·평균 RMSE, 퍼짐, CRPS, 스펙트럼, 저장고 장부; IC 48 × 멤버 4 약 75분),
# 단열 코어의 에너지 장부(약 10분), 그림
python -I scripts/ito_exchange.py --data data/era5_5p625_daily --out runs/ito --n-ics 48 --members 4 --ic-batch 6 \
    --variants base=none ito='{"init":"zero","members":4}' bs='{"init":"zero","coherent":1.0}'
python -I scripts/ito_budget.py --data data/era5_5p625_daily --out docs/results/ito/budget.json
python -I scripts/plot_ito.py --result runs/ito/result.json

# 구조 진단 (design.md §20): 항별 불변량 예산, 적분기 드리프트, float32 운영 드리프트(약 10분)
python -I scripts/state_evolution.py --data data/era5_5p625_daily --out docs/results/structure/budget.json
# Jacobi 항등식: su(N) 정확 Lie–Poisson vs DEC 괄호, 비점성 순압 30일 Casimir 드리프트(약 2분)
python -I scripts/jacobi_casimir.py --data data/era5_5p625_daily --out docs/results/structure/jacobi_casimir.json
# JW2006 벤치마크를 구조 보존 코어로 (--scheme midpoint 가능)
python -I scripts/jw_baroclinic.py --structure --out docs/results/structure
python -I scripts/plot_structure.py
```

## 6. 하이브리드 학습 (일 단위)

```bash
# v4: v3에서 논문 물리(§17)로 200 반복 미세조정 (약 1시간)
KW='{"casimir_tau_s":3600,"zeta_hyper_scale":0.5,"conservation":["dry_mass"],"column_physics":{"bl_scalars":false,"convection":true,"condensation":true,"radiation":false,"entrainment":3e-4,"dissipative_heating":true}}'
python -I scripts/train_hybrid.py --data data/era5_5p625_daily --out runs/daily_v4 --vertical sigma --initialization nnmi \
    --substeps 16 --saturation-adjustment --init docs/results/hybrid_v3_daily_checkpoint.pt \
    --iters 200 --batch 4 --lr 3e-4 --workers 0 --model-kw "$KW"

# v3: v2(6시간) 체크포인트에서 일평균으로 600 반복 (design.md §10.5; 학습률 등 나머지는 기본값)
python -I scripts/train_hybrid.py --data data/era5_5p625_daily --out runs/daily_v3 --vertical sigma --initialization nnmi \
    --substeps 16 --init docs/results/hybrid_v2_sigma_nnmi_checkpoint.pt --iters 600 --batch 4 --workers 0
```

학습한 체크포인트는 `--worlds 이름=runs/daily_v4/checkpoint.pt`로 바로 예보·Kalman 적합에 쓸 수 있습니다.

## 7. KAI-Alpha에서

`pip install -e .` 하면 `kai.plugins` entry point로 `riemann` 네트워크가 등록됩니다.
`configs/kai/architecture/riemann/`을 KAI의 `configs/architecture/`에, `configs/kai/experiments/*.yaml`을 KAI의
`configs/experiments/<grid>/`에 복사하고 평소처럼 `kai-train`을 실행합니다.

## 참고

- 같은 스레드 수와 배치에서는 결과가 비트 단위로 재현됩니다.
  - 스레드 수나 배치 구성이 바뀌면 부동소수 합산 순서가 달라집니다.
  - v4의 대류 판정이 그 차이를 키워서, 1일 z500이 RMS 약 3 m²/s²(최대 약 85) 다를 수 있습니다. 통계 점수에는 영향이 없습니다.
- 스레드 수: `NCORE_THREADS=4` 또는 `--threads 4`. 무거운 작업 두 개를 동시에 돌리면 크게 느려집니다.
- 설계와 결과: `docs/design.md`. Kalman graph는 §12와 §19, 순수 코어 물리는 §14–18에 있습니다.
