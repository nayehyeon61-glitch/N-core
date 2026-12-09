# N-core 1단계: 측도 수송(μ→ν)으로서의 flow matching downscaling

## 1. 문제 설정

- 입력 `y`: 저해상도 장 (ERA5 5.625°, 32×64), 출력 `x`: 고해상도 장 (2.8125°, 64×128).
- downscaling은 결정론적 사상이 아니라 **조건부 분포** `ν_y = p(x | y)` 를 표본추출하는 문제다.
  (같은 `y` 에 맞는 고해상도 장은 여러 개 — 아격자 변동성)

## 2. CorrDiff (physicsnemo `examples/weather/corrdiff`)

```
x = E[x|y]  +  (x − E[x|y])
    회귀 μ      잔차 r  ← EDM diffusion
```
- 회귀 UNet(`RegressionLoss`)이 조건부 평균을, EDM(`ResidualLoss`, σ ~ logN(0, 1.2²),
  σ_max ≈ 800)이 잔차를 생성. 법칙: var(r) ≤ var(x) (전분산 법칙) → 잔차가 배우기 쉽다.
- 한계: 잔차 생성은 여전히 **N(0, σ_max²)라는, ν_y 와 아무 관계없는 측도**에서 출발한다.

## 3. Flow matching = 측도 수송

두 측도 μ, ν 와 결합 π(x0, x1) (Γ(μ,ν) 의 원소), 보간 `I(t, x0, x1)` (I(0)=x0, I(1)=x1) 이 주어지면
주변 측도 경로 ρ_t = Law(I_t) 가 생기고, 속도장

  v*(t, x) = E[ ∂_t I_t | I_t = x ]

은 연속 방정식 ∂_t ρ_t + ∇·(ρ_t v*) = 0 을 만족한다. 즉 ODE ẋ = v*(t,x) 의 흐름 사상 Φ_1 이
`(Φ_1)_# μ = ν` 인 수송 사상이다. v* 는 시뮬레이션 없이 회귀로 학습된다:

  min_θ E_{t, (x0,x1)~π} ‖ v_θ(t, I_t) − ∂_t I_t ‖².

μ 가 가우시안이어야 할 이유는 없다 (stochastic interpolants, Albergo et al.; bridge matching, I²SB).
수송 비용(경로 길이, 곡률)은 μ 와 ν 가 가까울수록 작고, 그만큼 적은 ODE 스텝으로 풀린다.

## 4. 설계: 세분화된 측도 이동 μ_y → ν_y

**(a) 출발 측도 μ_y — 조건부, ν_y 근처**

  μ_y = N( E(y), diag(σ₀²) ),   σ₀,c = sqrt(E‖x_c − E_c(y)‖²)   (채널별 최대우도, EMA 갱신)

E(y) 는 CorrDiff 회귀망(= bilinear 업샘플 + UNet 보정). μ_y 의 1차 모멘트는 ν_y 와 같고 2차 모멘트 규모도 맞춘다.
(Stochastic Flow Matching, Fotiadis et al. 2024 의 아이디어.) `source="gaussian"` 은 σ₀ = 1 로 두어
"잔차를 노이즈에서 생성"하는 CorrDiff 형 기준선이 된다.

**(b) 수송 경로 — 스케일 순서의 스펙트럼 보간 (coarse → fine)**

푸리에 공간에서 파수 k 마다 다른 시간 창을 준다:

  X_t(k) = (1 − w_t(k)) X0(k) + w_t(k) X1(k),   w_t(k) = clip((t − s·κ(k)) / (1 − s), 0, 1),  κ = |k|/|k|_max

- 큰 스케일이 먼저, 가장 작은 스케일이 마지막에 이동한다 → 저해상도에서 고해상도로 가는 **세분화된 측도 이동**.
- s = 0 이면 모든 w_t = t, 즉 표준 선형(rectified flow) 경로. `stagger` 하나로 ablation 가능.
- 목표 속도 ∂_t I_t = F⁻¹[ ẇ_t(k) (X1 − X0) ] 는 닫힌 형태.
- t 시점에서 κ < t 인 스케일은 이미 ν 쪽에 도달 → 네트워크는 시간에 따라 다른 대역만 책임진다.

**(c) 2단계 학습 (CorrDiff 와 동일)**
1. 회귀: min ‖E(y) − x‖²
2. E 동결, 속도망 v_θ(x_t, t | up(y), E(y), 지형·해륙마스크) 를 flow matching 손실로 학습.
3. 추론: x0 ~ μ_y, Heun ODE 로 t: 0→1 적분, 앙상블은 x0 의 노이즈만 바꿔서.

## 5. 코드 대응

| 개념 | 파일 |
|---|---|
| 스펙트럼/선형 보간, 목표 속도 | `ncore/downscaling/interpolants.py` |
| E(y), μ_y, flow 손실, ODE 샘플러 | `ncore/downscaling/model.py` |
| lat-lon UNet (경도 주기 패딩) | `ncore/downscaling/networks.py` |
| CRPS, RMSE, spread-skill, 동서 스펙트럼 | `ncore/downscaling/metrics.py` |
| ERA5 WB2 5.625°/2.8125° 데이터 | `ncore/data/era5_wb2.py` |
| 실험 | `scripts/run_experiment.py` |

## 6. 한계와 다음 단계

- 2D FFT 를 위경도 격자에 그대로 적용 (위도 방향 비주기) → 다음 단계에서 구면조화(SHT) 기반 κ 로 교체하면
  N-core 2단계(리만 다양체 위 동역학)와 자연스럽게 이어진다 (κ ↔ 구면 라플라시안 고유값 l(l+1)).
- 결합 π 는 현재 (x0, x1) 독립 결합. 미니배치 OT 결합은 같은 y 를 공유하는 쌍이 없어 의미가 작다.
- 5.625°→2.8125° 는 ×2 이고 두 해상도 모두 같은 ERA5 의 보존적 재격자화라, CorrDiff(25km→2km, 다른 모델)보다
  훨씬 쉬운 문제다. 생성 모델의 이득은 주로 고파수 스펙트럼과 CRPS 에서 드러난다.

## 참고
- Mardani et al. 2025, Residual corrective diffusion modeling for km-scale atmospheric downscaling (CorrDiff)
- Lipman et al. 2023, Flow Matching for Generative Modeling; Liu et al. 2023, Rectified Flow
- Albergo, Boffi, Vanden-Eijnden, Stochastic Interpolants (JMLR 2025); Chen et al. 2024 (ICML), forecasting with stochastic interpolants
- Fotiadis et al. 2024, Stochastic Flow Matching for resolving small-scale physics (arXiv:2410.19814)
- Liu et al. 2023, I²SB: Image-to-Image Schrödinger Bridge
- Rissanen et al. 2023, Generative modelling with inverse heat dissipation (스케일 순서 생성의 선행)

## 7. 실험 1: ERA5 5.625° → 2.8125° (2015–2017 학습, 2018 평가)

설정: 6시간 간격, 학습 4384 / 평가 92 시각(2018, 16 간격), 변수 t2m·u10·v10·z500·t850 + 지형·해륙마스크.
UNet base 24 (약 1.5M 파라미터), 회귀 1500 step, FM 각 1500 step (batch 16, AdamW 2e-4), 클라우드 CPU.
샘플링: Heun 8 step (16 NFE), 앙상블 8. 점수는 위도 가중, 물리 단위.

| 모델 | t2m RMSE / CRPS | u10 RMSE / CRPS | v10 RMSE / CRPS | z500 RMSE / CRPS | t850 RMSE / CRPS | SSR (평균) |
|---|---|---|---|---|---|---|
| bilinear | 1.51 / 0.889 | 1.51 / 1.07 | 1.5 / 1.07 | 126 / 81.5 | 1.04 / 0.738 | – |
| 회귀 E(y) (CorrDiff 1단계) | 0.904 / 0.612 | 0.766 / 0.549 | 0.724 / 0.521 | 78.6 / 55.1 | 0.778 / 0.565 | – |
| FM, μ=N(E(y),I) (CorrDiff형) | 2.06 / 1.1 | 0.994 / 0.506 | 0.861 / 0.441 | 226 / 138 | 1.3 / 0.742 | 2.26 |
| FM, μ=N(E(y),σ_ML²) 선형 | 0.961 / 0.475 | 0.798 / 0.387 | 0.754 / 0.367 | 83.5 / 41.8 | 0.784 / 0.397 | 1.08 |
| FM, μ=N(E(y),σ_ML²) 스펙트럼 | 0.974 / 0.481 | 0.8 / 0.391 | 0.757 / 0.37 | 84.7 / 42.3 | 0.825 / 0.418 | 1.05 |

고파수(k>32, 저해상도에 없는 스케일) 파워 비 (모델/정답, 1이 이상적):

| 모델 | t2m | u10 | v10 | z500 | t850 |
|---|---|---|---|---|---|
| bilinear | 0.03 | 0.03 | 0.05 | 0.18 | 0.05 |
| 회귀 E(y) (CorrDiff 1단계) | 0.50 | 0.23 | 0.40 | 1.92 | 0.20 |
| FM, μ=N(E(y),I) (CorrDiff형) | 32.10 | 6.24 | 2.20 | 880.82 | 33.31 |
| FM, μ=N(E(y),σ_ML²) 선형 | 1.95 | 0.93 | 0.94 | 23.54 | 2.75 |
| FM, μ=N(E(y),σ_ML²) 스펙트럼 | 1.93 | 0.86 | 0.89 | 23.71 | 3.37 |

![spectra](figures/era5_exp1/spectra.png)
![u10](figures/era5_exp1/sample_u10.png)

**해석**
- μ_y = N(E(y), σ_ML²) 에서 출발한 FM 은 회귀 대비 CRPS 를 모든 변수에서 22–29% 줄이고, spread-skill 비가 약 1.0 (보정이 잘 됨).
  앙상블 평균 RMSE 는 회귀보다 약간 높다 (멤버 8개, 회귀는 RMSE 를 직접 최적화).
- 같은 계산 예산에서 N(E(y), I) (CorrDiff 형, 노이즈에서 잔차 생성) 는 노이즈를 다 지우지 못해 과분산 (SSR 2.3), 고파수 파워 수십 배.
  → 출발 측도를 ν_y 가까이 두는 것이 짧은 학습·적은 스텝에서 결정적. (EDM 이 더 많은 학습·스텝이면 따라잡을 수 있으므로 공정 비교는 아님.)
- u10·v10 의 고파수 파워 비 ≈ 0.9 로 회귀(0.2–0.4)의 평활화를 크게 해소.
- 매끄러운 장(z500, t850)은 고파수에 잉여 파워 (μ_y 의 백색잡음 바닥이 남음). σ_ML 이 스케일 무관한 상수라서
  작은 스케일에 너무 많은 질량을 둔다.
- 스펙트럼 경로(stagger 0.5)는 선형 경로와 거의 같다 (이번 규모에서는 이득 없음).

**다음 실험 제안**: μ_y 의 공분산을 잔차 스펙트럼에 맞춘 Σ_r(k) (푸리에 대각) 로 바꾸기 → 고파수 잉여 제거, 그 위에서 스펙트럼 경로 재평가.
더 긴 학습 / GPU 에서 CorrDiff EDM 과 같은 예산 비교.

## 8. 결합 실험용 인터페이스

`ncore.downscaling.pipeline.Downscaler(run_dir, config)` — 물리 단위 입력 (B,5,32,64) → 출력 (B,N,5,64,128).
체크포인트·`stats.npz`(정규화 평균/표준편차, 지형·해륙마스크, 채널 순서, 위도) 는 run 디렉터리에 저장.
