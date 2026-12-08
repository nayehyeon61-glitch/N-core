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
