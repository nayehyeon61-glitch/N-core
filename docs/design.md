# N-core: 리만 다양체 위에서 푸는 dynamic core 설계

> 전체 구조 (1) downscaling → **(2) Riemannian dynamic core** → (3) upscaling 중 (2)를 다룹니다.
> 목표는 dinosaur의 spectral(구면조화) 방식이 아니라, **다양체 자체를 이산화**하고 그 위에서
> 미분형식·Hodge star·Laplace–Beltrami로 PDE를 푸는 것입니다. 학습·시험 데이터는 ERA5 5.625°,
> 6시간 간격 4년(2015–2017 학습, 2018 시험)입니다.

## 1. dinosaur 분석: 무엇을 바꾸었나

dinosaur(NeuralGCM의 core)는 σ-좌표 primitive equation을 spectral 방법으로 풉니다.

| 구성 요소 | dinosaur | N-core (이 저장소) |
|---|---|---|
| 상태 변수 | ζ, δ, T′, ln pₛ, tracer (σ 레벨, **modal** 계수) | ζ, δ, T, q (ERA5 기압면), Φ_b (1000 hPa 지오퍼텐셜) — **mesh 정점 값(0-form)** |
| 수평 공간 | `spherical_harmonic.py`: Legendre 변환 + FFT, nodal ↔ modal 왕복 | `manifold/mesh.py`: 이십면체 단순복합체(Regge 메트릭), 변환 없음 |
| 미분 연산 | 구면조화 계수 곱 (∂λ, ∇², curl/div_cos_lat) | `manifold/operators.py`: 외미분 d, 쐐기곱 ∧, Hodge star ⋆ (DEC/FEEC) |
| ψ, χ 역산 | 대각 −l(l+1)/a² 나눗셈 | 약형식 Poisson (Lax–Milgram, 평균 0 부분공간) |
| 중력파 | `implicit_terms`/`implicit_inverse`, 파수 l마다 대각 | 같은 IMEX 구조, 연직 모드 × Laplace–Beltrami 고유모드별 Helmholtz |
| 시간적분 | `imex_rk_sil3` | 같은 SIL3 tableau (Whitaker & Kar 2013) |
| 소산 | spectral 지수 필터 | −ν Δ²(Laplace–Beltrami 제곱) |
| 연직 | σ 좌표 (지형 포함) | ERA5 기압면 그대로, 평평한 하부 경계 (지형은 학습 물리가 보정) |
| 학습 결합 | NeuralGCM: 물리 net + core, 온라인 학습 | 같은 방식 (`hybrid/physics.py`), KAI `Architecture`로도 사용 가능 |

dinosaur의 핵심 아이디어 중 그대로 가져온 것은 (i) 와도–발산 형식, (ii) IMEX로 빠른 중력파만 암시적으로
처리, (iii) 미분 가능한 core 안에 학습 tendency를 더하는 구조입니다. 바꾼 것은 **수평 이산화 전체**입니다.

## 2. 다양체 → 물리: 왜 이 구성인가

참고: Lee, *Introduction to Smooth Manifolds* 11–16장(리만 메트릭, 미분형식, 방향, Stokes, de Rham),
Lee, *Introduction to Riemannian Manifolds* 2장(divergence, Laplacian, Hodge star), Needham(형식의 기하적 의미).

**영역.** 대기의 수평 영역은 리만 다양체 (S², g), g = a²(dφ² + cos²φ dλ²) 입니다. 위경도는 이 다양체의
한 chart일 뿐이고 극에서 특이합니다. 물리 법칙은 chart가 아니라 (M, g)에 정의되어 있으므로, chart 없이
다양체를 직접 이산화합니다.

**변수는 미분형식.**
- 바람 u ↔ 1-form u♭ = g(u, ·).
- 와도: ζ·vol = d u♭ (2-form). 발산: δ = ⋆d⋆u♭. 둘 다 Stokes 정리(Lee 16장)로 "닫힌 곡선 순환/플럭스".
- Hodge 분해: u♭ = ⋆dψ + dχ (+ 조화형식). S²에서는 H¹_dR(S²) = 0이므로 조화 성분이 없고, (ζ, δ)가 바람을 완전히 결정합니다. 그래서 ζ = Δψ, δ = Δχ, Δ = ⋆d⋆d (Laplace–Beltrami).
- 운동량 방정식(vector-invariant): ∂u♭/∂t = −η i_u(vol) − d(K + Φ) − ω ∂u♭/∂p, η = ζ + f.

**두 가지 구조: 위상(topology)과 메트릭.** 와도–발산 형식으로 쓰면 모든 수평항이 두 쌍선형 연산으로 줄어듭니다.

- J(a, b) = ⋆(da ∧ db) = k·(∇a × ∇b): **메트릭이 필요 없는** 쐐기곱 (방향만 필요). 이류·회전 담당.
- D(a, b) = ⋆d(a ⋆db) = ∇·(a∇b): **Hodge star(메트릭)**가 들어가는 유일한 곳. 발산·압력경도 담당.

```
∂ζ/∂t = −J(ψ,η) − D(η,χ) − D(ω,ψ_p) − J(ω,χ_p)
∂δ/∂t =  D(η,ψ) + J(η,χ) − Δ(K+Φ) − J(ψ_p,ω) − D(ω,χ_p)
∂T/∂t = −J(ψ,T) − ∇χ·∇T − ω ∂T/∂p + κTω/p
ω(p) = −∫₀ᵖ δ dp′,   ∂Φ/∂ln p = −RT,   ∂Φ_b/∂t = (R T_b/p_b) ω_b − u_b·∇Φ_b
```

**이산화 = de Rham 정리.** de Rham 정리(Lee 16장)는 미분형식의 코호몰로지와 단순 코사슬(cochain)의
코호몰로지가 같다고 말합니다. 그래서 형식을 단순복합체 위 코사슬로 옮기면 d가 정확히(경계 연산자의 전치로)
보존됩니다 — 이것이 DEC/FEEC(Whitney 형식)입니다.
- **메트릭 = 변 길이(Regge calculus).** 각 삼각형의 면적·각도·cot는 변 길이만으로 계산합니다(Heron, 코사인 법칙). Hodge star ⋆₁은 cot 공식, ⋆₀은 쌍대 면적(lumped mass).
- 이십면체 4회 세분: 정점 2562개, 최소 변 441 km, 모든 각 예각(Delaunay) → ⋆₁ 양의 정부호. 오일러 표수 V − E + F = 2 확인(테스트).
- 극 특이점이 없어서, 위경도 격자에서 생기는 극 근처 CFL 제한(5.625°에서 경도 간격 30 km)이 사라집니다.

**보존 법칙은 Stokes에서 나온다.** P1 Galerkin Jacobian t(φ,a,b) = ∫φ da∧db 은 닫힌 곡면에서 Stokes로
t(φ,a,b) = t(a,b,φ) 이고 (a,b)에 반대칭이므로 ∫aJ = ∫bJ = 0 (Arakawa/Jespersen). 결과적으로 순압 부분의
에너지와 엔스트로피가 semi-discrete 수준에서 정확히 보존됩니다 — 테스트에서 하루 적분 후 상대오차 < 10⁻⁶.

## 3. Evans PDE와의 연결 (solver의 해석적 기반)

| Evans | core에서의 역할 |
|---|---|
| §5 Sobolev 공간, §5.8.1 Poincaré 부등식 | H¹(S²)/ℝ에서 ∫\|∇ψ\|²가 강제적(coercive) → Poisson 역산이 잘 정의됨 |
| §6.1–6.2 약해, Lax–Milgram, Fredholm alternative | −Δψ = ζ 는 ∫ζ dA = 0 일 때만 해가 있음 → 모든 ζ, δ tendency와 노이즈를 평균 0으로 투영 |
| §2.2 / §6.1 부분적분 | 모든 연산을 약형식으로: (MΔf)_i = −∫∇φ_i·∇f (P1에서 정확) |
| §2.3 / §7.1 열방정식·포물형 | 초확산 −νΔ², 그리고 Itô 생성자 ½σ²Δ_g (아래 4장) |
| §2.4 / §7.2–7.3 쌍곡형, 에너지 방법 | 중력파 계: 연직 모드별 파동방정식 δ_tt = c_m²Δδ → 암시적 Helmholtz (1 + γ²c_m²μ_k) |
| §2.4 에너지 추정 | 이산 에너지·엔스트로피 보존 (Arakawa 구조) |

연직 모드 위상속도 c_m = 304, 136, 57, 35, 23 m/s … (Lamb 파 포함) 이며, 이를 암시적으로 처리해서
Δt = 1 h (6시간당 6 step)로 안정적으로 적분합니다(명시적 RK4라면 ~15분).

## 4. Itô 미적분과 확률적 core (dx, dy, dW)

참고: Lecture 4 (Itô's stochastic calculus and SDE), Cheng–Zhang–Sra, *Theory and Algorithms for
Diffusion Processes on Riemannian Manifolds* (arXiv:2204.13665).

**미분형식의 규칙에 dW를 추가.** 결정론적 dx, dy는 dx∧dx = 0, 1차 근사만 남습니다. Itô 미분에서는
dW dW = dt, dW dt = 0, dt dt = 0 이므로 2차 항이 살아남아

    df(X) = f′ dX + ½ f″ d[X,X]

가 됩니다. 다양체 위에서는 2차 항이 **메트릭**을 요구합니다:

    d f(x_t) = ( ⟨df, β⟩ + ½σ² Δ_g f ) dt + σ ⟨df, dB^g⟩

즉 Itô 보정항이 바로 Laplace–Beltrami 연산자입니다. 다양체 위 Brownian 운동은 생성자 ½Δ_g를 갖는 확산이고,
Feynman–Kac에 의해 u(x,t) = E[f(x_t)]가 ∂u/∂t = β·∇u + ½σ²Δ_g u를 풉니다. 바람을 β로 두면 이것은 core가
Eulerian으로 푸는 이류–확산 방정식과 같은 방정식입니다 — **Lagrangian SDE와 Eulerian PDE가 같은 다양체 연산자를 공유**합니다.

**구현 (`ncore/stochastic/`).**
1. `geometric_sde.py` — 논문 Eq. (1.2)의 geometric Euler–Maruyama: x_{k+1} = Exp_{x_k}(δβ + √δ σ ξ_k),
   ξ_k ~ N_{x_k}(0, I) (접공간 표준정규). Eq. (1.3)의 비가우스(Rademacher) random walk도 지원. 한 step 오차 O(δ^{3/2}),
   W₁ 오차 Õ(δ^{1/2}) (Lemma 4, Theorem 1; 곡률 상수는 구면에서 Ric = 1/a²).
2. `wiener.py` — 장(field) 값 dW: Q-Wiener 과정 W_t = Σ_k √q_k β_k(t) e_k, e_k는 mesh Laplace–Beltrami 고유함수,
   q_k ∝ (1 + ℓ²μ_k)^{−α} (Whittle–Matérn, Q = (1 − ℓ²Δ)^{−α}). 상수 모드 제거로 ∫dW dA = 0 (Fredholm 조건 유지).
3. `forcing.py` + `PressurePrimitiveEquations.integrate(noise=...)` — 확률적 core
   dS = [Dyn(S) + Phys_θ(S)] dt + Σ_θ dW. Σ는 각 step **시작 시점** 상태로 평가(비예측적, Itô) → 확률항은 Euler–Maruyama.
   Itô 공식에서 에너지 원천 ½Tr(ΣQΣᵀ)dt가 생깁니다(Stratonovich면 숨겨지는 항).

**검증 (`tests/test_stochastic.py`).** E[ΔW] = 0, 면적평균 E[ΔW²] = dt, 이차변분 [W,W]₁ = 1, Itô isometry,
구면 Brownian 운동 E⟨x_t, x₀⟩ = e^{−σ²t} (가우스·Rademacher 모두), 그리고 입자 평균 E f(x_t)와 mesh 열방정식 해의 일치(Feynman–Kac).

현재 학습은 결정론적(MSE)으로 했고, Σ_θ의 진폭은 아직 학습하지 않았습니다. 다음 단계는 앙상블 CRPS로 Σ_θ를 학습하는
것입니다(stochastic NeuralGCM과 같은 방식).

## 5. 하이브리드 모델과 KAI 연결

```
x_t (위경도, ERA5 13 기압면: u v t z q)
  │ encode: mesh로 보간, (u,v) → (ζ,δ) 약형식 외미분
  ▼
S_t ── IMEX SIL3 × 6 step: ∂S/∂t = Dyn(S) + Phys_θ(S, 일사·지형·위치) [+ Σ dW] ──▶ S_{t+6h}
  │ decode: ψ,χ = Δ⁻¹(ζ,δ), u = k×∇ψ + ∇χ, Φ 정역학 적분
  ▼
x_{t+6h} = x_t + R[decode(S_{t+6h}) − decode(S_t)]      (증분만 되돌려서 보간 오차 제거)
```

- 학습 물리 `ManifoldPhysics`: 정점별 열(column) MLP + **manifold diffusion block** h ← h + MLP([h, ℓ²Δh]). 이웃 정보도 core와 같은 Laplace–Beltrami로 전달하므로 network 자체도 위경도 chart가 아니라 다양체 위에 정의됩니다. 출력층 0 초기화 → 학습 전에는 순수 core와 정확히 같음.
- KAI: `ncore.kai_plugin` 이 `architecture` 타입 `riemann`으로 등록됩니다(`kai.plugins` entry point). KAI가 주는 정규화된 상태를 물리 단위로 되돌려 core를 돌리고 다시 정규화합니다. u, v, t, z(+q)가 있는 기압면을 자동으로 찾고, core가 다루지 않는 지상 변수는 현재 persistence로 통과시킵니다. KAI의 합성 데이터 smoke 실험(`one_step` → `multi_step` 2–3 step)이 끝까지 돌아가는 것을 확인했습니다.

## 6. 결과: ERA5 2018 (5.625°, 6시간 간격)

학습: 2015–2017 (6시간 간격 전체, 배치 8, 1200 iter, 1-step MSE, CPU 4코어 약 1.8시간). 시험: 2018년에서 고르게 뽑은
초기시각 48개, 각 72시간(12 step) 예측. 위도 가중 RMSE. z는 지오퍼텐셜(m²/s², ÷9.81 하면 m).
"core"는 학습 없는 순수 Riemannian core, "hybrid"는 core + 학습 물리입니다. 전체 수치는 `docs/results/eval_2018_hybrid_v1.json`.

| 변수 | 모델 | 6 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|---|
| z500 | persistence | 217 | 567 | 791 | 901 |
|  | core | 183 | 361 | 560 | 710 |
|  | **hybrid** | **98** | **240** | **421** | **621** |
| t850 (K) | persistence | 1.18 | 2.67 | 3.55 | 3.90 |
|  | core | 0.98 | 1.98 | 3.14 | 4.04 |
|  | **hybrid** | **0.81** | **1.60** | **2.42** | **3.14** |
| u850 (m/s) | persistence | 2.02 | 4.59 | 5.79 | 6.26 |
|  | core | 1.96 | 3.73 | 5.11 | 6.02 |
|  | **hybrid** | **1.49** | **2.86** | **4.11** | **5.23** |
| v500 (m/s) | persistence | 3.59 | 8.22 | 9.90 | 10.4 |
|  | core | 2.73 | 5.43 | 7.00 | 8.01 |
|  | **hybrid** | **2.11** | **3.93** | **5.55** | **7.11** |
| q700 (g/kg) | persistence | 0.51 | 1.17 | 1.48 | 1.59 |
|  | core | 0.42 | 0.89 | 1.28 | 1.57 |
|  | **hybrid** | **0.38** | **0.77** | **1.09** | **1.35** |

해석:
- 학습이 전혀 없는 core만으로도 모든 변수·리드에서 대부분 persistence보다 낫습니다(t850 72 h만 예외). 다양체 위 동역학이 실제 대기 변화를 설명한다는 뜻입니다.
- 학습 물리를 더하면 z500 6 h 오차가 절반으로 줄고(183 → 98), 72 h까지 모든 변수에서 core와 persistence보다 낫습니다.
- 비교 기준: WeatherBench(5.625°, 2017–2018)의 z500 72 h RMSE는 persistence 936, IFS T42 489, 운영 IFS 154입니다. 이번 hybrid(621)는 아직 T42 수준에 못 미칩니다. CPU에서 1-step만 짧게 학습했고, 지형 없는 하부 경계를 쓰기 때문입니다. multi-step 미세조정과 σ 좌표가 다음 개선 대상입니다.

## 7. 2.8125° 격자에서 쓰기 (downscaling 결합 실험용)

- 입력/출력: `RiemannianGCM.forward(x, {"time": unix초 [B]})`, `x`는 `u v t z q` 각각 `[B, L, H, W]` 물리 단위
  (z: 지오퍼텐셜 m²/s², q: kg/kg, 위도 남→북 cell-centred, 경도 0°부터 동쪽). 같은 형식으로 6시간 뒤 상태를 돌려줍니다.
  위경도 배열만 바꾸면 어떤 H×W에도 붙습니다(보간 가중치는 생성 시 계산).
- 2.8125°(128×64)에는 `mesh_level=5`(10242 정점, ~240 km)를 권장합니다. CPU에서 확인: 생성 172초, 최대 메모리 6 GB,
  6시간 1 step(배치 2, IMEX 12 step) 12초, 출력 유한값. mesh level 4로도 128×64 입출력은 그대로 돌아갑니다.
- 학습 물리는 정점별 MLP + 정규화된 Laplace–Beltrami 블록이라 mesh 해상도에 무관하게 같은 가중치를 쓸 수 있지만,
  level 5에서의 성능은 아직 검증하지 않았습니다(재학습 또는 미세조정 권장).
- level 5 이상에서는 현재의 dense Poisson/Helmholtz 행렬(V²)이 메모리를 지배합니다. 더 올릴 때는 희소 CG 해법으로 바꾸는 것이 다음 작업입니다.

## 8. v2 강화: 지형, 곡률, de Rham 구조

### 8.1 지형 추종 σ 좌표 (`ncore/dynamics/sigma.py`)

3차원 대기를 다양체 S² × (0, 1]_σ 로 보고, σ = p/pₛ 면들을 **지형을 따르는 엽층(foliation)**으로 씁니다. 바닥 잎
σ = 1이 지표이고 그곳의 지오퍼텐셜이 지형 Φₛ(x)입니다. 잎이 Φ의 등위면이 아니라서 잎 위의 기압경도력에 보정항이 붙습니다.

    −∇_p Φ = −∇_σ Φ − R T_v ∇ln pₛ

와도–발산 형식에서는 이 항이 −R J(T_v, ln pₛ) (ζ 식)와 −R D(T_v, ln pₛ) (δ 식)가 됩니다. J(T_v, ln pₛ)는 지형 때문에 잎이
기울어서 생기는 **솔레노이드(경압) 와도 원천**이고, 평평한 v1 core에는 없던 항입니다. 예측 변수는 ζ, δ, T, q, ln pₛ이고
연속방정식 ∂ln pₛ/∂t = −∫₀¹(δ + u·∇ln pₛ)dσ, σ̇, ω/p는 dinosaur와 같은 형태입니다.

- **균형 보존**: 정지한 등온 대기가 3 km 산 위에서 정역학 평형이면, 이산 연산자에서 D(a,b) = aΔb (a 상수)가 정확히 성립해
  −ΔΦ − R D(T, ln pₛ) = 0 이 됩니다. 24시간 적분 후 잔여 발산·와도 < 1e-7 (테스트).
- **지형 보정 확산**: 확산을 σ면 위 원시 값이 아니라 균형에서 벗어난 부분(ln pₛ + Φₛ/(R T_v), T − (∂T/∂ln σ)·ln pₛ′)에 겁니다.
  보정 전에는 확산 자체가 산 위에서 순환을 만들었습니다(24시간 후 와도 8e-6 → 보정 후 1e-8).
- **가온위**: 정역학과 기압경도에 T_v = T(1 + 0.608q)를 씁니다. 수증기를 무시하면 하층에서 지오퍼텐셜이 수백 m²/s² 어긋납니다.
- **ERA5와의 연결**: 기압면 열(column)을 ln p에 대해 선형으로 σ면(p = σpₛ)에 보간하고, 되돌릴 때는 지하 기압면을 표준 감률(6.5 K/km)과
  정역학으로 외삽합니다. 한쪽 좌표가 항상 고정(ln P_j 또는 ln σ_k)이라서 searchsorted 한 번으로 미분 가능하게 처리됩니다.

### 8.2 곡률과 Killing 장 (`ncore/manifold/complex.py`, σ core의 점성)

- **가우스 곡률**을 각결손 K_i = (2π − Σθ)/M_i 로 계산합니다. 이산 Gauss–Bonnet Σ K_i M_i = 2πχ = 4π 가 정확히 성립합니다
  (Lee, *Riemannian Manifolds* 9장). mesh에서 K·a² ≈ 1 (0.997–1.145, 12개 원래 꼭짓점에서 큼).
- 리만 다양체 위 Navier–Stokes 점성 연산자는 Δ_B + Ric 이고, 와도에 대해서는 Δ + 2K 가 됩니다. 이 연산자는 강체 회전(구면의 Killing 장,
  l = 1 모드)에서 0이므로, 점성이 각운동량을 깎지 않습니다. v2는 ζ, δ 초확산을 −ν(Δ + μ₁)² 로 바꿨습니다. μ₁은 mesh Laplacian의
  l = 1 고유값(=2K̄의 이산판, μ₁a² = 1.998)이라서 **이산 Killing 장에서 정확히 0**입니다. 강체 회전 와도의 감쇠율이 Δ²에 비해 1/1000 이하(테스트).

### 8.3 이산 de Rham 복합체와 Hodge 이론 (`ncore/manifold/complex.py`)

- d₀ (정점→변), d₁ (변→면) 부호 접속행렬과 ⋆₀, ⋆₁, ⋆₂ (Regge 메트릭)로 전체 복합체를 명시적으로 만들었습니다.
- **d₁d₀ = 0** 정확히, 오일러 표수 2, **Betti 수 (1, 0, 1)** 를 Hodge Laplacian Δ₀, Δ₁, Δ₂의 핵 차원으로 확인합니다.
  b₁ = 0이 "바람에 조화 성분이 없다 ⇒ (ζ, δ)가 바람을 완전히 결정한다"는 Hodge 분해의 근거입니다.
- core의 cot 강성행렬이 정확히 d₀ᵀ⋆₁d₀ 임을 확인해서, vertex 연산자가 이 복합체에서 유도된 것임을 검증합니다.

### 8.4 결과 (v2, σ core)

ERA5 2018, 초기장 48개, 위도 가중 RMSE (z: m²/s², sp: Pa). 순수 core끼리 비교(학습 없음):

| | 6 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|
| z500 persistence / 등압 core / σ core | 217 / 183 / 209 | 567 / 361 / 368 | 791 / 560 / 539 | 901 / 710 / **654** |
| z850 persistence / 등압 core / σ core | 177 / 163 / 192 | 409 / 315 / 324 | 566 / 484 / 465 | 637 / 599 / **553** |
| t850 persistence / 등압 core / σ core (K) | 1.18 / 0.98 / 0.99 | 2.67 / 1.98 / 2.02 | 3.55 / 3.14 / 3.09 | 3.90 / 4.04 / **3.83** |
| sp persistence / σ core | 230 / 215 | 542 / 388 | 734 / 590 | 819 / 728 |

지형이 들어간 σ core는 48–72시간에서 낫고(z500 72h 710 → 654), 6시간에서는 초기 불균형 때문에 오히려 나쁩니다.
그 6시간 문제를 9장의 느린 다양체 초기화로 고쳤습니다. 하이브리드 결과는 9.5절에 있습니다.

## 9. 책 기반 solver 보강: 느린 불변다양체, 다양체 위 확률미분, sub-Riemannian 잡음

참고: Nipp & Stoffer, *Invariant Manifolds in Discrete and Continuous Dynamical Systems* (EMS Tracts 21);
Émery, *Stochastic Calculus in Manifolds* (Springer 1989, e-ISBN 978-3-642-75051-9);
Barilari–Boscain–Sigalotti (eds.), *Geometry, Analysis and Dynamics on sub-Riemannian Manifolds* Vol. I (Baudoin), Vol. II (Thalmaier).

### 9.1 약했던 곳: 초기 불균형 충격

v2 순수 σ core의 6시간 z500 RMSE는 204로 persistence(211)와 거의 같았습니다. 24시간부터는 크게 앞서므로
역학은 맞는데, **출발 상태가 느린 다양체 위에 있지 않아** 처음 몇 시간 동안 중력파가 튀는 것입니다.
5.625° 격자 → mesh 보간과 압력면 → σ 보간이 균형(지균·정역학 조정)을 깨뜨리기 때문입니다. 지표 기압 경향
잡음 N₁ = ⟨|∂pₛ/∂t|⟩는 1.1 hPa/h로, 균형 잡힌 모델의 전형값(0.1–0.4 hPa/h)보다 몇 배 큽니다.

### 9.2 느린 불변다양체 초기화 (`ncore/dynamics/initialization.py`)

연직 모드 m(위상속도 c_m)과 Laplace–Beltrami 고유모드 k(고윳값 μ_k)마다 중력파 좌표 y = (δ̂, ĝ)는

    ẏ_mk = Λ_mk y_mk + N_mk(x, y),   Λ_mk = [[0, μ_k], [−c_m², 0]],   |ω_mk| = c_m √μ_k

를 따릅니다(g는 선형 지오퍼텐셜, x는 소용돌이도·비중력파 성분·q 같은 느린 좌표). 빠른 모드에서는
ε = 1/|ω|인 **특이섭동계** ε ẏ = g(x, y)입니다.

- Nipp–Stoffer 10장: 이런 계에는 근집합 g(x, h) = 0에서 O(ε) 떨어진 불변다양체 y = h(x, ε)가 있습니다.
- 11장(강성 Runge–Kutta): Λ를 암시적으로 푸는 방법(우리 SIL3 IMEX)은 스스로 O(ε)만큼 가까운 불변다양체를 가집니다.
  즉, 한 번 다양체 위에 올려놓으면 시간적분이 느린 성질을 유지합니다.
- Machenhauer(1977) 반복은 근집합 ẏ = 0에 대한 고정점(graph transform) 반복입니다. 모드별로 Λ를 정확히 역산하면

      Δδ̂ = ġ̂ / c_m²,     Δĝ = −δ̇̂ / μ_k      (주기 < 12 h인 모드만)

  Δg는 중력파 고유벡터로 구현합니다. δ' = Eα에 대한 core의 선형 응답 (T', s') = (Aδ', b·δ')가 g를
  G_v δ' = −E c² α만큼 바꾸므로 α = δ̇̂/(μ c²)이고, (ΔT, Δs)는 core의 `implicit_terms`를 δ'에 적용한 것입니다.
  새 연산자를 만들지 않고 IMEX solver가 쓰는 바로 그 모드 분해(`vm_E`, `hm_fwd`)를 씁니다. 소용돌이도와 q는 그대로 둡니다.
- 모델에서는 `RiemannianGCM(..., initialization="nnmi")`(KAI: `initialization: nnmi`). 증분은 균형 상태에서 잽니다:
  x_{t+6h} = x_t + R[decode(S_{t+6h}) − decode(S_t^bal)]. 따라서 제거된 중력파 잡음이 예보에 더해지지 않습니다.

결과(순수 σ core, ERA5 2018 초기장 8개, RMSE):

| 초기화 | 불균형 | z500 6h | z500 24h | t850 6h | u850 6h | v500 24h |
|---|---|---|---|---|---|---|
| 없음 | 41 754 | 204 | 328 | 1.00 | 2.05 | 4.99 |
| **주기 < 12 h, 3회 반복 (기본값)** | **802** | **134** | 301 | 0.99 | 2.04 | 4.99 |
| 주기 < 24 h, 3회 | 1 841 | 153 | 296 | 0.99 | 2.11 | 5.02 |
| 주기 < 48 h, 4회 | 5 127 | 150 | 291 | 1.03 | 2.66 | 5.08 |
| Helmholtz형, 부드러운 차단 6 h, 3회 | 3 698 | 131 | 298 | 0.99 | 2.01 | 5.00 |
| Helmholtz형, 부드러운 차단 12 h, 3회 | 912 | 147 | 295 | 0.99 | 2.03 | 5.01 |
| persistence | | 211 | 561 | 1.21 | 1.99 | 8.05 |

- N₁: 1.1 → 0.33–0.42 hPa/h (처음 12시간). 초기화가 바꾸는 양은 z500 156 m²/s², pₛ 1.6 hPa (rms) 정도입니다.
- 차단 주기를 길게 하면 24시간 z500은 조금 좋아지지만 바람이 나빠집니다. 회전이 없는 중력파 모드를 쓰기 때문에, 주기가 길면
  Rossby 진동수와 겹쳐 ġ = 0이 느린 변화까지 지워버립니다(그리고 반복도 덜 수렴합니다). 그래서 12시간을 기본값으로 했습니다.
- **Helmholtz형(`method="helmholtz"`)**: 날카로운 차단 대신 w(ω) = ω²/(ω² + ω_c²)를 쓰면

      w/c² ↔ (I − H_m⁻¹)/c_m²,     w/(μc²) ↔ γ² H_m⁻¹,     H_m = I − γ²c_m²Δ,  γ = 1/ω_c

  이므로 고유모드도 Δ⁻¹도 필요 없고, IMEX 암시 단계와 같은 Helmholtz 풀이만 있으면 됩니다. 2.8125°(mesh level 5)에서
  sparse LU를 쓰는 경우에도 그대로 동작합니다(core가 `helmholtz_vmodes`를 제공하면 그것을 씁니다). 기본 차단은 6시간이고,
  성능은 날카로운 12시간 차단과 같습니다(위 표). 밀집 고유모드가 있으면 `"auto"`가 날카로운 차단을, 없으면 Helmholtz형을 고릅니다.
- 테스트 `tests/test_initialization.py`: (δ, g) 쌍이 선형 연산자의 정확한 고유모드인지, 반복이 수렴하고 느린 장을 건드리지 않는지,
  지형 위 정지 상태가 고정점인지, N₁ 감소, Helmholtz 항등식과 고유모드 없는 변형의 균형 효과.

### 9.3 다양체 위 확률미분의 해석 (Émery)

- 상태는 꼭짓점 값(이산 0-형식)들의 벡터공간에 있고 Σ가 상태에 의존하지 않으므로, Itô 적분과 Stratonovich 적분이 같습니다.
  connection이 필요 없습니다(Émery 6–7장: 다양체 값 과정의 Itô 적분은 connection, 곧 Schwartz morphism이 있어야 정의되고,
  Stratonovich는 내재적).
- 점 값 과정(`geometric_sde.py`)은 Levi-Civita connection의 Exp를 쓰므로 그 connection에 대한 Itô SDE의 근사입니다. 생성자가
  ½Δ인 과정이 Riemannian Brownian motion(5.16–5.18)이므로 Laplace–Beltrami 고유모드로 만든 Q-Wiener 잡음과 맞물립니다.
- 상태 의존 잡음(SPPT형 Σ(S))으로 바꾸면 두 해석 사이에 표류 보정 ½Σ_i(∂Σ_i)Σ_i가 필요합니다. 이 내용은 `forcing.py` 주석에 남겼습니다.

### 9.4 sub-Riemannian(저타원형) 잡음 (Baudoin vol. I, Thalmaier vol. II)

- `StochasticForcing(..., fields=("zeta",))` 또는 `RiemannianGCM(stochastic=True, noise_fields=("zeta",))`: 잡음을 상태공간의
  부분다발(회전 바람)에만 넣습니다(SKEB 구조). 확산은 퇴화 dS = A₀dt + Σ A_i∘dW^i이지만, Hörmander 조건, 곧 [A₀, A_i],
  [A₀,[A₀, A_i]], …이 전체를 생성하면 분포는 매끄러운 밀도를 가집니다(Thalmaier: stochastic flows and hypoellipticity).
- 우리 core에서 괄호의 사슬은 ζ → (Coriolis, D(f, ψ)) → δ → (중력파 항) → T, 지표면입니다. k번째 괄호로 닿는 변수의 분산은
  짧은 시간에 t^(2k+1)로 자랍니다(Kolmogorov 척도). 측정값(1 h → 2 h 기울기)은 ζ 0.92, δ 3.05, T 5.24, Φ_b 4.9로
  이론값 1, 3, 5, 5와 맞습니다(`tests/test_hypoelliptic.py`).
- 물리적 의미: 잡음을 운동량에만 넣어도 앙상블은 모든 변수에서 퇴화하지 않습니다. 그러면서 T와 pₛ를 직접 흔들지 않으므로
  정역학·질량 균형이 덜 깨집니다.
- σ면(잎) 위에서만 작용하는 수평 점성은 Riemannian foliation의 수평 Laplacian, 곧 sub-Laplacian 구조입니다(Baudoin).
  연직 혼합은 이류와 학습 물리가 맡습니다.
- 진폭 학습(CRPS)은 아직 하지 않았습니다.

### 9.5 결과: 하이브리드 v2 (σ core + 느린 다양체 초기화)

학습은 v1과 같은 조건입니다(2015–2017, CPU 1200 iter, batch 8). 547 iter에서 데이터 로더가 메모리 부족으로 죽어,
500 iter 체크포인트에서 남은 700 iter를 이어서 학습했습니다(코사인 학습률을 6.2e-4부터 다시 시작). ERA5 2018, 초기장 48개:

| | 6 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|
| z500 hybrid v1 → **v2** | 97.7 → **75.8** | 240 → **227** | 421 → **393** | 621 → **569** |
| z850 hybrid v1 → **v2** | 95.0 → **67.4** | 215 → **189** | 344 → **318** | 483 → **443** |
| t850 hybrid v1 → **v2** (K) | 0.81 → **0.77** | 1.60 → **1.56** | 2.42 → **2.29** | 3.14 → **2.93** |
| u850 hybrid v1 → **v2** (m/s) | 1.49 → **1.38** | 2.86 → **2.59** | 4.11 → **3.59** | 5.23 → **4.41** |
| v500 hybrid v1 → **v2** (m/s) | 2.11 → **2.07** | 3.93 → **3.68** | 5.55 → **4.97** | 7.11 → **6.22** |
| q700 hybrid v1 → **v2** (g/kg) | 0.38 → **0.37** | 0.77 → **0.76** | 1.09 → **1.06** | 1.35 → **1.30** |
| sp persistence → **v2** (Pa) | 230 → **85** | 542 → **240** | 734 → **403** | 819 → **556** |

모든 변수, 모든 예보 시간에서 v1보다 낫습니다. z500 72시간 569는 WeatherBench의 T42 물리모델(489)에는 아직 못 미칩니다.

초기화만의 효과(순수 core, 같은 48개 초기장):

| z500 | 6 h | 24 h | 48 h | 72 h |
|---|---|---|---|---|
| 등압 core → +초기화 | 183 → 137 | 361 → 345 | 560 → 577 | 710 → 746 |
| σ core → +초기화 | 209 → 139 | 368 → 328 | 539 → 535 | 654 → 672 |

- 6–24시간에서 크게 좋아집니다. 순수 core의 48–72시간이 조금 나빠지는 것은 6시간마다(매 step) 다시 초기화하면서 느린
  발산 성분까지 조금씩 깎기 때문입니다. 순수 core만 길게 돌릴 때는 t=0에서 한 번만 초기화하면 됩니다(`model.balance`를 직접 호출).
  하이브리드에서는 학습 물리가 이것을 보정하므로 모든 시간에서 이득입니다.
- 하이브리드 v2는 σ와 초기화를 함께 바꾼 것이라 둘의 몫을 정확히 나눌 수는 없습니다. 순수 core 결과로 보면 σ는 48–72시간에, 초기화는
  6–24시간에 기여합니다.
- 체크포인트 `docs/results/hybrid_v2_sigma_nnmi_checkpoint.pt`, 점수 `docs/results/eval_2018_v1_v2.json`.

## 10. v3: 일 단위(KAI 방식) 학습과 10일 예측, dinosaur 비교

### 10.1 일평균 자료

KAI-Alpha의 ERA5는 하루 단위입니다. 00/06/12/18 UTC 네 시각의 평균이 하루 값이고, 한 스텝 x_t → x_{t+1}이 하루입니다.
같은 정의로 6시간 자료를 평균해 `data/era5_5p625_daily`를 만들었습니다(`python -m ncore.data.daily_mean`).
`meta.json`의 `step_hours: 24`를 데이터 로더가 읽고, 모델 한 스텝이 24시간이 됩니다. 일사량 특징도 같은 네 시각의
cos(천정각)을 평균합니다. KAI 플러그인은 `max_substep_h`(기본 1 h)로 substep 수를 정하므로 dt = 24 h에서 자동으로 24 substep이 됩니다.

### 10.2 10일 적분에서 드러난 문제: 연직 차분의 불안정 모드

v2 σ core를 10일 돌리면 3.5일째 발산했습니다(등압 core는 7일째). 원인은 수평 이산화가 아니라 **연직 차분**이었습니다.

- 정지 기둥 하나의 선형 중력파 연산자 G_v(δ̈ = Δ(G_v δ))는 정적으로 안정한 기둥이면 고윳값이 모두 ≤ 0이어야 합니다.
- v2 방식(σ̇를 full level로 평균하고 중앙차분 ∂/∂σ)은 에너지 일관성이 없습니다. 평균 T_ref에서는 null 모드가 거의 0이었지만,
  실제 ERA5 기둥에 적용하면 **열대 기둥 등 70%(10 248개 중 7 145개)에서 양의 고윳값**이 생겼습니다. 성장률 √(λμ)은 모든
  수평 규모에서 0이 아니어서, 고파수 필터를 더해도 막을 수 없었습니다(확인함). 적도 250 hPa 발산장이 먼저 커졌습니다.
- dinosaur와 같은 **Simmons–Burridge(1981)/Durran §8.6** 방식으로 바꿨습니다. 층 경계 σ_{k±½}, 층 중심의 T, 내부 경계의
  σ̇_{k+½} = σ_{k+½}f_{L} − f_k, 같은 α 가중치로 만든 정역학과 ω/p, 그리고 경계 σ̇로 하는 중앙 연직 이류를 씁니다. 수평 연산자(J, D, Δ)는
  그대로입니다. 불안정 기둥은 3개로 줄었습니다. 이 3개는 실제로 지표층이 초단열인 기둥(dθ/dσ > 0)입니다.
- `SigmaPrimitiveEquations(vertical_scheme="sb81")`가 기본값입니다. v2 체크포인트 재현용으로 `"legacy"`를 남겼습니다(메타데이터에
  표시가 없는 σ 체크포인트는 legacy로 읽습니다). 테스트 `test_vertical_scheme_is_neutral_for_stable_columns`.

### 10.3 dinosaur 비교 실험 (`scripts/compare_dinosaur.py`)

수평 이산화(리만 다양체 DEC vs 구면조화 spectral)의 차이만 보도록 나머지는 맞췄습니다.

- 같은 13개 σ층(`DEFAULT_BOUNDARIES`), 같은 연직 보간(ln p 선형, 지하 감률 외삽), 가온위 포함, 같은 초기장(2018 일평균 48개), 같은 점수 방식
  (x̂ = x₀ + R[dec(S_k) − dec(S₀)], 위도 가중 RMSE).
- dinosaur 쪽은 자기 표준 설정을 씁니다. Gaussian 격자 T21(64×32)·T42(128×64), IMEX SIL3(T42 dt = 20분), ERA5 노트북의
  hyperdiffusion 필터(τ = 8.6 h·2.4^{−log₂(nlat/128)}), 6시간 digital filter initialization, T_ref = 250 K 등온.
- 자유도: 우리 mesh level 4는 정점 2 562개, T42는 구면조화 계수 1 849개, T21은 506개입니다.

### 10.4 결과: 순수 코어 대 dinosaur (2018, IC 48개, 일평균 상태, 1~10일)

`scripts/evaluate.py`(우리 코어, 지속, 기후값)와 `scripts/compare_dinosaur.py`(dinosaur)는 같은 IC 48개와 같은 위도 가중 RMSE를 씁니다.
기후값은 2015~2017년 일 기후값(±15일 평활)입니다. 결과 JSON: `docs/results/eval_2018_daily_10day.json`,
`docs/results/dinosaur_T42_2018.json`, `docs/results/dinosaur_T21_2018.json`.

z500 (m²/s²)

| 모델 | 1일 | 2일 | 3일 | 4일 | 5일 | 7일 | 10일 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 순수 리만 코어 (σ, sb81, NNMI) | 250 | 435 | 565 | **669** | **758** | **883** | **991** |
| dinosaur T42 (DFI) | **213** | **385** | **552** | 735 | 891 | 1149 | 1375 |
| dinosaur T21 (DFI) | 321 | 497 | 654 | 807 | 939 | 1120 | 1295 |
| 지속 | 492 | 744 | 861 | 922 | 958 | 1000 | 1051 |
| 기후값 | 794 | 793 | 789 | 789 | 788 | 793 | 791 |

t850 (K) / u850 (m/s) / v500 (m/s) / 지면기압 (Pa), 1·3·5·10일

| 모델 | t850 | u850 | v500 | sp |
|---|---|---|---|---|
| 순수 리만 코어 | **1.60** / **3.25** / **4.11** / **4.82** | 3.02 / **5.20** / **6.36** / **7.12** | 3.76 / 6.13 / **7.16** / **7.82** | **286** / **628** / **818** / **1019** |
| dinosaur T42 | 1.78 / 3.51 / 4.58 / 5.54 | **2.96** / 6.02 / 8.04 / 10.2 | **2.46** / **5.39** / 7.84 / 9.71 | 296 / 731 / 1093 / 1630 |
| dinosaur T21 | 1.95 / 3.91 / 5.01 / 6.02 | 3.36 / 6.30 / 8.22 / 9.75 | 3.39 / 6.27 / 8.39 / 9.71 | 423 / 847 / 1153 / 1538 |

읽는 법:

- 같은 물리(단열, 지형 포함 σ 원시방정식)와 같은 연직 구조에서, 다양체 이산화(정점 2 562개)는 해상도가 비슷한 T21보다 모든 선행에서
  낫고, 더 촘촘한 T42와는 1~3일 z500·v500에서 지고 t850·지면기압에서는 1일부터 이깁니다.
- 4일 이후 우리 코어가 T42보다 오차가 작은 데에는 두 몫이 섞여 있습니다. 하나는 Simmons–Burridge 연직 차분과 NNMI로 잡은
  균형이고, 다른 하나는 mesh 4가 T42보다 작은 규모를 덜 가지고 있어 RMSE의 이중 벌점을 덜 받는 몫입니다. 둘을 나누려면
  ACC나 스펙트럼 비교가 필요합니다(다음 일).
- 1일 v500 차이(3.76 대 2.46)가 가장 큽니다. 격자 → mesh → 격자 증분 변환의 평활과 해상도 차이가 원인 후보이고,
  mesh 5(정점 10 242개)에서 다시 볼 일입니다.
- NNMI는 1일 z500을 288 → 250으로 줄이고 그 뒤로는 차이가 거의 없습니다(초기 충격만 없앰).

### 10.5 일 단위 하이브리드와 긴 rollout의 수증기 폭주

하이브리드(코어 + 학습된 물리)는 v2 체크포인트(6시간)에서 시작해 일평균 자료로 600 iteration 미세조정했습니다
(`train_hybrid.py --data data/era5_5p625_daily --substeps 16 --vertical sigma --initialization nnmi`, batch 4, 1일 rollout).
1~8일은 모든 모델 중 가장 좋습니다(z500 158 / 295 / 416 / 536 / 644 / 739 / 809 / 863, 1~8일). 그러나 IC 48개 중 7개가 9~10일에 NaN이 됐습니다.

원인은 학습된 물리가 열대 상층(150~300 hPa)을 계속 가습하는 것이었습니다. 정규화된 입력으로 보면 q가 하루 1~2σ씩 커져
8일째 ERA5 최댓값의 10~15배가 되고, 그 입력에서 물리망의 온도·발산 경향이 커져 터집니다. 단계별 대책과 결과:

| 대책 | 1일 z500 | 10일 실패 IC |
|---|---:|---:|
| 없음 | 158 | 7 (9~10일) |
| 포화 조절: q > q_sat(T, p)인 수증기를 응결시키고 잠열로 가열 (c_pT + Lq 보존, `ncore/dynamics/moisture.py`) | 158 | 4 (10일) |
| + 성층권 상한: q ≤ 학습 연도의 층별 최댓값 (cold trap 대용) | 158 | 12절 참고 (IC 52는 여전히 10일 실패, 이번엔 100 hPa 발산이 커짐) |
| + 물리망 입력 ±8σ 제한 | 209 | 0 |
| + 물리망 입력 ±12σ 제한 | 195 | 0 |
| + 물리망 입력을 학습 범위(+25%)로 제한 | 바뀌지 않음 (IC 8개 비교) | 실패 IC 4개 모두 그대로 (범위가 ±80~110σ로 넓어 막지 못함) |

입력 제한은 실패를 없애지만 1일부터 성능을 크게 깎습니다(일부 입력은 원래 12σ를 넘음). 그래서 기본 하이브리드는
포화 조절 + 성층권 상한(`RiemannianGCM(saturation_adjustment=True, q_max=...)`)으로 두고, 남은 10일째 실패는 아래 12절의
Kalman graph 실험에서 기후값으로 대체해 개수를 보고합니다. 근본 대책은 여러 날 rollout으로 학습하는 것입니다(GPU 필요).

## 11. 한계와 다음 단계

- v1(isobaric)은 하부 경계가 평평합니다. v2(σ)에서 지형을 넣었지만, σ 좌표 특유의 급경사 기압경도 오차는 여전히 남습니다. 다음: hybrid σ–p 좌표.
- (해결, 10.2절) σ 연직 차분을 dinosaur와 같은 에너지 일관형(Simmons–Burridge/Durran)으로 바꿨습니다. 등압 core(v1)는
  아직 예전 방식이고, 일평균 초기장에서 7일째 발산합니다(지표 부근 정적 불안정 기둥이 원인 후보).
- KAI 경로에서 지상 변수(t2m, msl 등)는 아직 persistence.
- 확률 진폭 Σ_θ 미학습(CRPS 학습 필요).
- 해상도 연결: downscaling 스레드의 2.8125° 출력은 mesh level 5(10242 정점, ~240 km)와 맞습니다. 이 경우 같은 코드에서 `mesh_level=5`만 바꾸면 됩니다.
- CPU에서만 학습했기 때문에 학습량이 작습니다. GPU에서 multi-step(2–4 step) 미세조정을 하면 개선 여지가 큽니다.

## 12. Kalman graph: 가능 세계들과 manifold dW로 만드는 필터 (1~3일 보강)

감자님 제안(2026-12-09): graph-tc-learning(브랜치 `claude/project-thread-p41pj5`)의 Kalman graph로 Kalman 보정을 더해
manifold의 dW가 예보에서 실제로 쓰이게 하는 필터 구조. 필터 코드는 그대로 옮겼습니다(`ncore/assimilation/kalman_graph.py`,
출처 commit a024d69: `NoiseKalman`, `innovation_nll`, 구면조화 V 단계 `WorldLevels`, `error_covariance`, `blue_weights`, `blend`).

### 12.1 구조

예보 중에는 관측이 없으므로, 필터가 동화하는 자료는 다른 세계들입니다(graph-tc와 같음). 세계 K = 4:

| 세계 | 내용 |
|---|---|
| hybrid | 일 단위 하이브리드 (포화 조절, 성층권 상한) |
| core | 순수 리만 σ 코어 + NNMI |
| dw | 확률 하이브리드 dS = [Dyn + Phys] dt + Σ dW의 멤버 M = 4개 평균. dW는 mesh 위 Q-Wiener(Laplace–Beltrami 고유모드, 상관 길이 1 500 km), 매 substep 뒤 Euler–Maruyama(Itô) |
| clim | 2015~2017 일 기후값 |

1. **혼합(blend).** 세계마다 따로 10일을 굴립니다. 맞춤 연도(2014, 하이브리드 학습에 쓰지 않은 해)에서 세계들의 오차 공분산
   P를 선행 × V 단계(T10 이하, T5 이하, T2 이하로 나눈 4 band) × 채널(66) 마다 재고, BLUE s = (P + rI)⁻¹1(음수 0, 합 1, ridge 0.05)로
   섞습니다. 규모마다 가중치가 달라서, 예를 들어 작은 규모에서 예측력이 끝난 세계는 그 band에서만 빠집니다.
2. **dW의 진폭 Σ.** Σ = a · tscale(물리 경향 규모)에서 a와 잡음이 들어가는 부분공간(ζ만 = 준타원형, 또는 전체)을 맞춤 연도의 1~3일에서
   가우스 우도 `member_nll`로 고릅니다: 참값이 멤버 하나처럼 보여야 하고, 이는 멤버 평균의 오차 분산 = 퍼짐 × (1 + 1/M)과 같습니다.
   필터의 Q(세계들의 모델 잡음) 중 코어 스스로 만드는 몫이 이 퍼짐입니다.
3. **cover(매일 message).** 매일 y = BLUE(세계들)를 만들고, hybrid·core·모든 dW 멤버가 x^k ← w^k + g(y − w^k)에서 다음 날을 시작합니다.
   다음 날 dW가 멤버들을 다시 퍼뜨립니다. 이것이 manifold dW + Kalman 분석 단계의 앙상블 필터 구조입니다. g는 맞춤 연도에서
   고르고(0이면 혼합), 가중치는 맞춤 연도의 cover 실행에서 다시 잽니다.

실행: `python -I scripts/kalman_graph_experiment.py --data data/era5_5p625_daily --checkpoint <daily hybrid> --fit-year 2014 --test-year 2018`
(단계마다 결과를 `--out`에 저장해서 중단되면 이어서 돕니다).

### 12.2 결과

(실행 중)

