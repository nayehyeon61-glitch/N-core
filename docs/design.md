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

(학습 후 추가)

## 9. 한계와 다음 단계

- v1(isobaric)은 하부 경계가 평평합니다. v2(σ)에서 지형을 넣었지만, σ 좌표 특유의 급경사 기압경도 오차는 여전히 남습니다. 다음: hybrid σ–p 좌표.
- σ 연직 차분은 dinosaur의 에너지 보존형(Simmons–Burridge)이 아니라 단순 중앙차분입니다.
- KAI 경로에서 지상 변수(t2m, msl 등)는 아직 persistence.
- 확률 진폭 Σ_θ 미학습(CRPS 학습 필요).
- 해상도 연결: downscaling 스레드의 2.8125° 출력은 mesh level 5(10242 정점, ~240 km)와 맞습니다. 이 경우 같은 코드에서 `mesh_level=5`만 바꾸면 됩니다.
- CPU에서만 학습했기 때문에 학습량이 작습니다. GPU에서 multi-step(2–4 step) 미세조정을 하면 개선 여지가 큽니다.
