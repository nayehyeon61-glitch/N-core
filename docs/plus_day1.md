# 96 GB GPU 첫날 실험: 실행 순서와 명령어 (2026-12-21)

요청(12-20 23:36 KST): NeuralGCM 체크포인트로 강화학습 → LLM → PINN 순서로, 96 GB GPU에서 돌릴 + 버전의 명령어.

## 0. 먼저 알아 둘 것

- **NeuralGCM 환경(`ncore/discovery/ngcm_reward.py`)은 실제 체크포인트로 돌려 본 적이 없다.** 작성한 컨테이너에서는
  체크포인트 파일을 여는 일이 안전 규칙에 막혔다. 시험한 것은 (1) 식을 학습된 물리에 바꿔 끼우는 규칙(대역 모형으로,
  `tests/test_ngcm_wrapper.py`), (2) 체크포인트의 설정문에서 물리 모듈의 자리를 찾는 것(설정문만 읽음)뿐이다. 그래서
  아래 2번 명령이 첫 실행이고, 그 출력이 나와야 3번으로 간다. 오류가 나면 `runs/day1/ngcm_check.log`를 보내 주면 된다.
- **강화학습만 먼저 돌릴 수는 없다.** 강화는 Edit Flow가 쓴 식에 보상을 주는 일이라, 먼저 LLM 미세 조정과 Edit Flow의
  지도 학습(1단계)이 있어야 한다. 그래서 순서는 NeuralGCM 확인 → 1단계(LLM, Edit Flow) → NeuralGCM 보상으로 강화하는
  탐색 → 코어와 적분 PINN이다.
- **첫날은 지금 메시(단계 4, 5.625°)에서 돈다.** 1.5° · 단계 5 코어는 닫힘(Π, 전달, 적분 PINN)을 처음부터 다시 맞춰야
  하고(`run_plus_gpu.sh`의 단계 P), 그 사슬은 실행한 적이 없으며 CPU로 며칠이 걸린다. GPU가 필요한 부분(4B LLM, 큰
  Edit Flow, NeuralGCM)은 메시와 무관하므로 첫날에 결과가 나온다. 1.5° 쪽은 6번 명령으로 CPU에서 나란히 돌린다.
- **N-core 코어, Π, Itô 교환, LLM 식, 적분 PINN도 이제 GPU에서 돈다**(12-21 01:00 KST, design.md §64,
  `NCORE_DEVICE=cuda`가 두 스크립트의 기본값). 이 컨테이너에는 GPU가 없어서 실제 GPU로는 돌려 보지 못했다. 대신
  (가) CPU 결과가 수정 전 코드와 비트 단위로 같고(기준 세계와 780대 앙상블 세계의 구성원 4개까지), (나) 장치 섞임
  검사기(`ncore/devcheck.py`)로 예보, 앙상블, 식을 아는 적분 PINN 학습, Π 다시 맞추기 사슬을 작게 돌려 고쳤다. 그래서
  2번 명령의 첫 단계가 같은 세계를 CPU와 GPU로 하루씩 돌려 비교한다(`scripts/gpu_check.py`). 판정이 OK가 아니면 그
  뒤 단계의 N-core는 CPU로 돌아가고(LLM, Edit Flow, JAX는 GPU 그대로), `runs/day1/gpu_check_*.log`를 보내 주면 된다.
  Π 회귀(`pi_field_fit.py fit`)만은 일부러 CPU에 둔다.

## 1. 준비

```bash
git clone https://github.com/nayehyeon61-glitch/n-core && cd n-core
git checkout claude/project-thread-nzorxw
pip install -e ".[test,forecast]" scipy sympy transformers peft accelerate
pip install -U "jax[cuda12]" neuralgcm gcsfs zarr        # NeuralGCM과 Dinosaur, ERA5 공개 저장소 읽기
```

적분 PINN 표(단계 4)는 저장소의 `assets/ncore-ipinn/`에 들어 있다.

## 2. 자료, 그리고 NeuralGCM 확인 (처음 만나는 코드)

```bash
STAGES="D" bash scripts/discovery/run_day1_gpu.sh     # ERA5 5.625° 일평균 2015–2018, 지형 자료
STAGES="N" bash scripts/discovery/run_day1_gpu.sh     # 체크포인트(45 MB) 받기 + 확인, 기록: runs/day1/ngcm_check.log
```

확인이 하는 일: 2.8° 확률 모형을 식 없이 하루 돌리고, 항 넷(q·ω/p, T·ω/p, 완화, Exp(T))을 하나씩 끼워 보상을 내고, 셋을
한 앙상블로 3일, 첫 항을 10일 돌린다. 볼 것은 셋이다.

1. `neuralgcm reward: …, base error […]`가 나오고 세 값이 1보다 작은가(식 없는 모형이 기후값을 이기는가).
2. 항마다 보상 숫자가 나오는가(−1은 발산). 값의 크기는 아직 기준이 없다.
3. 항 하나에 걸린 초. 탐색은 회전마다 항 4개를 이렇게 돌리므로, 이 숫자로 3번의 시간이 정해진다.

시작 상태는 ERA5 공개 저장소(ARCO, 0.25° 37층)에서 시작일마다 약 1 GB를 읽어 `runs/day1/ngcm_cache/`에 둔다.

## 3. LLM + Edit Flow + NeuralGCM 보상의 강화 탐색

```bash
STAGES="L" bash scripts/discovery/run_day1_gpu.sh
```

Qwen3-4B(LoRA 랭크 64, 과제 4,000개)와 큰 Edit Flow(25.6 M)를 학습하고, 탐색을 돌린다. 방법은 LLM, LLM+EF, EF와 그
강화판(-RL), 무작위 대조다. 강화판은 회전마다 상위 4개 식을 N-core(하루)와 NeuralGCM에 넣는다. NeuralGCM에서는 넷을
구성원마다 식 하나인 한 앙상블로 3일 돌리고(식의 분포), 가장 좋은 하나를 30일 돌린다(장기 안정성). 결과는
`runs/day1/discovery/exp2_q4b_res/`(log.txt, candidates.jsonl, summary.json)에 있다.

- NeuralGCM을 빼려면: `ENV_ARGS="--env ncore" STAGES="L" bash …`
- 학습된 물리 위에 식을 그냥 더하려면(이중 계산을 그대로 두는 대조): `ENV_ARGS`에 `--ngcm-mode add`를 넣는다.

## 4. 코어와 적분 PINN (식이 든 코어에서)

```bash
STAGES="E" bash scripts/discovery/run_day1_gpu.sh
```

탐색이 낸 항들을 이중 20면체 코어에 넣어 고르고, 식의 적분 구조(1.5단계), 식이 든 코어에서의 적분 PINN, 2017 · 2018년
예보, 잡음 구조, 780대 조건 앙상블까지 간다(`run_full_gpu.sh`의 4–10단계). 2번의 GPU 확인이 OK이면 이 부분도 GPU다.

## 5. 한 번에

```bash
bash scripts/discovery/run_day1_gpu.sh                # N D L E 순서 그대로. 2번의 확인을 눈으로 본 뒤를 권한다
```

## 6. 나란히: 1.5° · 단계 5 코어의 자료와 닫힘 (GPU, 처음 돌리는 사슬)

```bash
STAGES="D P" bash scripts/discovery/run_plus_gpu.sh
# 닫힘이 끝난 뒤, 같은 체크포인트로 + 버전의 LLM · 탐색 · 코어:
NGCM_CHECKPOINT=models/neuralgcm/stochastic_evap_2_8_deg.pkl STAGES="L E" bash scripts/discovery/run_plus_gpu.sh
```

단계 5는 하루 64걸음이 기본이다(32는 하루 안에 발산). 격자 → 메시 차수 63은 만들어 본 적이 없고 주 메모리를 많이 쓴다.
모자라면 `NCORE_REMAP_NMAX=30`을 앞에 붙인다.
단계 5 세계는 CPU에서 지어진 뒤(numpy · scipy 연산자; 주 메모리 약 11 GB) GPU로 옮겨진다. 6번은 2번의 GPU 확인이
OK인 뒤에 시작하고, 아니면 `NCORE_DEVICE=cpu`를 앞에 붙인다. 첫날 스크립트와 같은 GPU를 나눠 쓰지만 단계 5 코어는
몇 GB라 96 GB 안에 들어간다(4B LLM의 LoRA 학습이 가장 크다).

## 식이 NeuralGCM에 들어가는 방식

학습된 물리가 온도 경향 T_nn을 코어에 넘기는 자리에서, 식의 몸통 b(모형의 상태에서 계산)에 대해 층마다

    T = T_nn − a·b + c·b,   a = ⟨T_nn, b⟩ / ⟨b, b⟩

로 바꾼다. a는 학습된 물리가 이미 b 방향으로 갖고 있는 몫, c는 식의 계수(N-core 잔차에 맞춘 값)다. 학습된 물리와 같은
계수의 식은 모형을 그대로 두고, 학습된 물리에 없는 방향의 식은 그냥 더해진다. b는 층 평균을 빼고(N-core의 규칙) 모형
격자가 담는 부분만 쓴다.

**약점으로 적어 둘 것.** (1) 이 보상은 "식이 NeuralGCM의 물리를 대신했을 때 예보가 나빠지지 않는가"를 재므로, 학습된
물리가 이미 잘하는 항은 0 근처를 받고, 좋은 보상은 식이 학습된 물리보다 나을 때만 나온다. (2) 진실은 일평균 ERA5이고
모형의 출력은 12 UTC의 순간값이다(식이 있는 쪽과 없는 쪽에 같은 차이). (3) 구성원의 차이는 모형의 난수에서 오므로
성장률 지킴이는 "작은 차이의 성장"이 아니라 확률 물리가 만든 차이의 성장을 잰다. (4) 해수면 온도와 해빙은 시작일 값으로
고정한다(30일 적분까지).
