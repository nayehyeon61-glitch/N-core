# 세 층 구조(w16/w17)의 + 버전: 1.5°, GPU 한 장(96 GB)에서 학습하기 (2026-12-28)

요청(12-28 11:00 KST): "마지막으로 이것도 gpu 96G에서 1.5도로 학습할 수 있는 + version". 여기서 "이것"은 이 스레드의 구조,
곧 **1차 패널(확률) → 2차 패널(위상 조작판) → 조작자(flow matching)** 와 그 아래의 이중 이십면체 코어, 소멸 항이다.
설계와 잰 숫자는 [design.md](design.md) §65.75에 있다.

## 0. 먼저 알아 둘 것

- **GPU에서는 아직 한 번도 돌려 보지 못했다.** 쓴 기계에는 GPU가 없다. CPU에서는 자료 받기부터 판정까지 열두 단계를 실제
  날짜로, 아주 작은 망(0.2 M)과 거친 코어로 끝까지 돌렸다. GPU에서만 드러나는 실수(다른 장치의 텐서, 절반 정밀도의 자료형)는
  검사기와 절반 정밀도 시험으로 찾아 고쳤다. 그래도 **첫 명령은 꼭 `check`** 로 하고, 멈추면 그 기록을 보내 주면 된다.
- **학습은 처음부터다.** 5.625°에서 배운 w16의 망은 격자가 달라 쓸 수 없다. 가져온 것은 쌍의 결합 법칙과 하루의 이동
  법칙(`assets/plus_topology/pairs.npz`)뿐이다.
- **배움은 작은 자료로만 확인했다.** 2014, 2015년 1월의 열엿새씩을 0.2 M짜리 망에 가르치고 본 적 없는 2017년 1월로 보니 세 층이 모두
  나아졌다. 코어와 소멸이 놓친 것의 제곱이 z500에서 6 %, 지상 기압에서 17 % 줄었고, 조작자는 조작판을 알려 주었을 때 더 잘 맞았다.
  진짜 크기에서 얼마나 배우는지는 GPU에서만 알 수 있다.
- 점수가 w16보다 얼마나 나을지는 모른다. 아래 6번에 견줄 숫자를 적어 두었다.

## 1. 준비

리눅스, 파이썬 3.11 이상, NVIDIA 드라이버 580 이상(지금 PyTorch의 리눅스판이 CUDA 13으로 지어졌다)을 기준으로 한다.

**한 번에 다 하기.** `ROOT`만 그 기계의 NVMe로 바꾸어 통째로 붙여 넣는다. 받기, 설치, 시험, 확인(2번), 본 실행(3번)을 차례로 하고, 하나라도
어긋나면 거기서 멈춘다. 끊기면 같은 명령을 다시 준다. 끝낸 곳부터 이어지고, 한 번 `OK`가 난 확인은 다시 하지 않는다.

```bash
export ROOT=/data/plus_1p5; cd ~ \
&& { [ -d n-core-1p5 ] || git clone -b claude/project-thread-nmvuxp https://github.com/nayehyeon61-glitch/n-core.git n-core-1p5; } \
&& cd n-core-1p5 && git pull \
&& python3 -m venv .venv && source .venv/bin/activate \
&& pip install torch && pip install -e ".[test]" scipy \
&& python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))" \
&& python -m pytest tests/test_plus_*.py \
&& { nohup bash scripts/run_plus_topology.sh >> plus.out 2>&1 & } \
&& tail -F plus.out
```

**나누어 하기.**

```bash
git clone -b claude/project-thread-nmvuxp https://github.com/nayehyeon61-glitch/n-core.git
cd n-core
python3 -m venv .venv && source .venv/bin/activate
pip install torch
pip install -e ".[test]" scipy

python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
python -m pytest tests/test_plus_*.py     # 몇 분. 모두 통과해야 한다

export ROOT=/data/plus_1p5                # 자료를 둘 곳: 그 기계 안의 NVMe
mkdir -p "$ROOT" && df -h "$ROOT"         # 빈자리 360 GB 이상
```

- **디스크**: 한 해에 약 9 GB, 1979–2019년이면 약 360 GB. 배움 한 건마다 12 MB를 읽으므로 **그 기계 안의 NVMe**여야 한다
  (네트워크 볼륨이면 GPU가 자료를 기다린다). 새 터미널을 열면 `source .venv/bin/activate`와 `export ROOT=…`를 다시 준다.
- **메모리**: 64 GB 이상을 권한다. CPU 코어는 16개쯤이면 자료 읽기와 2차 패널의 조합 풀기(CPU에서 돈다)에 넉넉하다.
- 자료는 WeatherBench 2의 공개 ERA5(1.5°, 6시간, 13층)이고 계정이 필요 없다. 받는 양은 약 340 GB다.

## 2. 먼저 확인 (10–30분으로 어림)

```bash
STAGES="check" bash scripts/run_plus_topology.sh
```

2015년 1월 엿새(0.4 GB)로 다섯 가지를 본다. 기록은 `runs/plus_topology/m/logs/check.log`.

1. 코어의 여섯 시간이 CPU와 GPU에서 같은가. 다르면 `NOT OK`를 찍고 멈춘다.
2. 아주 작은 망으로 열한 단계가 끝까지 이어지는가. 단계마다 `the chain holds`가 나온다.
3. 진짜 크기의 망이 한 걸음에 몇 초, 몇 GB인가.
4. 디스크가 그 속도를 따라가는가. `the panel reads … MB a second; the disk … gives …`에서 뒤의 수가 앞의 수보다 커야 한다.
5. 그래서 단계마다 몇 시간인가. 마지막 줄이 `OK: with two bases about … h of GPU`다.

`GB`가 카드보다 크면 `MORE="--save-memory"`나 `BATCH=8`로 다시 본다.

## 3. 본 실행

```bash
STAGES="data climate core annihilate pairs panel gauge word operator tune verdict" \
  nohup bash scripts/run_plus_topology.sh > plus.out 2>&1 &
tail -f plus.out                                     # Ctrl-C로 나가도 학습은 계속된다
```

며칠 걸릴 수 있어 `nohup`으로 돌린다. 한 `RUN`에는 한 번에 하나만 돌고, 두 번째 것은 스스로 물러난다.

**끊기면 같은 명령을 다시 주면 된다.** 자료와 코어의 하루는 끝낸 곳부터, 학습은 마지막 15분 안의 저장점부터 같은 순서로
이어진다. 나누어 돌리려면 `STAGES="data climate core annihilate pairs"`, 그다음 `STAGES="panel gauge word operator"`,
마지막에 `STAGES="tune verdict"`로 준다.

| 단계 | 하는 일 | 어디서 | 크기의 어림 |
|---|---|---|---|
| data | ERA5 1.5° 받기 | 네트워크 | 340 GB, 회선에 달림 |
| climate | 계절의 평년값 | GPU | 짧다 |
| core | 모든 분석에서 코어의 하루: 코어가 놓치는 것 | GPU | 상태 6만 개, check가 잼 |
| annihilate | 치우침과 규모별 소멸을 닫힌 식으로 | GPU | 짧다 |
| pairs | 모든 상태의 고기압·저기압 쌍(위상) | GPU, CPU | 짧다 |
| panel | 1차 패널의 바탕 망 두 개 (각 1억 4,500만 개) | GPU | 망마다 배움 100만 건 |
| gauge | σ를 안 본 해에 맞추기, 생성이 출발할 잡음의 공분산 | GPU | 짧다 |
| word | 2차 패널: 하루 안의 네 때, 칸마다 쌍이 있을 확률 | GPU | 배움 30만 건 |
| operator | 조작자(flow matching): 1차 패널과 조작판을 보고 생성 | GPU | 배움 100만 건 |
| tune | 생성의 양과 하루마다의 치우침을 2017년 예보에서 | GPU, CPU | 앙상블 6벌 |
| verdict | 2018, 2019년의 앙상블을 채점 | GPU, CPU | 48날짜 × 8멤버 × 10일 × 2해 |

**시간**은 check가 재는 값을 믿어야 한다. 연산 수로만 어림하면 panel 두 개, word, operator의 학습은 모두 약 1.1 × 10¹⁹번이고,
카드가 이 망에서 초당 100조(10¹⁴) 번을 실제로 해내면 31시간, 200조 번이면 16시간이다. 여기에 core 단계가 더해진다.

## 4. 크기 바꾸기

```bash
SIZE=l MORE="--save-memory" bash scripts/run_plus_topology.sh    # 망 3억 6,600만 개, 연산은 약 2.4배
TRAIN=1999-2016 bash scripts/run_plus_topology.sh                # 자료 21해, 디스크 약 185 GB
MORE="--compile" bash scripts/run_plus_topology.sh               # 망을 컴파일. 대개 빨라진다. 오류가 나면 빼면 된다
LEVEL=6 ROOT=data/plus_1p5_l6 bash scripts/run_plus_topology.sh  # 코어를 120 km로. 코어의 시간은 8배, 첫날 오차는 약 7 % 작다
STAGES="panel" BASES="c" bash scripts/run_plus_topology.sh       # 셋째 바탕 망. 뒤이어 temper.pt와 seeds.pt를 지우고 gauge부터 다시
```

**GPU 메모리**(절반 정밀도, 이 기계에서 셈한 값이고 check가 실제로 잰다): 배움 한 건에 s 1.4 GB, m 3.5 GB, l 6.5 GB이고, 망과 그
기울기에 s 0.6, m 2.7, l 6.8 GB가 더 든다. 기본값(m, 16건씩)은 60 GB쯤이다. l은 16건이면 카드를 넘으니 `--save-memory`가 필요하다.

`RUN=…`으로 결과 자리를 따로 주면 여러 벌을 견줄 수 있다. 코어가 만든 자료(`ROOT`)는 단계(LEVEL)가 같으면 함께 쓴다.

## 5. 보면서 판단할 것

1. **core**: 해마다 `z500 rmse`가 나온다. 여기서 잰 1월의 세 날은 136 m²/s²(단계 5)였고 아무것도 안 하면 620이다.
2. **panel**: `left of the unseen year`는 안 본 2017년에서 코어가 놓친 것의 제곱 가운데 남은 몫이다. 1에서 시작해 내려가야 한다.
   내려가다 다시 오르면 배운 날을 외우기 시작한 것이다. 그래도 가장 낮았던 때의 망이 남으니 그대로 두면 되고, 절반도 못 가서
   오르면 `SAMPLES=5e5`로 줄이거나 작은 `SIZE=s`가 낫다.
3. **word**: `nats a cell in the unseen year`가 `without any knowledge`보다 작아야 조작판이 무엇을 아는 것이다.
4. **operator**: `with nature's board`가 `without`보다 작아야 위상 조작판이 생성에 실제로 쓰이는 것이다. **이 구조의 핵심 물음**이다.
   처음 값은 π/2 ≈ 1.57 안팎이다. 규모별 잡음의 법칙만으로 아는 답은 닫힌 식으로 들어 있기 때문이고, 거기서 내려간 만큼이 상태와
   조작판에서 배운 것이다.
5. **verdict**: `MORE="--ways core,closure,mean,noboard,full"`로 돌리면 층을 하나씩 켠 점수가 나온다. `noboard`와 `full`의 차이가
   예보에서 조작판이 주는 이득이다.
6. **verdict의 `pairs` 줄들**: 위상의 자다. 앞의 두 줄은 `noboard`와 `full`에, 나머지는 `full`에만 나온다.
   - `pairs CRPS`: 쌍의 자리와 깊이까지 함께 보는 점수이고 작을수록 좋다. `full`이 `noboard`보다 작아야 한다.
   - `deep ones over nature's`: 예보의 장에 깊은 쌍이 자연의 몇 배 있는가. 1이 자연이다. 같은 힘을 가진 무작위 잡음은 1.4배쯤인데,
     자연은 같은 힘을 더 적은 수의 깊은 쌍에 모으기 때문이다. 여기서 아주 작은 망으로 배운 조작자는 1.5배로, 아직 잡음을 거의
     그대로 그렸다. 제대로 배우면 1로 내려가야 한다.
   - `of the drawn, shown`과 `by another member`: 뽑힌 조작판의 깊은 쌍 가운데 제 장에 나타난 몫과, 같은 날 떠난 다른 멤버의 장에
     우연히 나타난 몫. 앞의 것이 뚜렷이 커야 조작자가 제 조작판을 따르는 것이다. 여기서는 .73 대 .72로 아직 거의 따르지 못했다.

   뽑힌 조작판은 1차 패널과 같은 것을 보고 정해지므로 새 소식을 가져오지는 않는다. 그래서 조작판의 이득은 rmse보다 이 자에서 먼저
   보일 것으로 짐작한다(아직 확인하지 못했다). 다 배운 뒤에도 조작판을 잘 따르지 않으면, 다시 배우지 않고 더 세게 따르게 하는 길이
   있다(classifier-free guidance). 배움의 15 %를 조작판 없이 한 것이 그 준비이다.

끝나거나 멈추면 이것만 보내 주면 된다(수 MB).

```bash
tar czf plus_topology_report.tgz runs/plus_topology/m/logs runs/plus_topology/m/*.json $(ls runs/plus_topology/m/{tune.pt,temper.pt,verdict_*.npz} 2>/dev/null)
```

## 6. 견줄 점수

- **w16과 같은 자**: verdict의 `z500 daily means, 5.625°` 줄. w16의 2017–2019년 평균은 1, 5, 10일에 46, 379, 680 m²/s²다.
  첫 며칠은 그 아래의 `rmse ∞` 줄과 견준다. w16의 네 멤버는 첫날의 잡음을 더하면 0이 되게 뽑았지만 여기의 멤버는 서로 남이라, 여덟
  멤버의 평균에 잡음이 조금 남는다(폭이 오차와 같으면 첫날 오차가 6 % 크게 나온다). `rmse ∞`는 그 몫을 뺀, 멤버가 끝없이 많을 때의 값이다.
  열흘째쯤에는 w16도 멤버를 넷에서 여덟로만 늘려도 4 % 줄었으니, 그때의 작은 차이는 실력이 아닐 수 있다.
- **1.5° 순간값의 24시간 z500 rmse(2020년)**: IFS HRES 42.3, GraphCast 39.8, NeuralGCM 37.9, ArchesWeather-M 45.0, Keisler 66.9
  m²/s² ([ArchesWeather 논문](https://arxiv.org/abs/2412.12971)의 표). verdict의 `z500 rmse` 첫날과 견주되, 해가 다르고 이쪽은
  앙상블 평균이다. 한 번의 예보와 견주려면 `--ways mean`의 줄을 쓴다.
- 2020년은 이미 한 번 열었으니 고르는 데 쓰지 않는다. **2021, 2022년은 열지 않았다.** 마지막 시험으로 남겨 둔다.

## 7. w16에서 달라진 것

```
x(t) ─ 코어(단계 5, 하루 64걸음) ─ 치우침·소멸 ─▶ a
1차  코어가 놓친 것의 확률: 평균 m과 크기 σ           (바탕 망 둘)
2차  칸마다 쌍이 있을 확률 ─ 비용이 가장 작은 조합 ─▶ 다음 하루의 조작판 (12시간, 24시간)
조작자  잡음 ─ flow matching(x, m, σ, 조작판) ─▶ r
x(t + 24시간) = a + 단위 · (m + σ · r)
```

- 세 층이 모두 1.5°(120 × 240)에서 이어진다. w16의 망은 5.625°였다.
- **뽑힌 조작판이 조작자의 조건으로 들어간다.** w16에서는 조작판이 예보를 읽기만 했다. "1차 확률적 선택 후 이를 조건부로"
  (12-24 00:14)를 그대로 옮긴 것이다. 학습 때는 자연의 조작판을, 예보 때는 뽑힌 조작판을 본다.
- 코어에 칸 수 × 칸 수의 행렬이 없어서 단계 5(240 km)와 6(120 km)에서도 돈다.
- 소멸과 생성은 w16처럼 하루의 끝에 일어난다. w16에서 코어의 적분 안에 있던 Π 법칙(30차까지)은 없다. 그 몫은 닫힌 식의 소멸과
  1차 패널이 1.5°에서 새로 배운다.
- 1차 패널과 조작자의 짜임(결정론 평균 + 남은 것의 flow matching)과 학습량은
  [ArchesWeatherGen](https://arxiv.org/abs/2412.12971)을 따랐다. 다른 점은 물리 코어 위에서 남은 것만 배우는 것, 위상 조작판, 규모별
  공분산을 가진 잡음에서 출발하는 것이다.
