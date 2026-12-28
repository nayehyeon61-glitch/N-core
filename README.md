# N-core

리만 다양체 (S², g) 위에서 직접 푸는 대기 dynamic core와, 그 위에 학습 물리를 얹은 하이브리드 모델입니다.
spectral 변환 없이 **이산 외미분(DEC/FEEC) + Regge 메트릭 + Hodge star**로 primitive equation을 풉니다.
설계와 이론(dinosaur 분석, 다양체·de Rham, Evans PDE, Itô/SDE)은 [`docs/design.md`](docs/design.md)에 있습니다.

```
ncore/
  manifold/    mesh.py (이십면체 Regge 다양체) · operators.py (d, ∧, ⋆, Δ, Poisson) · remap.py (위경도 ⇄ mesh)
               complex.py (de Rham 복합체, Hodge Laplacian, Gauss 곡률)
  dynamics/    primitive.py — 기압면 primitive equation (ζ-δ 형식), IMEX SIL3, 중력파 암시 처리
               sigma.py — 지형 추종 σ 좌표 core (v2) · initialization.py — 느린 불변다양체 초기화
  stochastic/  Q-Wiener dW, geometric Euler–Maruyama (Cheng–Zhang–Sra), Itô 확률 강제
  hybrid/      physics.py — 다양체 위 학습 물리 (NeuralGCM 방식)
  model/       riemann_gcm.py — encode → core → decode (증분 방식)
  data/        WeatherBench2 ERA5 5.625° 다운로드와 데이터셋
  kai_plugin/  KAI-Alpha `architecture: riemann`
scripts/       train_hybrid.py · evaluate.py
configs/kai/   KAI용 architecture / experiment 설정
tests/         연산자·보존법칙·IMEX·Itô 규칙·Feynman–Kac
```

## 빠른 시작

1.5° 자료로 세 층(확률, 위상 조작판, flow matching 조작자)을 96 GB GPU 한 장에서 배우는 + 버전은
[`docs/plus_topology.md`](docs/plus_topology.md)에 있습니다.

예보(코어, 하이브리드, Kalman graph 블렌드)와 평가·학습 명령 전체는 [`docs/USAGE.md`](docs/USAGE.md)에 있습니다.

```bash
python -I scripts/forecast.py --data data/era5_5p625_daily --date 2018-07-01   # Kalman graph 10일 예보 → NetCDF
```

```bash
pip install -e ".[test]"
python -m ncore.data.wb2_download --out data/era5_5p625_6h --years 2015 2016 2017 2018   # ~3 GB, 인증 불필요
python -I scripts/train_hybrid.py --data data/era5_5p625_6h --out runs/hybrid --iters 1200
# v2: 지형 σ core + 느린 다양체 초기화 (2018 z500 RMSE 6h/72h: v1 98/621 → v2 76/569)
python -I scripts/train_hybrid.py --data data/era5_5p625_6h --out runs/hybrid_v2 --iters 1200 \
    --vertical sigma --initialization nnmi --workers 0
python -I scripts/evaluate.py --data data/era5_5p625_6h --checkpoint runs/hybrid/checkpoint.pt --out runs/hybrid/eval_2018.json
pytest
```

## KAI-Alpha에서 쓰기

`pip install -e .` 하면 `kai.plugins` entry point로 `riemann` 네트워크가 등록됩니다 (`kai-list`에서 확인).
`configs/kai/architecture/riemann/`을 KAI의 `configs/architecture/`에, `configs/kai/experiments/*.yaml`을
KAI의 `configs/experiments/<grid>/`에 복사한 뒤 평소처럼 `kai-train`을 실행합니다.
