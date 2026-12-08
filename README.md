# N-core

자체 대기 core 설계 저장소. 구조:

1. **Downscaling** — 저해상도 → 고해상도. flow matching 을 측도 수송 μ_y → ν_y 로 보고 학습 (`ncore/downscaling`)
2. **Dynamical core** — 리만 다양체 위에서의 동역학 풀이 (예정)
3. **Upscaling** — 다시 원래 해상도로 (예정)

## 1단계: flow matching downscaling

CorrDiff(physicsnemo)의 "회귀 + 잔차 생성" 구조를 유지하되, EDM diffusion 을 다음으로 대체:

- 출발 측도 `μ_y = N(E(y), σ_ML²)` — 회귀 평균 주위, 회귀 오차 크기만큼만 퍼진 조건부 측도
- 스케일 순서의 스펙트럼 보간 경로 (큰 스케일 → 작은 스케일), `stagger=0` 이면 rectified flow

이론과 설계 근거: [docs/downscaling_flow_matching.md](docs/downscaling_flow_matching.md)

```bash
pip install -e ".[data,plot,dev]"
pytest -q tests
python -m ncore.data.era5_wb2 --out data              # ERA5 2015–2018, 5.625° & 2.8125° (WeatherBench2)
python scripts/run_experiment.py --data data --out runs/exp1
```
