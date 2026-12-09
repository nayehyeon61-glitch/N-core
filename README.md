# N-core

자체 대기 core 설계 저장소. 구조:

1. **Downscaling** — 5.625° → 2.8125°. flow matching을 측도 수송 μ_y → ν_y 로 보고 학습 (`ncore/downscaling`)
2. **Dynamical core** — 리만 다양체 (S², g) 위에서 직접 푸는 primitive equation. spectral 변환 없이
   **이산 외미분(DEC/FEEC) + Regge 메트릭 + Hodge star**, IMEX SIL3, 학습 물리(하이브리드), Itô 노이즈 (`ncore/manifold`, `dynamics`, `hybrid`, `stochastic`, `model`)
3. **Upscaling** — 2.8125° → 5.625° 보존적 평균 U (`ncore/coupled`)

(1)→(2)→(3)을 하나로 묶은 것이 `ncore.coupled.CoupledForecaster`, KAI-Alpha에서는 `architecture: riemann_ds`입니다.

```
ncore/
  downscaling/ flow-matching downscaler (CorrDiff 회귀 + μ_y=N(E(y),σ_ML²) → ν_y), pipeline.Downscaler (물리 단위 I/O)
  manifold/    mesh.py (이십면체 Regge 다양체) · operators.py (d, ∧, ⋆, Δ, Poisson) · sparse.py (mesh ≥ 5용 희소 LU) · remap.py
  dynamics/    primitive.py — 기압면 primitive equation (ζ-δ 형식), IMEX SIL3, 중력파 암시 처리
  stochastic/  Q-Wiener dW, geometric Euler–Maruyama, Itô 확률 강제
  hybrid/      physics.py — 다양체 위 학습 물리 (NeuralGCM 방식)
  model/       riemann_gcm.py — encode → core → decode (증분 방식)
  coupled/     regrid.py (U, 상태 ⇄ 채널) · pipeline.py (D → core → U)
  data/        wb2_download.py + era5.py (core 상태 u v t z q (+sp) × 13 기압면, 5.625°/2.8125°) · era5_wb2.py (다운스케일링 exp1용)
  kai_plugin/  KAI-Alpha `riemann`, `riemann_ds`
scripts/       train_hybrid.py · evaluate.py · run_experiment.py · train_state_downscaler.py · coupled_experiment.py
configs/kai/   KAI용 architecture / experiment 설정
docs/          design.md (core) · downscaling_flow_matching.md (1단계) · coupled_experiment.md (결합 실험)
```

## 빠른 시작

```bash
pip install -e ".[data,plot,test]"
pytest

# 데이터 (WeatherBench2 ERA5, 인증 불필요)
python -m ncore.data.wb2_download --grid 64x32  --out data/era5_5p625_6h    # ~3 GB
python -m ncore.data.wb2_download --grid 128x64 --out data/era5_2p8125_6h   # ~12 GB

# (2) core + 학습 물리, 5.625°
python -I scripts/train_hybrid.py --data data/era5_5p625_6h --out runs/hybrid --iters 1200
python -I scripts/evaluate.py --data data/era5_5p625_6h --checkpoint runs/hybrid/checkpoint.pt --out runs/hybrid/eval_2018.json

# (1) core 상태로 다운스케일러 학습, (2) 2.8125°에서 학습 물리 미세조정, 결합 실험
python -I scripts/train_state_downscaler.py --lr-data data/era5_5p625_6h --hr-data data/era5_2p8125_6h --out runs/state_ds
python -I scripts/train_hybrid.py --data data/era5_2p8125_6h --out runs/hybrid_m5 --init runs/hybrid/checkpoint.pt \
    --mesh-level 5 --substeps 12 --batch 4
python -I scripts/coupled_experiment.py --lr-data data/era5_5p625_6h --hr-data data/era5_2p8125_6h \
    --downscaler runs/state_ds --checkpoint runs/hybrid/checkpoint.pt --checkpoint-hr runs/hybrid_m5/checkpoint.pt
```

## KAI-Alpha에서 쓰기

`pip install -e .` 하면 `kai.plugins` entry point로 `riemann`, `riemann_ds` 네트워크가 등록됩니다 (`kai-list`에서 확인).
`configs/kai/architecture/*`를 KAI의 `configs/architecture/`에, `configs/kai/experiments/*.yaml`을
KAI의 `configs/experiments/<grid>/`에 복사한 뒤 평소처럼 `kai-train`을 실행합니다.
`riemann_ds`는 KAI에서 보면 5.625° 네트워크이고, 안에서 2.8125°로 다운스케일한 뒤 core를 돌리고 증분만 5.625°로 되돌립니다.
