# results

이 저장소의 코드로 raw 데이터부터 끝까지 돌린 결과(2026-12-10, UBAI)입니다. 같은 명령으로 다시 만들 수 있으며,
다시 돌린 결과와 비교하는 기준으로 둡니다.

| 폴더 | 파일 | 만든 단계 |
|---|---|---|
| `figure/` | `figure.png`, `figure.pdf` (그림), `figure.csv` (그림의 숫자), `figure.json`, `figure_points.parquet` | `pipeline/figures/make_figure.py` |
| `model_cv/` | `fold<k>.json` (fold별 선택 셀·epoch), `fold<k>.parquet` (test 짝 예측), `metrics.csv` (MAE, 95 % CI, r) | `pipeline/model/scripts/train_cv.py`, `evaluate.py` |
| `model_final/` | `final_seed<m>.pt` (전체 반응으로 학습한 네트워크 5개), `final.json` | `pipeline/model/scripts/train_final.py` |
| `baseline/` | `metrics.csv` (MAE, 95 % CI, r), `predictions_tfam.parquet` (test 짝 예측) | `pipeline/baseline/evaluate_baseline.py` |

## 요약 (core 5-fold CV, ΔΔ의 MAE, kcal/mol, 괄호는 core bootstrap 95 % 구간)

| 짝 집합 | n | 모델 | strain | inter | solv | barrier |
|---|---|---|---|---|---|---|
| 같은 계열의 모든 test 짝 | 275,303 | pair GNN | 0.945 [0.837, 1.054] | 0.867 [0.770, 0.968] | 0.704 [0.615, 0.785] | 0.915 [0.799, 1.030] |
| | | baseline | 1.175 [1.078, 1.274] | 1.065 [0.969, 1.158] | 0.906 [0.809, 0.998] | 1.154 [1.046, 1.264] |

baseline = Espley형 모델 (strain, solv: EB-SVR; inter, barrier: EB-NN4). pair GNN의 CV는 fold 0·4를 NVIDIA RTX 3090, fold 1–3을 NVIDIA A10에서, 최종 학습은 RTX 3090에서 돌렸다. 같은
seed라도 GPU 종류가 다르면 마지막 자리 수치가 조금 다를 수 있다.
