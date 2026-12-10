# ablation — pair GNN 구성 요소 제거 실험

`pipeline/model`의 pair GNN(현재 모델, `base`)에서 구성 요소를 하나씩 빼거나 바꾼 모델 6개를 같은 절차로 학습해 현재
모델과 비교합니다. 이 폴더의 코드만으로 학습, 평가, 그림까지 돌아가며 입력은 `pipeline/model/data/*.csv`와 토큰
파일(`upstream_data/tokens/`)입니다.

## 실험

| 번호 | 바꾼 것 | 현재 모델 | 바꾼 모델 |
|---|---|---|---|
| 1 | 원자 그래프를 뺌 | 원자 + 결합 + 전역 특징 | 전역 특징 182개만 |
| 2 | 원자 사이 정보 교환을 뺌 | message passing L ∈ {4, 6}층 | L = 0층 |
| 3 | 전역 특징을 뺌 | r_i에 x^g_i 포함 | x^g_i 뺌 |
| 4 | 반대칭 식을 뺌 | ½ [Ψ(r_i ‖ r_j) − Ψ(r_j ‖ r_i)] | Ψ(r_i ‖ r_j) |
| 5 | 반응별 점수의 차로 바꿈 | 두 반응을 함께 봄 | ψ(r_i) − ψ(r_j) |
| 6 | 손실에서 barrier 항을 뺌 | 채널 3개 + barrier | 채널 3개만 |

## 절차 (모든 모델 공통, 현재 모델은 `pipeline/model`과 같음)

- core 단위 5-fold(`reactions.csv`의 `fold`). fold k마다 `cores.csv`의 `val_f<k>` core를 inner 검증으로 두고
  {4, 6}층 × {64, 128}폭(1, 2는 폭만)을 탐색한다. 검증 짝의 4 target 표준화 MAE 평균으로 early stopping(patience 30).
- 고른 설정과 epoch 수로 학습 반응 전체에서 seed 20261019 + {0, …, 4}로 5개를 학습하고 예측을 평균한다.
- epoch마다 계열 안 학습 짝에서 학습 반응 수만큼 뽑는다. target은 학습 짝의 표준편차로, 원자와 전역 특징은 학습 반응으로
  표준화한다. AdamW(lr 10⁻³, weight decay 10⁻⁴), batch 64, cosine 300 epoch, dropout 0.1.
- 비교(`evaluate.py`): 5 fold의 계열 안 모든 test 짝에서 d = MAE(바꾼 모델) − MAE(현재 모델)의 core bootstrap 95 % 구간과
  양측 p(2,000회, seed 20261019), 실험마다 4 target Holm 보정. 그림의 * = Holm p < 0.05.
- 일관성: |f(i,j) + f(j,i)|, |f(i,i)|, fold마다 같은 계열 test 반응 세 개 20,000조의 |f(x,z) − f(x,y) − f(y,z)|.

## 실행

```bash
mkdir -p work/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C work/tokens
python ablation/train_units.py --shard 0/1      # 35 unit (현재 모델 + 6개, × 5 fold), GPU
python ablation/evaluate.py
python ablation/make_figure.py
```

unit 하나는 `--arm 3 --fold 0`(현재 모델은 `--arm base`), 나눠 돌릴 때는 `--shard i/n`. 끝난 unit과 fit은 건너뛴다.
UBAI에서는 `bash ablation/submit_ubai.sh`(GPU shard 10개 + 평가; 경로와 python은 `ABLATION_OUT`, `PAIRGNN_TOKENS`,
`PY_PAIRGNN`, `PY_FIGURES`). 패키지는 `requirements.txt`.

출력(`work/ablation`, `ABLATION_OUT`으로 바꿈):

| 파일 | 내용 |
|---|---|
| `units/<번호>__f<k>.parquet` | fold k test 짝의 정답, 예측(5개 평균), seed 표준편차, 순서를 바꾼 짝의 예측 (`base__f<k>` = 현재 모델) |
| `units/<번호>__f<k>_self.parquet`, `.json` | f(i, i) / 고른 설정, epoch, 시간 |
| `results/comparison.csv` | 실험 × target: MAE, d, 95 % 구간, p, Holm p, 판정, 동등(네 target 모두 d / MAE(현재 모델) 상한 ≤ 5 %) |
| `results/base.csv`, `consistency.csv` | 현재 모델과 0 예측의 MAE / 반대칭, 추이성 위반 |
| `results/figure.png`, `table.csv` | 그림과 그 값 |

`ablation/results/`에 이 코드로 돌린 결과(위 `results/` 파일과 unit별 `units/*.parquet`, `*_self.parquet`, `*.json`)가 있다.
