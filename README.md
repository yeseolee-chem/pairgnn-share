# pairgnn

같은 계열에 속한 두 쌍극자 고리화 반응의 장벽 차이를 채널별(strain, inter, solv)로 예측하는 pair GNN과, 그 입력을
raw 데이터에서 만드는 전체 과정입니다. `pipeline/`은 Nurion에서 계산한 D1 raw 데이터(B3LYP-D3(BJ)/def2-TZVP
SMD(water) EDA-ASM 계산의 ledger와 restore bundle)에서 라벨을 뽑아 모델 입력 표 `pipeline/model/data/*.csv`를 만들고,
그 표로 pair GNN과 Espley형 baseline을 학습해 비교 그림까지 그립니다. 이 저장소와 raw 파일 두 개만 있으면 처음부터
끝까지 돌아갑니다. 자세한 내용은 `pipeline/README.md`, 모델 설명은 `pipeline/model/README.md`에 있습니다.

## 폴더

```
pipeline/             raw 데이터 → pipeline/model/data/*.csv → 학습 → baseline → 그림
  labels/ cr2/          라벨 추출과 기준 구조 통일
  tables/               고정된 데이터셋 정의 + 라벨 → pipeline/model/data/*.csv
  model/                pair GNN: 패키지 pairgnn/, 학습·평가 scripts/, 입력 표 data/*.csv, SLURM jobs/
  baseline/             Espley형 baseline (EB-SVR, EB-NN4)
  figures/              pair GNN과 baseline의 비교 그림
  results/              이 코드로 돌린 결과: 그림, 점수, 예측, 최종 네트워크
  envs/                 Python 환경별 패키지 목록
  run_all.sh            raw → pipeline/model/data/*.csv (어느 서버에서나)
  submit_ubai.sh        UBAI에서 build부터 그림까지 SLURM 체인으로 제출
ablation/             pair GNN ablation: 현재 모델과 구성 요소를 뺀 모델 6개의 학습, 비교, 그림 (ablation/README.md)
upstream_data/        raw 데이터로 다시 만들 수 없는 고정 입력 (데이터셋 정의, 토큰과 xTB 특징, inner fold, Phase V 기준 에너지)
```

## 빠른 시작

1. raw 파일 두 개를 sidecar와 함께 한 폴더(`PAIRGNN_RAW`)에 모읍니다: `d1_extra_04_ledger.tar.gz`(+ `.sha256`),
   `d1_restore58_20261209.tar`(+ `.sha256`, `.manifest.tsv`). 확인:
   `cd $PAIRGNN_RAW && sha256sum -c --ignore-missing d1_extra_04_ledger.sha256 d1_restore58_20261209.sha256`
2. Python 환경 네 개(labels, RDKit, scikit-learn, pairgnn)를 `pipeline/envs/`의 목록대로 만듭니다.
3. 계산 노드에서 표를 다시 만듭니다 (CPU 2코어, 32 GB):
   ```bash
   export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
   export PY_LABELS=... PY_RDKIT=... PY_PAIRGNN=... PY_SKLEARN=...     # 각 환경의 python
   mkdir -p $PAIRGNN_WORK/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C $PAIRGNN_WORK/tokens
   export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
   bash pipeline/run_all.sh          # 마지막 줄 OVERALL: PASS → pipeline/model/data/*.csv
   ```
4. pair GNN을 학습합니다 (GPU):
   ```bash
   export PAIRGNN_SCRATCH=$PAIRGNN_WORK/pairgnn
   for k in 0 1 2 3 4; do $PY_PAIRGNN pipeline/model/scripts/train_cv.py --fold $k; done
   $PY_PAIRGNN pipeline/model/scripts/evaluate.py && $PY_PAIRGNN pipeline/model/scripts/train_final.py
   ```
5. baseline을 학습하고 그림을 그립니다 (`train_baseline.py prep` → `run` → `evaluate_baseline.py` → `make_figure.py`;
   명령과 스레드 설정은 `pipeline/README.md`의 "실행"). 그림은 `$PAIRGNN_WORK/figures/figure.png`에 생깁니다.

UBAI에서는 3–5단계를 `bash pipeline/submit_ubai.sh` 한 번으로 제출합니다.
