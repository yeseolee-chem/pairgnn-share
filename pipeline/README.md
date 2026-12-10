# pipeline — raw D1 데이터에서 표·학습·baseline·그림까지

Nurion에서 계산한 D1 raw 데이터에서 라벨을 추출해 `pipeline/model/data/*.csv`를 다시 만들고, 그 표로 pair GNN과
Espley형 baseline을 학습해 비교 그림을 그린다.

```
PAIRGNN_RAW: d1_extra_04_ledger.tar.gz + d1_restore58_20261209.tar
 ├ labels    pipeline/labels/make_labels.py     → WORK/labels/  labels_d1.json (9,496 반응), d1_status.csv, geometries/
 ├ cr2       pipeline/cr2/make_cr2.py           → WORK/cr2/     labels_d1_cr2.json (9,266 반응)
 ├ tables    pipeline/tables/make_tables.py     → pipeline/model/data/*.csv, WORK/tables/qc.csv     (여기까지 run_all.sh)
 ├ 학습      pipeline/model/scripts/train_cv.py (fold 0–4) → evaluate.py, train_final.py  → $PAIRGNN_SCRATCH/{cv,final}
 ├ baseline  pipeline/baseline/train_baseline.py → evaluate_baseline.py            → WORK/baseline/
 └ 그림      pipeline/figures/make_figure.py                                        → WORK/figures/
```

labels는 D1의 원래 export 코드 `aggregate_run.py --final`을 Nurion ledger 10,728행(ok 9,438)과 UBAI에서 끝난 58행에
한 번에 돌려 라벨 9,496행을 만든다. cr2는 EDA-ASM D1LADDER의 기준 구조 통일(Phase Q, V-4)을 이 라벨에 돌린다.
tables는 `upstream_data/dataset/`의 고정된 데이터셋 정의(반응 8,594개, 계열 182개, core 50개와 fold)에 cr2 라벨을
붙여 모델 입력 표를 쓴다. 그 전에 형성 결합 QC로 반응을 거른다: 두 형성 결합(토큰의 `etype` 2 edge) 중 짧은 쪽이
라벨 TS(labels 단계의 `geometries/<T>/ts.xyz`)에서 3.0 Å보다 길고 모델 입력 TS(토큰 `pos`)에서 2.5 Å보다 짧으면, 그
라벨은 입력이 보여 주는 TS가 아니라 해리된 complex에서 계산된 것이므로 그 반응을 모든 표에서 뺀다. 그래서
`run_all.sh`에는 토큰 폴더 `PAIRGNN_TOKENS`가 필요하다. 반응별 거리와 판정은 `WORK/tables/qc.csv`에 남고, QC 뒤의
개수와 제외된 반응은 tables 단계가 출력하고 `WORK/tables/MAKE_TABLES.json`에 기록한다(현재 데이터: T02735, T06458, T06611 제외 →
반응 8,591개, 짝 277,182개). 여기까지 양자화학 계산은
없다. baseline은 Espley형 pair baseline(strain·solv는 EB-SVR, inter·barrier는 EB-NN4)을 pair GNN과 같은 fold로
학습한다.

EDA-ASM 코드는 `pipeline/<단계>/vendor/`(labels는 `d1_export/`)에 복사되어 있다:
labels의 `d1_export/`는 원본 그대로이고 실행할 때마다 git blob id로 확인하며, cr2와
baseline의 일부 파일은 이 파이프라인이 쓰는 부분만 남도록 고쳤다. 단계는 기록 파일(`make_labels.json` →
`MAKE_CR2.json`)로 이어지며, 다음 단계는 앞 단계가 기록한 파일만 읽는다. 단계별 설명은 `pipeline/<단계>/README.md`(영어)에
있다.

## 필요한 raw 데이터 (`PAIRGNN_RAW`)

아래 두 파일을 sidecar와 함께 한 폴더에 두고 그 폴더를 `PAIRGNN_RAW`로 준다. 다른 raw 파일은 읽지 않는다.

| 파일 | 내용 | 읽는 단계 |
|---|---|---|
| `d1_extra_04_ledger.tar.gz` (+ `.sha256`) | Nurion에서 회수한 10,728행의 ledger (`bundles.tsv`, `harvested.tsv`, `summary/<bundle>.small.tar`) | labels, cr2 |
| `d1_restore58_20261209.tar` (+ `.sha256`, `.manifest.tsv`) | UBAI에서 끝나 ledger에 없는 58행의 job 폴더 | labels, cr2 |

```bash
cd $PAIRGNN_RAW && sha256sum -c --ignore-missing d1_extra_04_ledger.sha256 d1_restore58_20261209.sha256
```

`d1_extra_04_ledger.filelist.tsv`가 같은 폴더에 있으면 labels가 summary tar의 sha256도 그 목록과 대조한다.

## 고정 입력 (`upstream_data/`)

raw 데이터로 다시 만들 수 없는 입력이다. 데이터셋 정의는 고정되어 있고, 토큰·xTB 특징과 Phase V 기준 에너지는 이
파이프라인이 다시 돌리지 않는 계산(autodE TS 탐색과 GFN2-xTB, conformer 탐색과 DFT single point)의 결과다. 출처는
각 단계가 시작할 때 sha256으로 확인한다.

| 무엇 | 파일 | 읽는 단계 |
|---|---|---|
| 데이터셋 정의 | `dataset/reactions.csv` (반응 8,594개와 core, fold), `dataset/families.csv` (계열 182개), `dataset/cores.csv` (core 50개, inner 검증 core) | tables |
| 토큰과 xTB 전역 특징 | `tokens/tokens_01.tar.gz` (`<rxn_id>.npz` 8,617개), `dataset/T_manifest.csv`, `dataset/T_report.json` | tables, 학습, baseline |
| baseline inner fold | `baseline/P_inner_folds.csv`, `baseline/P_fits.csv` | baseline |
| cr2 분자 키와 Phase V 기준 에너지 | `cr2/X_targets.csv` (9,266 반응의 SMILES), `cr2/V_targets.csv`, `cr2/V_targets_report.json`, `cr2/V_decide.json`, `cr2/V/mols/V0001–V0152/summary.json` | cr2 |

라벨 에너지는 모두 raw 데이터에서 새로 만든다. 여기서 라벨에 들어가는 값은 cr2가 기준 구조를 바꿀 때 쓰는 Phase V
에너지뿐이다.

## 환경

Python 환경 네 개를 쓴다. 정확한 패키지 목록은 `pipeline/envs/`(`labels.txt`, `rdkit.txt`, `pairgnn.txt`, `sklearn.txt`).

| 변수 | 쓰는 곳 | 핵심 패키지 |
|---|---|---|
| `PY_LABELS` | labels | Python ≥ 3.9, PyYAML, numpy, networkx |
| `PY_RDKIT` | cr2, 그림 | RDKit 2026.03.2, pandas 2.3.3, numpy, networkx, pyarrow, matplotlib |
| `PY_PAIRGNN` | tables, 학습 | Python 3.11, torch 2.2.1 (CUDA 11.8), numpy 1.26.0, pandas 2.1.1 (`pipeline/model/requirements.txt`). tables에는 numpy와 pandas만 필요하고, 주지 않으면 `run_all.sh`는 `PY_RDKIT`를 쓴다 |
| `PY_SKLEARN` | baseline | scikit-learn 1.3.1, tensorflow 2.16.1, keras_tuner 1.4.7 |

`run_all.sh`는 RDKit 2026.03.2가 아니면 시작하지 않는다 (cr2의 분자 키가 RDKit canonical SMILES다).

## 실행

계산 노드에서, 저장소 루트에서 낸다. 모든 단계는 끝난 부분을 건너뛰므로 중간에 멈추면 같은 명령을 다시 내면 된다.

```bash
# 1. raw → pipeline/model/data (CPU 2코어, 32 GB)
export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
export PY_LABELS=/path/to/labels/bin/python PY_RDKIT=/path/to/rdkit/bin/python PY_PAIRGNN=/path/to/pairgnn/bin/python
mkdir -p $PAIRGNN_WORK/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C $PAIRGNN_WORK/tokens
export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
bash pipeline/run_all.sh          # labels → cr2 → tables; 마지막 줄 OVERALL: PASS

# 2. pair GNN (GPU; fold는 서로 독립이라 GPU 5장에서 동시에 돌리면 1.5–2 h)
export PAIRGNN_SCRATCH=$PAIRGNN_WORK/pairgnn     # 빈 새 폴더
for k in 0 1 2 3 4; do $PY_PAIRGNN pipeline/model/scripts/train_cv.py --fold $k; done
$PY_PAIRGNN pipeline/model/scripts/evaluate.py          # CV 점수 → $PAIRGNN_SCRATCH/cv/metrics.csv
$PY_PAIRGNN pipeline/model/scripts/table_facts.py       # 슬라이드·논문이 인용하는 |P|, fold별 test 짝, 닫힘 오차 (표만 읽음)
$PY_PAIRGNN pipeline/model/scripts/train_final.py       # 반응 전체로 최종 네트워크 → $PAIRGNN_SCRATCH/final

# 3. baseline (CPU)
export PY_SKLEARN=/path/to/sklearn/bin/python
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
$PY_SKLEARN pipeline/baseline/train_baseline.py prep
$PY_SKLEARN pipeline/baseline/train_baseline.py run --model SVR --njobs 12              # 10 단위, 단위당 4–12 h (12코어, 180 GB)
$PY_SKLEARN pipeline/baseline/train_baseline.py run --model NN4 --workers 5 --njobs 1   # 10 단위, 단위당 1–1.5 h
$PY_SKLEARN pipeline/baseline/evaluate_baseline.py

# 4. 그림
$PY_RDKIT pipeline/figures/make_figure.py
```

`run_all.sh`는 첫 실패에서 그 단계의 exit code로 멈춘다. 선택 변수는 머리말에 있다: `FORCE=1`은 모든 단계를 다시
돌리고, `TABLES_CHECK=1`은 표를 쓰지 않고 `pipeline/model/data`의 커밋된 표와 바이트 단위로 비교한다. `train_cv.py`는
`PAIRGNN_SCRATCH`에 있던 fold 파일을 다시 쓰므로 새 학습에는 빈 폴더를 준다. SVR 단위는 `--slice i 5`(i = 0–4)로 노드
다섯 개에 나눌 수 있다.

**UBAI**에서는 `bash pipeline/submit_ubai.sh` 하나가 1–4를 `afterok`로 이은 job 9개(SLURM task 18개)를 제출하고
끝난다. 한 job이 실패하면 뒤의 job은 큐에서 빠지고, 고친 뒤 다시 내면 끝난 부분은 건너뛴다 (같은 scratch로 이어 돌릴
때는 `RESUME=1`). 기본 폴더와 로그는 스크립트 머리말에 있다. UBAI의 `PAIRGNN_RAW`에는 ledger 압축 파일과 restore
bundle이 없어서 build는 같은 내용을 담은 폴더를 WARN과 함께 읽는다 (`pipeline/jobs/build.slurm`).

## 출력

`WORK` = `$PAIRGNN_WORK` (기본 `<repo>/work`, git 제외). 단계별 결과는 위 그림과 같고, 저장소 안에서는 `pipeline/model/data/*.csv`만 바뀐다.

| 위치 | 내용 |
|---|---|
| `pipeline/model/data/` | `reactions.csv`, `families.csv`, `cores.csv`, `tokens.csv`, `global_features.csv` (git에 커밋하는 표) |
| `$PAIRGNN_SCRATCH/cv/`, `final/` | fold별 예측 `fold<k>.parquet`·기록 `fold<k>.json`·점수 `metrics.csv`, 최종 네트워크 `final_seed<m>.pt` |
| `WORK/baseline/eval/` | baseline 예측, `metrics.csv`, `eval_report.json` |
| `WORK/figures/` | `figure.png`, `figure.pdf`, `figure.csv`(그린 숫자), `figure.json`, `figure_points.parquet` |

이 코드로 처음부터 끝까지 돌린 결과(그림, 점수, 예측, 최종 네트워크)는 `pipeline/results/`에 있다.
