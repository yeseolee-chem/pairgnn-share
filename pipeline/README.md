# pipeline: from the raw data of the dataset to tables, model, baseline and figure

This folder extracts the labels from the raw data of the DFT run (stage 1), rebuilds the model tables
`pipeline/model/data/*.csv` from them, trains the pair GNN and the Espley-type baseline on these tables and draws the
comparison figure.

```
PAIRGNN_RAW: dft_ledger.tar.gz + dft_second_cluster_<YYYYMMDD>.tar
 ├ labels      pipeline/labels/make_labels.py          → WORK/labels/      labels_d1.json (9,496 reactions), d1_status.csv, geometries/
 ├ references  pipeline/references/make_references.py  → WORK/references/  labels_d1_cr2.json (9,266 reactions)
 ├ tables      pipeline/tables/make_tables.py          → pipeline/model/data/*.csv, WORK/tables/qc.csv     (up to here: run_all.sh)
 ├ model       pipeline/model/scripts/train_cv.py (folds 0–4) → evaluate.py, train_final.py  → $PAIRGNN_SCRATCH/{cv,final}
 ├ baseline    pipeline/baseline/train_baseline.py → evaluate_baseline.py            → WORK/baseline/
 └ figure      pipeline/figures/make_figure.py                                        → WORK/figures/
```

- **labels** runs the original export code of the DFT run, `aggregate_run.py --final`, once over the run ledger of the
  PBS cluster (10,728 rows, 9,438 of them ok) and the 58 rows that finished on the Slurm cluster, and writes 9,496
  label rows.
- **references** unifies the reference (fragment) structures of these labels: within each molecule key (RDKit canonical
  SMILES of the reactant) every reaction gets the lowest reference energy of that key, including lower references from
  a separate conformer search (`upstream_data/references/`), and d1, d2 and the barrier are re-assembled with the label
  function of the DFT run. It keeps the 9,266 target reactions (the cis- and trans-3,8-dimethylcyclooctyne skeletons
  `DppC` and `DppT` are not targets).
- **tables** attaches the reference-unified labels to the fixed dataset definition in `upstream_data/dataset/` (8,594
  reactions, 182 families, 50 cores with their folds) and writes the model input tables. Before that, a forming-bond QC
  removes reactions: the forming bonds are the two token edges with `etype` 2; when the shorter of them is longer than
  3.0 Å in the label TS (`geometries/<T>/ts.xyz` of stage labels) and shorter than 2.5 Å in the model input TS (token
  `pos`), the label was computed on a dissociated complex, not on the TS the input shows, and the reaction is left out
  of every table. `run_all.sh` therefore needs the token folder `PAIRGNN_TOKENS`. The distances and the exclusion flag
  per reaction are kept in `WORK/tables/qc.csv`; the stage prints the counts after the QC and the excluded reactions and
  records them in `WORK/tables/MAKE_TABLES.json` (current data: T02735, T06458 and T06611 excluded, leaving 8,591
  reactions and 277,182 within-family pairs). No quantum chemistry runs up to this point.
- **baseline** trains the Espley-type pair baseline (SVR for strain and solv, NN4 for inter and barrier) on the same
  folds as the pair GNN.

The upstream code these stages run (the export code of the DFT run and modules of the source tree) is copied into
`pipeline/labels/vendor/`, `pipeline/references/vendor/` and `pipeline/baseline/vendor/`. The copy in
`pipeline/labels/vendor/` is the code that ran, with comments in English, and is checked against its git blob ids at
every run; some files of the other two copies were trimmed so that only the parts this pipeline uses remain. File,
folder and variable names inside these copies are those under which the code was run (`NAMES.md`). The stages are
linked by record files (`make_labels.json` → `MAKE_REFERENCES.json`), and each stage reads only the files that the
previous stage recorded. Each stage is described in its own `pipeline/<stage>/README.md`.

## Raw data (`PAIRGNN_RAW`)

Put the two files below with their sidecar files into one folder and pass that folder as `PAIRGNN_RAW`. No other raw
file is read.

| file | content | read by |
|---|---|---|
| `dft_ledger.tar.gz` (+ `.sha256`) | the run ledger collected on the PBS cluster, 10,728 rows (`bundles.tsv`, `harvested.tsv`, `summary/<bundle>.small.tar`) | labels, references |
| `dft_second_cluster_<YYYYMMDD>.tar` (+ `.sha256`, `.manifest.tsv`) | the job folders of the 58 rows that finished on the Slurm cluster and are not in the ledger | labels, references |

```bash
cd $PAIRGNN_RAW && sha256sum -c --ignore-missing dft_ledger.sha256 dft_second_cluster_*.sha256
```

If `dft_ledger.filelist.tsv` is in the same folder, stage labels also checks the sha256 of the summary tars against
that list.

## Fixed inputs (`upstream_data/`)

Inputs that cannot be rebuilt from the raw data. The dataset definition is fixed; the tokens, the xTB features and the
conformer-search reference energies are results of calculations this pipeline does not rerun (autodE TS search and
GFN2-xTB; conformer search and DFT single points). Stage references checks its files against pinned sha256 values and
git blob ids, and every token file is checked against its sha256 in `dataset/token_manifest.csv`.

| what | files | read by |
|---|---|---|
| dataset definition | `dataset/reactions.csv` (8,594 reactions with core and fold), `dataset/families.csv` (182 families), `dataset/cores.csv` (50 cores, inner-validation cores) | tables |
| tokens and global xTB features | `tokens/tokens_01.tar.gz` (8,617 files `<rxn_id>.npz`), `dataset/token_manifest.csv`, `dataset/token_report.json` | tables, model, baseline |
| baseline inner folds | `baseline/inner_folds.csv` | baseline |
| molecule keys and conformer-search reference energies | `references/X_targets.csv` (reaction SMILES of the 9,266 targets), `references/V_targets.csv`, `references/V_targets_report.json`, `references/V_decide.json`, `references/V/mols/V0001`–`V0152/summary.json` | references |

All label energies are rebuilt from the raw data. The only upstream values that enter the labels are the
conformer-search reference energies that stage references uses when it replaces a reference.

## Environments

Four Python environments are used. The exact package lists are in `pipeline/envs/` (`labels.txt`, `rdkit.txt`,
`pairgnn.txt`, `sklearn.txt`).

| variable | used by | key packages |
|---|---|---|
| `PY_LABELS` | labels | Python ≥ 3.9, PyYAML, numpy, networkx |
| `PY_RDKIT` | references, figure | RDKit 2026.03.2, pandas 2.3.3, numpy, networkx, pyarrow, matplotlib |
| `PY_PAIRGNN` | tables, model | Python 3.11, torch 2.2.1 (CUDA 11.8), numpy 1.26.0, pandas 2.1.1 (`pipeline/model/requirements.txt`). Stage tables needs only numpy and pandas; if `PY_PAIRGNN` is not set, `run_all.sh` uses `PY_RDKIT` |
| `PY_SKLEARN` | baseline | scikit-learn 1.3.1, tensorflow 2.16.1, keras-tuner 1.4.7 |

`run_all.sh` does not start unless `PY_RDKIT` imports RDKit 2026.03.2 (the molecule keys of stage references are RDKit
canonical SMILES).

## Run

Run on a compute node, from the repository root. Every step skips finished work, so after an interruption the same
command resumes it.

```bash
# 1. raw data → pipeline/model/data (CPU, 2 cores, 32 GB)
export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
export PY_LABELS=/path/to/labels/bin/python PY_RDKIT=/path/to/rdkit/bin/python PY_PAIRGNN=/path/to/pairgnn/bin/python
mkdir -p $PAIRGNN_WORK/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C $PAIRGNN_WORK/tokens
export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
bash pipeline/run_all.sh          # labels → references → tables; last line OVERALL: PASS

# 2. pair GNN (GPU, a few hours per fold; the folds are independent and can run on five GPUs at the same time)
export PAIRGNN_SCRATCH=$PAIRGNN_WORK/pairgnn     # a new, empty folder
for k in 0 1 2 3 4; do $PY_PAIRGNN pipeline/model/scripts/train_cv.py --fold $k; done
$PY_PAIRGNN pipeline/model/scripts/evaluate.py          # CV scores → $PAIRGNN_SCRATCH/cv/metrics.csv
$PY_PAIRGNN pipeline/model/scripts/table_facts.py       # counts quoted in the paper: |P|, test pairs per fold, closure error (reads the tables only)
$PY_PAIRGNN pipeline/model/scripts/train_final.py       # final networks on all reactions → $PAIRGNN_SCRATCH/final

# 3. baseline (CPU)
export PY_SKLEARN=/path/to/sklearn/bin/python
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
$PY_SKLEARN pipeline/baseline/train_baseline.py prep
$PY_SKLEARN pipeline/baseline/train_baseline.py run --model SVR --njobs 12              # 10 units (12 cores, 180 GB)
$PY_SKLEARN pipeline/baseline/train_baseline.py run --model NN4 --workers 5 --njobs 1   # 10 units (5 workers x 2 TF threads)
$PY_SKLEARN pipeline/baseline/evaluate_baseline.py

# 4. figure
$PY_RDKIT pipeline/figures/make_figure.py
```

`run_all.sh` stops at the first failing stage with that stage's exit code. Its optional variables are listed in its
header: `FORCE=1` reruns every stage, and `TABLES_CHECK=1` writes no tables but compares them byte for byte with the
committed tables in `pipeline/model/data`. `train_cv.py` reuses the fold files it finds in `PAIRGNN_SCRATCH`, so give a
new training run an empty folder. The SVR units can be split over five nodes with `--slice i 5` (i = 0–4);
`pipeline/baseline/jobs/train.slurm` does this as an array of five tasks with two units each (10–23 h per task).

On a **Slurm cluster**, the single command `bash pipeline/submit_slurm.sh` submits steps 1–4 as 9 jobs (18 Slurm tasks)
chained with `afterok` and returns. When a job fails, the jobs waiting on it leave the queue; fix the cause and run the
script again, and finished parts are skipped (`RESUME=1` continues in the same scratch folder). The default folders and
log locations are at the top of the script and the partitions in its `sbatch` calls; the folders are `/path/to/...`
placeholders to adapt. On the cluster the dataset was built on, `PAIRGNN_RAW` holds neither the ledger archive nor the
second-cluster bundle, so the build job reads folders with the same content and prints a WARN
(`pipeline/jobs/build.slurm`; the fallback variables `LEDGER_DIR`, `RESTORE_DIR` and `SECOND_CLUSTER_JOBS` are
described in the header of `run_all.sh`).

## Outputs

`WORK` = `$PAIRGNN_WORK` (default `<repo>/work`, ignored by git). The outputs of each step are shown in the diagram
above; inside the repository only `pipeline/model/data/*.csv` changes.

| location | content |
|---|---|
| `pipeline/model/data/` | `reactions.csv`, `families.csv`, `cores.csv`, `tokens.csv`, `global_features.csv` (the tables committed to git) |
| `$PAIRGNN_SCRATCH/cv/`, `final/` | per-fold predictions `fold<k>.parquet`, records `fold<k>.json` and scores `metrics.csv`; final networks `final_seed<m>.pt` (+ `final_seed<m>.json`) and `final.json` |
| `WORK/baseline/eval/` | baseline predictions `predictions.parquet`, `metrics.csv`, `eval_report.json` |
| `WORK/figures/` | `figure.png`, `figure.pdf`, `figure.csv` (plotted numbers), `figure.json`, `figure_points.parquet` |

The results of one complete run of this code (figure, scores, predictions, final networks) are in `pipeline/results/`
(see `pipeline/results/README.md`).
