# Stage `baseline`: Espley-type pair baseline

The baseline the pair GNN is compared with. It follows Espley et al., *Digital Discovery* 2024, 3, 2479 (46 xTB
descriptors, "ESPLEY46"), adapted to reaction pairs as in EDA-ASM's ESPF protocol: each model is antisymmetric,
g(−Δx, x̄) = −g(Δx, x̄), and is trained on all within-family pairs of the training reactions, the same pairs the pair GNN
sees. Outer split: the core 5-fold of `pipeline/model/data/reactions.csv`; inner split: GroupKFold(4) by core.

| target | model | what it is |
|---|---|---|
| strain, solv | EB-SVR | ε-SVR on an antisymmetric RBF kernel over the scaled (Δx, x̄); 768-cell grid of γ_Δ, γ_x̄, C, ε scored on inner-validation pairs |
| inter, barrier | EB-NN4 | Espley's 4-layer ELU network h, used as g = h(x) − h(x with −Δx); Hyperband tune, 500 epochs, mean of 5 seeds |

The model per target is fixed (`bl_common.SELECTION`): EDA-ASM's ESPF run picked it from 10 candidates by
inner-validation score, before any test prediction was looked at. It is not re-selected here (that would take 200
units instead of 20); the 20 fits (4 targets × 5 folds) run on the current tables. The training code (`ef_train.py` and
helpers) is vendored from EDA-ASM `1fb8cd9f`; `ef_train.py` and `ef_common.py` are edited only outside the
fitting code (pool columns, unit records, unused constants).
`bl_common.load` points the file locations at this pipeline.

| file | role |
|---|---|
| `train_baseline.py` | `prep` builds the inputs, `run` trains units, `list` shows which are done |
| `evaluate_baseline.py` | combines the 20 units and scores them |
| `bl_common.py` | locations, the model choice, the adapter around the vendored code |
| `jobs/train.slurm` | the full run on SLURM |

## Inputs

- `pipeline/model/data/`: `reactions.csv`, `families.csv`, `cores.csv`, `tokens.csv`, `global_features.csv`.
- Token files `<rxn_id>.npz`; the 46 features are taken from their `glob` vector. Looked up in `--tokens`,
  `$PAIRGNN_TOKENS`, then `<repo>/work/tokens`. Unpack the shipped parts once (and pass
  `PAIRGNN_TOKENS` to `jobs/train.slurm`):
  `mkdir -p $PAIRGNN_WORK/tokens && for f in upstream_data/tokens/tokens_*.tar.gz; do tar -xzf "$f" -C $PAIRGNN_WORK/tokens; done`
- `upstream_data/dataset/T_report.json` (`--t-report`): its `glob_cols` must equal the names in `global_features.csv`.
- `upstream_data/baseline/P_inner_folds.csv`: the registered inner split (core → inner fold per outer fold; core
  names only, no labels). `prep` uses it as the inner split, checked by core name against the tables (every training
  core listed once, only training cores, inner fold 0 of fold k = the `val_f<k>` cores of `cores.csv`), so it holds
  when the number of reactions of a core changes. From the pair pools and that split `prep` builds `P_fits.csv`, the
  fit samples; `ef_train` checks every fit against it (gate A-6).

The counts (reactions, families with ≥ 2 members, within-family pairs, reactions and pairs per fold) are not fixed in
the code: `prep` computes them from the tables, checks that they are consistent (each within-family pair in exactly one
pool of each fold, no test reaction in a training pool, pairs within one core) and prints them and records them in
`prep_report.json` (`counts`).

## Outputs (`WORK = $PAIRGNN_WORK`)

| path | content |
|---|---|
| `WORK/baseline/inputs/` | `X46.parquet`, pair pools `fam_{train,test}_f<k>.parquet`, `P_inner_folds.csv`, `P_fits.csv`, `prep_report.json` (gates, counts, sha256 of inputs and outputs) |
| `WORK/baseline/units/` | `EB-<model>__<target>__f<k>.{json,parquet}`: chosen hyper-parameters, gates, test-pool predictions |
| `WORK/baseline/eval/` | `predictions_tfam.parquet`, `metrics.csv` (per target: MAE with core-bootstrap CI over set `T_fam`, every within-family test pair; the number of pairs is printed and is column `n`), `eval_report.json`; read by `pipeline/figures` |
| `WORK/baseline/cv/` | `fold<k>.parquet` in the layout of `pipeline/model/scripts/train_cv.py`, so `pipeline/model/scripts/evaluate.py --cv` can score it |

Every step is idempotent: `prep` rewrites only files whose bytes change, finished units are skipped, and `run` /
`evaluate_baseline.py` refuse to start if an input or output of `prep` changed since.

## Run

On compute nodes. `jobs/train.slurm` lists the submit commands: `prep` → `svr` (array 0-4) and `nn` (array 0-1) in
parallel → `eval`, 9 SLURM tasks. Single steps:

```bash
$PY_SKLEARN pipeline/baseline/train_baseline.py prep
$PY_SKLEARN pipeline/baseline/train_baseline.py run --target strain --fold 0 --njobs 12    # one SVR unit
$PY_SKLEARN pipeline/baseline/train_baseline.py run --model NN4 --workers 5 --njobs 1      # all NN4 units
$PY_SKLEARN pipeline/baseline/evaluate_baseline.py
```

`--smoke` runs 2 grid cells / 2 epochs into `WORK/baseline/smoke/` to test the plumbing.

Resources: an SVR unit takes 4-12 h on 12 cores (joblib, 180G) and ~3 GB of memmaps (`$BASELINE_MMDIR`, default
`WORK/baseline/tmp`); an NN4 unit 1-1.5 h on 2 TF threads (5 units per 10-core, 48G task). In total about 885 core-h
for SVR and 24 core-h for NN4, about 23 h wall time with free slots. `prep` and `eval` take minutes.

## Environment

`PY_SKLEARN`, versions in `pipeline/envs/sklearn.txt` (UBAI: `/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/sklearn/bin/python`,
the default of `jobs/train.slurm`). Threads as in
`jobs/train.slurm`: `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `TF_NUM_INTRAOP_THREADS=2`, `TF_NUM_INTEROP_THREADS=1`.
