# Stage `baseline`: Espley-type pair baseline

This stage trains the baseline that the pair GNN is compared with. It follows the descriptor set and the neural network
of Espley et al. (*Digital Discovery*; reference code the-grayson-group/distortion-interaction_ML): 46 xTB descriptors
per reaction (`ESPLEY46`, 41 structural features and 5 xTB energies). The models are adapted to reaction pairs: for a
pair (a, b) the input is Δx = x_a − x_b and x̄ = (x_a + x_b)/2, the target is value(a) − value(b), and every model is
antisymmetric, g(−Δx, x̄) = −g(Δx, x̄). Each model is trained on all within-family pairs of the training reactions, the
same pairs the pair GNN sees. Outer split: the core 5-fold of `pipeline/model/data/reactions.csv`; inner split: a
GroupKFold(4) by core.

| target | model | what it is |
|---|---|---|
| strain, solv | SVR | ε-SVR on an antisymmetric RBF kernel over the scaled (Δx, x̄); the cell of a 768-cell grid of γ_Δ, γ_x̄, C and ε with the lowest MAE on the inner-validation pairs, averaged over the 4 inner folds, is refitted on the training pool of the fold (sampled as described below) |
| inter, barrier | NN4 | Espley's 4-layer ELU network h, used as g = h(Δx, x̄) − h(−Δx, x̄); hyper-parameters from a Hyperband search on inner fold 0, then 500 epochs; the prediction is the mean of 5 seeds |

Targets (from the per-reaction labels): strain = d1 + d2, inter = elst + pauli + oi + disp + ghost, solv = cpcm + cds,
and barrier. The kernel models are fitted on a fixed random sample of N_fit pairs of the pool, where N_fit is the
number of reactions in the fit; the network draws a fresh sample of N_fit pairs in every epoch.

The model per target is fixed in `bl_common.SELECTION`. It was chosen beforehand in the source tree, as the one
of 10 candidates with the lowest inner-validation score, before any test prediction was examined. It is not re-selected
here (that would take 200 units instead of 20); this stage runs the 20 fits (4 targets × 5 folds) on the current
tables. The training code under `vendor/` is taken from
the source tree with its fitting code unchanged; `bl_common.load` points its file locations at this pipeline.

| file | role |
|---|---|
| `train_baseline.py` | `prep` builds the inputs, `run` trains units, `list` shows which units are done |
| `evaluate_baseline.py` | combines the 20 units and scores them |
| `bl_common.py` | locations, the model choice, the adapter around the vendored code |
| `vendor/analysis/espf/` | `ef_train.py` (kernels, SVR and NN fits, per-unit checks), `ef_common.py` (constants, sample rules) |
| `vendor/analysis/espley_xtb_repro/` | `espley_nn.py` (Espley's network and Hyperband settings), `espley46.py` (the 46 feature names) |
| `jobs/train.slurm` | the full run on SLURM |

## Inputs

- `pipeline/model/data/`: `reactions.csv`, `families.csv`, `cores.csv`, `tokens.csv`, `global_features.csv`.
- Token files `<rxn_id>.npz`; the 46 features are taken from their `glob` vector of 182 global features. They are
  looked up in `--tokens` (a folder of them or one tar), then `$PAIRGNN_TOKENS`, `$PAIRGNN_WORK/tokens` and
  `<repo>/work/tokens`. Unpack the shipped parts once (and pass `PAIRGNN_TOKENS` to `jobs/train.slurm`):
  `mkdir -p $PAIRGNN_WORK/tokens && for f in upstream_data/tokens/tokens_*.tar.gz; do tar -xzf "$f" -C $PAIRGNN_WORK/tokens; done`
- `upstream_data/dataset/token_report.json` (`--t-report`): its `glob_cols` must equal the names in `global_features.csv`.
- `upstream_data/baseline/inner_folds.csv`: the fixed inner split (core → inner fold, per outer fold; core names
  only, no labels). `prep` uses it as the inner split and checks it by core name against the tables: every training
  core is listed once, only training cores are listed, and inner fold 0 of fold k holds exactly the `val_f<k>` cores
  of `cores.csv`. The split therefore stays valid when the number of reactions of a core changes. From the pair pools
  and this split `prep` builds `P_fits.csv`, the fit samples; `ef_train` checks every fit against it. `prep` copies
  the split to `inputs/P_inner_folds.csv`, the name under which the vendored code reads it.

The counts (reactions, families with ≥ 2 members, within-family pairs, reactions and pairs per fold) are not fixed in
the code. `prep` computes them from the tables, checks that they are consistent (each within-family pair in exactly one
pool of each fold, no test reaction in a training pool, both reactions of a pair in one core), prints them and records
them in `prep_report.json` (`counts`).

## Outputs (`WORK = $PAIRGNN_WORK`)

| path | content |
|---|---|
| `WORK/baseline/inputs/` | `X46.parquet`, pair pools `fam_{train,test}_f<k>.parquet`, `P_inner_folds.csv`, `P_fits.csv`, `prep_report.json` (checks, counts, sha256 of inputs and outputs) |
| `WORK/baseline/units/` | `EB-<model>__<target>__f<k>.{json,parquet}` (the prefix `EB` is the name the vendored code gives the baseline): chosen hyper-parameters, checks, test-pool predictions |
| `WORK/baseline/nn/` | intermediate files of the network stages |
| `WORK/baseline/eval/` | `predictions.parquet`, `metrics.csv`, `eval_report.json`; read by `pipeline/figures` |
| `WORK/baseline/cv/` | `fold<k>.parquet` in the layout of `pipeline/model/scripts/train_cv.py`, so that `pipeline/model/scripts/evaluate.py --cv` can score it |

`metrics.csv` has one row per target for the set `all`, every within-family test pair of the five folds (the set `all`
of `pipeline/model/scripts/evaluate.py`): the MAE with a 95 % core-bootstrap interval (2,000 resamples, the same
resampling as `evaluate.py`), the MAE of the zero predictor and Pearson r. The number of pairs is printed and is
column `n`. The released results are in `pipeline/results/baseline/` (`metrics.csv`, `predictions.parquet`);
there the set has 275,303 pairs from 44 cores.

Every step is idempotent: `prep` rewrites only files whose bytes change, finished units are skipped, and `run` and
`evaluate_baseline.py` refuse to start if an input or output of `prep` has changed since.

## Run

On compute nodes. The header of `jobs/train.slurm` lists the submit commands: `prep`, then `svr` (array 0-4, 12 cores,
180 GB) and `nn` (array 0-1, 10 cores, 48 GB) in parallel, then `eval`; 9 SLURM tasks in all. Each `svr` task trains
one fold of strain and then the same fold of solv; each `nn` task trains every second NN4 unit with 5 workers.
Single steps:

```bash
$PY_SKLEARN pipeline/baseline/train_baseline.py prep
$PY_SKLEARN pipeline/baseline/train_baseline.py run --target strain --fold 0 --njobs 12    # one SVR unit
$PY_SKLEARN pipeline/baseline/train_baseline.py run --model NN4 --workers 5 --njobs 1      # all NN4 units
$PY_SKLEARN pipeline/baseline/evaluate_baseline.py
```

`--smoke` runs 2 grid cells and 2 epochs into `WORK/baseline/smoke/` to test the plumbing; its units are never used as
results.

Resources: the SVR units are the expensive part. An `svr` task (two units) takes 10-23 h, with joblib over the cores
of the task and about 3 GB of memory-mapped training distance matrices per running unit in `$BASELINE_MMDIR` (default
`WORK/baseline/tmp`); an NN4 unit runs on 2 TensorFlow threads, 5 units per 10-core task. `prep` and `eval` take minutes. A task stopped by the wall-time limit can
be resubmitted unchanged, since finished units are skipped.

## Environment

`PY_SKLEARN`, with the package versions in `pipeline/envs/sklearn.txt`; the default in `jobs/train.slurm` is
`/path/to/work/pgshare_env/sklearn/bin/python`. Other optional variables of `jobs/train.slurm`: `PAIRGNN_SHARE`
(repository), `PAIRGNN_WORK`, `PAIRGNN_TOKENS`, `BASELINE_MMDIR`, `NN_WORKERS` (default 5). Threads as set in
`jobs/train.slurm`: `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `TF_NUM_INTRAOP_THREADS=2`, `TF_NUM_INTEROP_THREADS=1`. Adapt
the partition and the log folder (`/path/to/work/pgshare_verify`, which must exist) in the `#SBATCH` lines to your
cluster.
