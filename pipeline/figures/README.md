# Stage `figures`: our model vs the baseline

`make_figure.py` draws one two-panel figure from the outputs of this build:

- **a**: MAE of the pair differences y_ij (kcal/mol) for Strain, Interaction, Solvation and Barrier, "Our model"
  (orange) vs "Baseline model" (blue), with core-bootstrap 95 % intervals, on every within-family test pair (275,303
  pairs; set `all` of `pipeline/model/scripts/evaluate.py`, `T_fam` of `pipeline/baseline/evaluate_baseline.py`).
- **b**: 2 × 2 parity plots (DFT y_ij vs predicted ŷ_ij) of our model on the same 275,303 pairs, points coloured by
  local density, MAE and Pearson r in each corner.

The style (font, colours, bar geometry) is defined in `make_figure.py` (`style()` and the constants at the top); the
stage has no vendored code and uses no upstream data.

## Inputs

| input | written by | default |
|---|---|---|
| `fold<k>.parquet`, `fold<k>.json`, `metrics.csv` | `pipeline/model/scripts/train_cv.py`, `evaluate.py` | `--cv $PAIRGNN_SCRATCH/cv` |
| `metrics.csv`, `eval_report.json` | `pipeline/baseline/evaluate_baseline.py` | `--baseline-eval $PAIRGNN_WORK/baseline/eval` |
| `reactions.csv` | `pipeline/tables/make_tables.py` | `pipeline/model/data/` |

The pair set is imported from `evaluate.py` (`pair_sets`). Before drawing, the script stops (exit 3, or 2 for a
missing input) unless the fold files match `pipeline/model/data/reactions.csv` (`y_barrier` = barrier(i) − barrier(j), bit
for bit), `metrics.csv` matches the fold files (n and MAE of `all`), and the baseline `eval_report.json`
matches its `metrics.csv` and the current `pipeline/model/data` tables and covers the same number of pairs. Pearson r is
recomputed here rather than compared, since `np.corrcoef` depends on the BLAS of the environment.

## Outputs (`--out`, default `$PAIRGNN_WORK/figures`)

`figure.png` (300 dpi), `figure.pdf`, `figure.csv` (plotted numbers), `figure_points.parquet` (parity points) and
`figure.json` (inputs and outputs with sha256, versions); `--name` changes the stem. Files are written atomically.

## Run

On a compute node, after the pairgnn CV + `evaluate.py` and the baseline `eval` job (minutes, 2 cores):

```bash
sbatch --dependency=afterok:<evaluate job>:<baseline eval job> \
       --export=ALL,PAIRGNN_SCRATCH=<CV scratch> pipeline/figures/run.slurm [make_figure.py options]
```

`PAIRGNN_SCRATCH` is required: pass the same fresh folder to `train_cv.py`, `evaluate.py` and this job, because
`train_cv.py` reuses fold files it finds there. Environment: `PY_RDKIT` (numpy, pandas, pyarrow, matplotlib; conda env
`reactot` in `run.slurm`).
