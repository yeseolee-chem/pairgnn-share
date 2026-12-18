# Stage `figures`: our model vs the baseline

`make_figure.py` draws one two-panel figure from the outputs of the model and baseline stages:

- **a**: MAE of the pair differences y_ij (kcal/mol) for Strain, Interaction, Solvation and Barrier, "Our model"
  (orange) vs "Baseline model" (blue), with core-bootstrap 95 % intervals, on every within-family test pair (set `all`
  of `pipeline/model/scripts/evaluate.py`, and of `pipeline/baseline/evaluate_baseline.py`; 275,303 pairs in
  the released run).
- **b**: 2 × 2 parity plots (DFT y_ij vs predicted ŷ_ij) of our model on the same pairs, points coloured by local
  point density (a 60 × 60 grid per plot), with the MAE and Pearson r in the upper-left corner of each plot.

The style (font, colours, bar geometry, default size 7.0 × 3.6 in at 9 pt) is defined in `make_figure.py` (`style()`
and the constants at the top). The stage has no vendored code and uses no upstream data. The figure of the released
run is in `pipeline/results/figure/`.

## Inputs

| input | written by | default |
|---|---|---|
| `fold<k>.parquet`, `fold<k>.json`, `metrics.csv` | `pipeline/model/scripts/train_cv.py`, `evaluate.py` | `--cv $PAIRGNN_SCRATCH/cv`, `--metrics <cv>/metrics.csv` |
| `metrics.csv`, `eval_report.json` | `pipeline/baseline/evaluate_baseline.py` | `--baseline-eval $PAIRGNN_WORK/baseline/eval` |
| `reactions.csv` | `pipeline/tables/make_tables.py` | `pipeline/model/data/` |

The pair set is imported from `evaluate.py` (`pair_sets`). Before drawing, the script stops (exit 3, or exit 2 for a
missing input) unless:

- the fold files match `pipeline/model/data/reactions.csv` (`y_barrier` = barrier(i) − barrier(j), bit for bit);
- `metrics.csv` of our model matches the fold files (n and MAE of set `all`, compared exactly);
- the baseline `metrics.csv` is the file whose sha256 `eval_report.json` recorded, the tables recorded there are
  unchanged in `pipeline/model/data`, and the baseline covers the same number of pairs.

Pearson r is recomputed here from the parity points and not compared with `metrics.csv`, since the result of
`np.corrcoef` can depend on the BLAS library of the environment.

## Outputs (`--out`, default `$PAIRGNN_WORK/figures`)

`figure.png` (300 dpi), `figure.pdf`, `figure.csv` (the plotted numbers), `figure_points.parquet` (the parity points)
and `figure.json` (inputs and outputs with sha256, package versions); `--name` changes the file stem. The background is
transparent unless `--opaque` is given; `--figsize` and `--size` change the size and the font size. Files are written
atomically.

## Run

On a compute node, after the pair GNN cross-validation with `evaluate.py` and after the baseline `eval` job (minutes,
2 cores):

```bash
sbatch --dependency=afterok:<evaluate job>:<baseline eval job> \
       --export=ALL,PAIRGNN_SCRATCH=<CV scratch> pipeline/figures/run.slurm [make_figure.py options]
```

`PAIRGNN_SCRATCH` is required: pass the same fresh folder to `train_cv.py`, `evaluate.py` and this job, because
`train_cv.py` reuses fold files it finds there. `PAIRGNN_WORK` and `PAIRGNN_SHARE` (the repository) are optional.

## Environment

`PY_RDKIT` (numpy, pandas, pyarrow, matplotlib; versions in `pipeline/envs/rdkit.txt`). `run.slurm` calls the
interpreter given in its `PY` line (`/path/to/work/pgshare_env/rdkit/bin/python`); adapt that line, and the partition
and the log folder (`/path/to/work/pgshare_verify`, which must exist) in the `#SBATCH` lines, to your cluster.
