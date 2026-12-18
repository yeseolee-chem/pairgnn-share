# results

Outputs of one complete run of this repository's code on a Slurm cluster, from the raw data to the figure. They can be
regenerated with the commands in `pipeline/README.md` and serve as the reference that a rerun is compared with.

| folder | files | written by |
|---|---|---|
| `figure/` | `figure.png`, `figure.pdf` (the figure), `figure.csv` (the plotted numbers), `figure.json` (inputs and outputs with sha256, versions), `figure_points.parquet` (parity points) | `pipeline/figures/make_figure.py` |
| `model_cv/` | `fold<k>.json` (per fold: grid-search results, chosen cell and epoch count), `fold<k>.parquet` (test-pair predictions), `metrics.csv` (MAE, 95 % CI, r) | `pipeline/model/scripts/train_cv.py`, `evaluate.py` |
| `model_final/` | `final_seed<m>.pt` (the 5 networks trained on all reactions), `final_seed<m>.json` (summary per seed), `final.json` (setting, counts, environment) | `pipeline/model/scripts/train_final.py` |
| `baseline/` | `metrics.csv` (MAE, 95 % CI, r), `predictions.parquet` (test-pair predictions) | `pipeline/baseline/evaluate_baseline.py` |

## Summary (core 5-fold CV, MAE of the pair differences ΔΔ in kcal/mol, brackets: core-bootstrap 95 % interval)

| pair set | n | model | strain | inter | solv | barrier |
|---|---|---|---|---|---|---|
| every within-family test pair | 275,303 | pair GNN | 0.942 [0.841, 1.042] | 0.864 [0.765, 0.963] | 0.711 [0.619, 0.795] | 0.904 [0.793, 1.011] |
| | | baseline | 1.175 [1.078, 1.274] | 1.065 [0.969, 1.158] | 0.906 [0.809, 0.998] | 1.154 [1.046, 1.264] |

The intervals come from 2,000 resamples of the 44 test cores. baseline = Espley-type model (strain, solv: SVR;
inter, barrier: NN4). The five final networks have 6 message-passing layers of width 64 and are trained for 97
epochs on 8,591 reactions and 277,182 within-family pairs (`model_final/final.json`).

For the pair GNN, folds 0–2 of the cross-validation ran on an NVIDIA GeForce RTX 3090 and folds 3 and 4 on an NVIDIA
A10; the final training ran on an A10 (`environment` in `fold<k>.json` and `final.json`). With the same seed, a
different GPU type can change the last digits slightly.
