# ablation: the pair GNN with one component removed

Six variants of the pair GNN of `pipeline/model` (the full model, `full`) each remove or replace one component. All
seven models are trained with the same procedure and the variants are compared with the full model. The code in this
folder runs the training, the evaluation and the figure on its own. Its inputs are `reactions.csv`, `families.csv` and
`cores.csv` of `pipeline/model/data/` and the token files of `upstream_data/tokens/`.

## Variants

| variant | change | full model | variant |
|---|---|---|---|
| 1 | atom graph removed | atoms + bonds + 138 global features | 173 global features only |
| 2 | message passing removed | L ∈ {4, 6} message-passing layers | L = 0 |
| 3 | global features removed | r_i contains x^g_i | r_i without x^g_i |
| 4 | antisymmetric form removed | ½ [Ψ(r_i ‖ r_j) − Ψ(r_j ‖ r_i)] | Ψ(r_i ‖ r_j) |
| 5 | difference of per-reaction scores | both reactions enter one head | ψ(r_i) − ψ(r_j) |
| 6 | barrier term removed from the loss | three channels + barrier | three channels only |

The variants are defined in `variants.py` (`VARIANTS`); the symbols are those of `pipeline/model/README.md`. The full
model and variants 2-6 read the same inputs as `pipeline/model` (10 numeric atom columns, 138 global features).
Variant 1 reads 173 global features: without the atom graph, the 35 global features that the full model receives
through the atom and bond paths stay in (only the 9 linear combinations are removed), so variant 1 differs from the
full model by the atom graph alone. The four targets are the three channels strain, inter and solv and the barrier;
the predicted barrier is the sum of the three predicted channels.

## Procedure (all models; for `full` it is the procedure of `pipeline/model`)

- Outer cross-validation over cores with 5 folds (`fold` in `reactions.csv`). For each test fold k the cores marked
  in `val_f<k>` of `cores.csv` are the inner validation set, and the grid {4, 6} layers × {64, 128} width is searched
  (variants 1 and 2: width only). Each grid setting is trained once on the inner training reactions, with early
  stopping on the mean standardised MAE of the four targets over the validation pairs (patience 30, at most 300
  epochs; the best weights are kept).
- The setting with the lowest validation error and its number of epochs are used to train five networks on all
  training reactions of the fold, with the seeds `SEED` + 0, …, 4 (`SEED` in `variants.py`). The test predictions are
  the mean of the five networks.
- Training pairs are the within-family pairs of the training reactions; each epoch draws, without replacement, as many
  of them as there are training reactions. The target scale is the standard deviation of the training-pair targets;
  the numeric atom features are z-scored over the atoms of the training reactions and the global features over the
  training reactions. AdamW (learning rate 10⁻³, weight decay 10⁻⁴), batch 64, cosine learning-rate schedule over 300
  epochs, dropout 0.1. The loss is the mean, over the pairs of a batch, of the terms |ŷ_c − y_c| / s_c of the three
  channels and the barrier term |Σ_c ŷ_c − y^bar| / s^bar (variant 6: the three channel terms only).
- Comparison (`evaluate.py`) over every within-family test pair of the five folds: d = MAE(variant) − MAE(full model)
  with a 95 % interval and a two-sided p from 2,000 core-bootstrap resamples (seed `BOOT_SEED`), Holm correction over
  the four targets of each variant. In the figure, * marks Holm p < 0.05.
- Consistency of the predictions f: |f(i, j) + f(j, i)| over the test pairs, |f(i, i)| over the test reactions and
  |f(x, z) − f(x, y) − f(y, z)| over up to 20,000 random triplets of same-family test reactions per fold (seed
  `TRIPLET_SEED` + fold; both seeds in `evaluate.py`).

## Running

```bash
mkdir -p work/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C work/tokens
python ablation/train_units.py --shard 0/1      # all 35 units (full model + 6 variants, × 5 folds), GPU
python ablation/evaluate.py
python ablation/make_figure.py
```

One unit is `--variant 3 --fold 0` (the full model: `--variant full`); `--shard i/n` runs every n-th unit, starting at
unit i (counted from 0). Finished units and fits are skipped, so an interrupted run can simply be started again; a unit
that fails does not stop the others (exit code 1 at the end). The token folder is `--tokens`, else `$PAIRGNN_TOKENS`,
else `work/tokens`.

On a Slurm cluster, `bash ablation/submit_slurm.sh` submits the 35 units as 10 GPU array tasks
(`ablation/jobs/train.slurm`) and, after them, the evaluation and the figure (`ablation/jobs/evaluate.slurm`): 11 tasks
in total (`AFTER=<jobid>` makes the training wait for that job). Paths and Python interpreters come from
`ABLATION_OUT`, `PAIRGNN_TOKENS`, `PY_PAIRGNN` and `PY_FIGURES`; adapt the partition names (`-p`) and the queue-size
check of the script (20 tasks) to your cluster. Packages: `requirements.txt` (Python 3.11; matplotlib only for
`make_figure.py`). Unit tests on synthetic inputs (CPU): `python ablation/tests/test_ablation.py`.

## Outputs

Written to `work/ablation` (changed with `ABLATION_OUT` or `--out`):

| file | content |
|---|---|
| `units/<variant>__f<k>.parquet` | test pairs of fold k: targets `y_*`, predictions `yhat_*` (mean of the five networks), their standard deviation over the seeds `sd_*` and the predictions for the reversed pair `rev_*` (`full__f<k>` = full model) |
| `units/<variant>__f<k>_self.parquet` | f(i, i) of the test reactions (`self_*`) |
| `units/<variant>__f<k>.json` | chosen setting, number of epochs, grid results, training times, pair counts, GPU and torch version |
| `units/<variant>__f<k>/` | cache of the finished fits (grid settings and final networks), used to resume |
| `results/comparison.csv` | per variant and target: MAE of both models, d, 95 % interval, p, Holm p, verdict, r = d / MAE(full model) with its interval, and `equivalent` (upper bound of r ≤ 5 % on all four targets) |
| `results/full_model.csv` | MAE of the full model with its interval, and the MAE of predicting zero |
| `results/consistency.csv` | antisymmetry, f(i, i) and transitivity violations per model and target (mean, 95th percentile, maximum; kcal/mol) |
| `results/figure.png`, `figure.pdf`, `table.csv` | the figure and the values it shows |

`ablation/results/` holds the results of a run of this code: the `results/` files above and, for each of the 35 units,
`units/*.parquet`, `*_self.parquet` and `*.json` (the fit caches are not included).
