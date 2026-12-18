#!/usr/bin/env python3
"""Cross-validation of one outer fold: grid search on the inner split, five seeds, predictions of the test pairs.

    python pipeline/model/scripts/train_cv.py --fold 0 [--out DIR]     GPU, a few hours per fold
    python pipeline/model/scripts/train_cv.py --array                  fold = $SLURM_ARRAY_TASK_ID
    python pipeline/model/scripts/train_cv.py --smoke                  tiny CPU run (fold 4, a few hundred reactions, 2 epochs)

Writes into DIR (default $PAIRGNN_SCRATCH/cv): fold<k>_tune<c>.json (one per grid cell, with the epoch curve),
fold<k>_seed<m>.pt / .npy / .json (network, its test predictions, summary), fold<k>.parquet (test predictions, mean of
the seeds, one row per pair) and fold<k>.json (the record). Finished parts are skipped when the same command is
submitted again.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairgnn import constants as K  # noqa: E402
from pairgnn.data import Dataset, Fold  # noqa: E402
from pairgnn.training import DEVICE, run_fold  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fold", type=int, choices=range(K.N_FOLDS))
    parser.add_argument("--array", action="store_true", help="fold = $SLURM_ARRAY_TASK_ID")
    parser.add_argument("--smoke", action="store_true", help="tiny run into $PAIRGNN_SCRATCH/smoke")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    if args.array:
        args.fold = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if args.smoke:
        args.fold = K.N_FOLDS - 1
    if args.fold is None:
        parser.error("--fold, --array or --smoke")
    print(f"[pairgnn] fold {args.fold}, device {DEVICE}", flush=True)
    dataset = Dataset()
    split = dataset.fold(args.fold)
    if args.smoke:
        split = Fold(split.k, split.train[:500], split.test[:200], split.inner_train[:400], split.inner_val[:200])
        record = run_fold(dataset, split, args.out or K.SCRATCH / "smoke", grid=[K.GRID[0]], seeds=K.FINAL_SEEDS[:2],
                          n_epochs=2, log_every=1)
    else:
        record = run_fold(dataset, split, args.out or K.SCRATCH / "cv", log_every=args.log_every)
    print(f"fold {args.fold}: cell {record['chosen']['cell']}, {record['chosen']['best_epoch']} epochs, "
          f"{record['n_pairs']['test']} test pairs, {record['seconds'] / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
