#!/usr/bin/env python3
"""Train ablation units (one unit = one model, the full model or a variant, x one outer fold).

    python ablation/train_units.py --variant full --fold 0     one unit (--variant full or 1 .. 6)
    python ablation/train_units.py --shard 3/10                every 10th of the 35 units starting at the 4th
    python ablation/train_units.py --shard-from-array 10       the shard of $SLURM_ARRAY_TASK_ID

Inputs: --data (default pipeline/model/data), --tokens (default $PAIRGNN_TOKENS, else work/tokens).
Outputs in --out/units (default --out $ABLATION_OUT, else work/ablation): <MODEL>__f<k>.parquet (test pairs),
<MODEL>__f<k>_self.parquet, <MODEL>__f<k>.json and the fit cache <MODEL>__f<k>/. Finished units and fits are skipped; a unit
that fails does not stop the others (exit 1 at the end).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import variants as A  # noqa: E402
from data import Dataset  # noqa: E402
from training import DEVICE, run_unit  # noqa: E402

# the models with the full grid first, so that --shard i/10 spreads the long units evenly
UNITS = [(variant, k) for variant in (A.FULL, "3", "4", "5", "6", "1", "2") for k in range(A.N_FOLDS)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(A.VARIANTS))
    ap.add_argument("--fold", type=int, choices=range(A.N_FOLDS))
    ap.add_argument("--shard", help="i/n")
    ap.add_argument("--shard-from-array", type=int, metavar="N")
    ap.add_argument("--data", type=Path, default=REPO / "pipeline" / "model" / "data")
    ap.add_argument("--tokens", type=Path, default=Path(os.environ.get("PAIRGNN_TOKENS", REPO / "work" / "tokens")))
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("ABLATION_OUT", REPO / "work" / "ablation")))
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()
    if args.shard_from_array:
        args.shard = f"{os.environ['SLURM_ARRAY_TASK_ID']}/{args.shard_from_array}"
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        units = UNITS[i::n]
    elif args.variant and args.fold is not None:
        units = [(args.variant, args.fold)]
    else:
        ap.error("--variant and --fold, or --shard")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"device {DEVICE}; units {[f'{a}__f{k}' for a, k in units]}", flush=True)
    data = Dataset(args.data, args.tokens)
    failed = []
    for variant, k in units:
        try:
            record = run_unit(data, variant, k, args.out / "units", log_every=args.log_every)
        except Exception as error:
            print(f"{variant}__f{k} FAILED: {error!r}", flush=True)
            failed.append(f"{variant}__f{k}")
            continue
        print(f"{record['unit']}: cell {record['cell']}, {record['best_epoch']} epochs, "
              f"{record['wall_seconds'] / 3600:.2f} h", flush=True)
    if failed:
        print(f"failed units: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
