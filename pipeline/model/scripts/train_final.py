#!/usr/bin/env python3
"""The final networks: the cell chosen by the five folds, trained on every reaction with five seeds.

    python pipeline/model/scripts/train_final.py --cv DIR [--out DIR] [--dry-run]

Setting = the cell most folds chose (ties: lower mean tuning error, then grid order) and the median of the five best
epoch counts. Writes final_seed<m>.pt and final.json into --out (default $PAIRGNN_SCRATCH/final).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairgnn import constants as K  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv", type=Path, default=K.SCRATCH / "cv", help="directory with fold0.json .. fold4.json")
    parser.add_argument("--out", type=Path, default=K.SCRATCH / "final")
    parser.add_argument("--dry-run", action="store_true", help="print the setting and stop")
    args = parser.parse_args()
    from pairgnn.training import choose_final_setting
    records = []
    for k in range(K.N_FOLDS):
        path = args.cv / f"fold{k}.json"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        records.append(json.loads(path.read_text()))
    setting = choose_final_setting(records)
    print(json.dumps(setting, indent=1))
    if args.dry_run:
        return 0
    from pairgnn.data import Dataset
    from pairgnn.training import train_final
    report = train_final(Dataset(), setting, args.out)
    print(f"final: {report['n_reactions']} reactions, {report['n_pairs']} pairs, files in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
