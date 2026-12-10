#!/usr/bin/env python3
"""Counts that the slides and the paper quote, computed from the committed tables only (no tokens, no GPU).

    python pipeline/model/scripts/table_facts.py [--data pipeline/model/data] [--out facts.json]

    pairs_all                 |P| = every within-family pair (i < j) of the reactions in reactions.csv
    pairs_test_by_fold        pairs among the test reactions of fold k (k = 0 .. 4); their sum is the evaluated set
    pairs_train_only          pairs that are never a test pair (cores with fold = -1, and pairs across folds do not
                              exist because a family never spans two cores)
    reactions_in_two_families reactions listed in two families (R1 = R2 = H), so Phi(i) is not a function
    closure_reaction_max      max_i |dE‡_i - sum_c e_i,c|            (checked against CLOSURE_TOL in data.py)
    closure_pair_max          max_(i,j) |y^bar_ij - sum_c y_ij,c|     (bounded by 2 x CLOSURE_TOL, not by CLOSURE_TOL)
    closure_pairs_over_tol    number of pairs whose closure exceeds CLOSURE_TOL
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairgnn import constants as K  # noqa: E402
from pairgnn.data import pair_targets, read_families, read_reactions, within_family_pairs  # noqa: E402


def table_facts(data_dir: Path = K.DATA) -> dict:
    table = read_reactions(Path(data_dir) / "reactions.csv")
    families = read_families(Path(data_dir) / "families.csv")
    pairs = within_family_pairs(families, table.index)
    by_fold = {k: int(len(within_family_pairs(families, table.index[table["fold"] == k]))) for k in range(K.N_FOLDS)}
    y = pair_targets(table, pairs)                                   # [n, 4]: strain, inter, solv, barrier
    pair_closure = np.abs(y[:, -1] - y[:, :len(K.CHANNELS)].sum(1))
    reaction_closure = np.abs(table["barrier"].to_numpy() - table[list(K.CHANNELS)].to_numpy().sum(1))
    members = np.concatenate(list(families.values()))
    _, counts = np.unique(members, return_counts=True)
    return dict(reactions=int(len(table)), families=int(len(families)), pairs_all=int(len(pairs)),
                pairs_test_by_fold=by_fold, pairs_test_total=int(sum(by_fold.values())),
                pairs_train_only=int(len(pairs) - sum(by_fold.values())),
                reactions_in_two_families=int((counts >= 2).sum()),
                closure_tol=K.CLOSURE_TOL, closure_reaction_max=float(reaction_closure.max()),
                closure_pair_max=float(pair_closure.max()),
                closure_pairs_over_tol=int((pair_closure > K.CLOSURE_TOL).sum()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=K.DATA)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    facts = table_facts(args.data)
    text = json.dumps(facts, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
