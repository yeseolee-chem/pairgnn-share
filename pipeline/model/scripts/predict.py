#!/usr/bin/env python3
"""Predict y_ij (strain, inter, solv, barrier; kcal/mol) for pairs of reactions with saved networks.

    python pipeline/model/scripts/predict.py --models 'DIR/final_seed*.pt' --tokens TOKEN_DIR --pairs pairs.csv --out out.csv

pairs.csv has the columns pair_id, i_rxn, j_rxn (two reactions of one family). Every reaction needs its token file
<rxn_id>.npz in TOKEN_DIR, made by the same xTB pipeline as the training tokens. The prediction is the mean of the
given networks (the five seeds); sd_<target> is their standard deviation. barrier = strain + inter + solv.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairgnn import constants as K  # noqa: E402
from pairgnn.data import Reactions  # noqa: E402
from pairgnn.model import predict  # noqa: E402
from pairgnn.training import DEVICE, load_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True, help="glob of the model files to average")
    parser.add_argument("--tokens", type=Path, default=K.TOKENS, help="directory of <rxn_id>.npz token files")
    parser.add_argument("--pairs", type=Path, required=True, help="csv with pair_id, i_rxn, j_rxn")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(glob.glob(args.models))
    if not files:
        raise SystemExit(f"no model files match {args.models}")
    pairs = pd.read_csv(args.pairs)
    reactions = Reactions(set(pairs.i_rxn) | set(pairs.j_rxn), args.tokens)
    rows_i = np.array([reactions.row_of[int(r)] for r in pairs.i_rxn])
    rows_j = np.array([reactions.row_of[int(r)] for r in pairs.j_rxn])
    per_network = []
    for path in files:
        model, scaler, _ = load_model(Path(path), DEVICE)
        tensors = scaler.tensors(reactions, DEVICE)                 # each network standardises with its own statistics
        per_network.append(predict(model, scaler.target_scale, tensors, rows_i, rows_j))
    stacked = np.stack(per_network)                                 # [networks, pairs, 4]
    out = pairs[["pair_id", "i_rxn", "j_rxn"]].copy()
    for t, target in enumerate(K.TARGETS):
        out[target] = stacked[:, :, t].mean(0)
    for t, target in enumerate(K.TARGETS):
        out[f"sd_{target}"] = stacked[:, :, t].std(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} pairs predicted with {len(files)} networks -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
