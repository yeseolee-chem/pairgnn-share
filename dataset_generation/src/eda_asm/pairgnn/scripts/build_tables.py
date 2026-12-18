#!/usr/bin/env python3
"""Build the tables of pairgnn/data from the files of the earlier experiments, or check the committed ones.

    python pairgnn/scripts/build_tables.py --check [--compare-pools DIR]   rebuild in memory, compare with data/*.csv
    python pairgnn/scripts/build_tables.py --write                         (re)write data/*.csv

Sources (paths relative to the repository)
    analysis/gnn3r2/results/F_pairs_r.csv          reference pairs of the earlier model: the reaction set, the family
                                                   key (dipole, skeleton, series, cfg, orient, face, c3), core, pos
    analysis/gnn3r2/results/S_folds_r.csv          in_P_main of each reference pair
    analysis/gnn3r2/results/splits/T1__f<k>.json   outer fold k: train / test / inner_train / inner_val pair lists
    analysis/espb/results/P_reactions.csv          the nine DFT terms, the barrier and the fold of every reaction
    analysis/g2r/results/lf/fu2_lf/T_manifest.csv  token files: n_atoms and sha256
    analysis/g2r/results/lf/fu2_lf/T_report.json   the names of the 182 global features

Outputs (pairgnn/data)
    reactions.csv        rxn_id, job_id, core, fold, d1 d2 elst pauli oi disp ghost cpcm cds, barrier
    families.csv         family, rxn_id
    cores.csv            core, fold, n_reactions, val_f0 .. val_f4
    reference_pairs.csv  pair_id, ref_kind, a_rxn, b_rxn, core, pos, in_P_main   (evaluation subsets only)
    tokens.csv           rxn_id, n_atoms, sha256
    global_features.csv  k, name, block (the blocks of GLOBAL_BLOCKS)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from pairgnn import constants as K  # noqa: E402
from pairgnn.channels import to_channels  # noqa: E402
from pairgnn.data import pair_targets, read_reactions, within_family_pairs  # noqa: E402

REPO = PACKAGE.parent
GR2 = REPO / "analysis" / "gnn3r2" / "results"
P_REACTIONS = REPO / "analysis" / "espb" / "results" / "P_reactions.csv"
G2R = REPO / "analysis" / "g2r" / "results" / "lf" / "fu2_lf"
FAMILY_KEY = ("dipole", "skeleton", "series", "cfg", "orient", "face", "c3")
LABEL_SOURCE = {"d1": "d1_kcal", "d2": "d2_kcal", "elst": "elst_dft", "pauli": "pauli_dft", "oi": "oi_dft",
                "disp": "disp_dft", "ghost": "bsse_shift_kcal", "cpcm": "cpcm_dft", "cds": "cds_dft",
                "barrier": "barrier_kcal"}
#: the blocks of the 182 global features in file order: label, number of columns
GLOBAL_BLOCKS = (("E73 distance", 11), ("E73 mulliken", 15), ("E73 wiberg", 15), ("E73 energy", 5),
                 ("E73 channel", 8), ("E73 aux", 19), ("B1 orbital overlap", 21), ("B2 contact geometry", 23),
                 ("B3 multipole", 7), ("B4 reactivity", 39), ("B5 distance scan", 16), ("B6 TS vibration", 3))
EXPECTED = dict(reactions=8594, families=182, pairs=277374, cores=50)
FILES = ("reactions.csv", "families.csv", "cores.csv", "reference_pairs.csv", "tokens.csv", "global_features.csv")


def family_key(pairs: pd.DataFrame) -> pd.Series:
    parts = [pairs[c].fillna("").astype(str) for c in FAMILY_KEY]
    key = parts[0]
    for part in parts[1:]:
        key = key + "/" + part
    return key


def build() -> tuple[dict, dict]:
    """-> ({file name: DataFrame}, info)"""
    pairs = pd.read_csv(GR2 / "F_pairs_r.csv", dtype={"pair_id": str})
    attributes = pd.read_csv(GR2 / "S_folds_r.csv", dtype={"pair_id": str})
    per_reaction = pd.read_csv(P_REACTIONS).set_index("rxn_id").sort_index()
    reactions = sorted({int(r) for r in pd.concat([pairs.a_rxn, pairs.b_rxn])})
    missing = sorted(set(reactions) - set(per_reaction.index))
    if missing:
        raise SystemExit(f"{len(missing)} reactions without a P_reactions.csv row: {missing[:5]}")
    source = per_reaction.loc[reactions]
    table = pd.DataFrame(dict(rxn_id=source.index.to_numpy(int), job_id=source.job_id.to_numpy(str),
                              core=source.core.to_numpy(str), fold=source.fold_T1.to_numpy(int)))
    for name, column in LABEL_SOURCE.items():
        table[name] = source[column].to_numpy(float)
    e = to_channels(table[list(K.LABELS)].to_numpy())
    channel_gap = float(np.abs(e - source[list(K.CHANNELS)].to_numpy(float)).max())
    # families
    key = family_key(pairs)
    membership = pd.concat([pd.DataFrame(dict(family=key, rxn_id=pairs.a_rxn.astype(int))),
                            pd.DataFrame(dict(family=key, rxn_id=pairs.b_rxn.astype(int)))], ignore_index=True)
    membership = membership.drop_duplicates().sort_values(["family", "rxn_id"], kind="mergesort").reset_index(drop=True)
    families = {f: np.sort(g.rxn_id.to_numpy(int)) for f, g in membership.groupby("family", sort=True)}
    # cores and the inner splits of the five folds
    core_of = dict(zip(table.rxn_id, table.core))
    fold_of = dict(zip(table.rxn_id, table.fold))
    cores = table.groupby("core").agg(fold=("fold", "first"), n_reactions=("rxn_id", "size"))
    if table.groupby("core").fold.nunique().max() != 1:
        raise SystemExit("a core spans two folds")
    ends = {q: (int(a), int(b)) for q, a, b in zip(pairs.pair_id, pairs.a_rxn, pairs.b_rxn)}
    fold_counts = {}
    for k in range(K.N_FOLDS):
        unit = json.loads((GR2 / "splits" / f"T1__f{k}.json").read_text())
        sets = {name: {r for q in unit[name] for r in ends[q]} for name in ("train", "test", "inner_train", "inner_val")}
        if sets["train"] != {r for r, f in fold_of.items() if f != k} or sets["test"] != {r for r, f in fold_of.items() if f == k}:
            raise SystemExit(f"fold {k}: the split file and the fold column disagree")
        if sets["inner_train"] | sets["inner_val"] != sets["train"] or sets["inner_train"] & sets["inner_val"]:
            raise SystemExit(f"fold {k}: inner lists do not partition the training reactions")
        val_cores = {core_of[r] for r in sets["inner_val"]}
        if {r for r in sets["train"] if core_of[r] in val_cores} != sets["inner_val"]:
            raise SystemExit(f"fold {k}: the inner validation set is not a whole number of cores")
        cores[f"val_f{k}"] = cores.index.isin(sorted(val_cores))
        fold_counts[k] = dict(train=len(sets["train"]), test=len(sets["test"]), inner_train=len(sets["inner_train"]),
                              inner_val=len(sets["inner_val"]), val_cores=len(val_cores))
    # reference pairs (evaluation subsets), token manifest, global feature names and blocks
    reference = pairs[["pair_id", "ref_kind", "a_rxn", "b_rxn", "core", "pos"]].merge(
        attributes[["pair_id", "in_P_main"]], on="pair_id", how="left", validate="1:1")
    manifest = pd.read_csv(G2R / "T_manifest.csv").set_index("rxn_id").loc[reactions]
    tokens = pd.DataFrame(dict(rxn_id=reactions, n_atoms=manifest.n_atoms.to_numpy(int), sha256=manifest.sha256.to_numpy(str)))
    report = json.loads((G2R / "T_report.json").read_text())
    layout_ok = (tuple(int(z) for z in report["elements"]) == K.ELEMENTS and tuple(report["bin_cols"]) == K.FLAG_COLUMNS
                 and tuple(report["num_cols"]) == K.NUMERIC_COLUMNS)
    if not layout_ok:
        raise SystemExit("the token layout of T_report.json differs from constants.ELEMENTS / FLAG_COLUMNS / NUMERIC_COLUMNS")
    names = report["glob_cols"]
    blocks = [label for label, count in GLOBAL_BLOCKS for _ in range(count)]
    if len(names) != K.N_GLOBAL or len(blocks) != K.N_GLOBAL:
        raise SystemExit(f"{len(names)} global feature names, {len(blocks)} block entries; expected {K.N_GLOBAL}")
    global_features = pd.DataFrame(dict(k=np.arange(1, len(names) + 1), name=names, block=blocks))
    tables = {"reactions.csv": table, "families.csv": membership, "cores.csv": cores.reset_index(),
              "reference_pairs.csv": reference, "tokens.csv": tokens, "global_features.csv": global_features}
    counts = dict(reactions=len(table), families=len(families), pairs=len(within_family_pairs(families, reactions)),
                  cores=len(cores))
    info = dict(counts=counts, expected=EXPECTED, reactions_in_two_families=int((membership.groupby("rxn_id").size() >= 2).sum()),
                channel_gap_vs_P_reactions=channel_gap, folds=fold_counts, families=families, reactions=reactions,
                ok=bool(counts == EXPECTED and channel_gap <= 1e-9 and not reference.in_P_main.isna().any()))
    return tables, info


def compare_pools(pool_dir: Path, families: dict) -> int:
    """The pairs and targets of every fold must equal the ablation pool tables fam_<train|test>_f<k>.parquet
    (a_rxn, b_rxn, strain, inter, solv, barrier)."""
    table = read_reactions(K.DATA / "reactions.csv")
    worst = 0.0
    for k in range(K.N_FOLDS):
        for kind, ids in (("train", table.index[table.fold != k]), ("test", table.index[table.fold == k])):
            mine = within_family_pairs(families, ids)
            other = pd.read_parquet(pool_dir / f"fam_{kind}_f{k}.parquet")
            same = np.array_equal(mine, other[["a_rxn", "b_rxn"]].to_numpy(int))
            gap = float(np.abs(pair_targets(table, mine) - other[list(K.TARGETS)].to_numpy(float)).max()) if same else float("inf")
            worst = max(worst, gap)
            print(f"fold {k} {kind}: {len(mine)} pairs, same pairs {same}, max |target difference| {gap:.2e}")
    print(f"pool comparison: {'PASS' if worst <= 1e-9 else 'FAIL'} (max difference {worst:.2e})")
    return 0 if worst <= 1e-9 else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare the rebuilt tables with data/*.csv (default)")
    mode.add_argument("--write", action="store_true", help="write data/*.csv")
    parser.add_argument("--compare-pools", type=Path, default=None,
                        help="abl3 P/ directory with fam_<train|test>_f<k>.parquet to compare the fold pairs with")
    args = parser.parse_args()
    tables, info = build()
    print(json.dumps({k: v for k, v in info.items() if k not in ("families", "reactions")}, indent=1))
    if not info["ok"]:
        raise SystemExit("counts differ from the expected values")
    status = 0
    if args.write:
        K.DATA.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(K.DATA / name, index=False)
        print(f"written: {list(tables)}")
    else:
        for name, frame in tables.items():
            path = K.DATA / name
            rebuilt = pd.read_csv(io.StringIO(frame.to_csv(index=False)))
            same = path.is_file() and rebuilt.equals(pd.read_csv(path))
            print(f"{name}: {'same as committed' if same else 'DIFFERS from the committed file'}")
            status = status or (0 if same else 3)
        print(f"table check: {'PASS' if status == 0 else 'FAIL'}")
    if args.compare_pools is not None:
        if args.compare_pools.is_dir():
            status = status or compare_pools(args.compare_pools, info["families"])
        else:
            print(f"--compare-pools: {args.compare_pools} does not exist; skipped")
    return status


if __name__ == "__main__":
    sys.exit(main())
