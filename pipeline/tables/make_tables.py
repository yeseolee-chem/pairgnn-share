#!/usr/bin/env python3
"""Pipeline stage tables: the dataset definition + labels_d1_cr2.json -> the tables of pipeline/model/data.

    python pipeline/tables/make_tables.py [--labels FILE] [--geometries DIR] [--tokens DIR] [--out DIR]
    python pipeline/tables/make_tables.py --check [same options]     build in memory, compare byte for byte

Inputs
    --labels                labels_d1_cr2.json of stage references (default WORK/references/labels_d1_cr2.json);
                            MAKE_REFERENCES.json next to it must have rc 0, running false and the sha256 of the
                            file in `outputs`
    --geometries            <job_id>/ts.xyz of stage labels: the TS the labels were computed on
                            (default WORK/labels/geometries)
    --tokens                the token files <rxn_id>.npz, sha256 as in token_manifest.csv (default $PAIRGNN_TOKENS, else
                            <repo>/work/tokens)
    upstream_data/dataset/  reactions.csv (rxn_id, job_id, core, fold), families.csv, cores.csv, token_manifest.csv,
                            token_report.json: the fixed dataset definition
QC, before the tables
    d_label, d_input = the shorter of the two forming bonds (token edges with etype 2) in the label TS (ts.xyz) and in
    the input TS (token pos). A reaction with d_label > QC_LABEL_MIN and d_input < QC_INPUT_MAX is left out of every
    table.
Outputs (--out, default pipeline/model/data)
    reactions.csv        the definition rows of the kept reactions + d1 d2 elst pauli oi disp ghost cpcm cds barrier
                         (LABEL_SOURCE)
    families.csv         upstream_data/dataset/families.csv without the excluded members; a family left with fewer
                         than 2 members is dropped
    cores.csv            upstream_data/dataset/cores.csv with n_reactions of the kept reactions
    tokens.csv           rxn_id, n_atoms, sha256 of the token files of the kept reactions (token_manifest.csv)
    global_features.csv  k, name, block of the 182 global features of the token files (token_report.json, GLOBAL_BLOCKS)
and in WORK/tables/ (not with --check)
    qc.csv               rxn_id, job_id, core, d_label_short, d_label_long, d_input_short, d_input_long, excluded
    MAKE_TABLES.json     counts before and after the QC, the rule, the excluded reactions, sha256 of the outputs

Exit codes: 0 passed; 1 failed check, or with --check a table that differs; 2 missing input; 3 a label TS that does not
match its token file (elements or atom order, or not exactly two forming bonds).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

sys.path.insert(0, str(paths.PIPELINE / "model"))
from pairgnn import constants as K  # noqa: E402
from pairgnn.channels import to_channels  # noqa: E402

DATASET = paths.UPSTREAM / "dataset"
LABEL_SOURCE = {"d1": "d1_kcal", "d2": "d2_kcal", "elst": "elst_dft", "pauli": "pauli_dft", "oi": "oi_dft",
                "disp": "disp_dft", "ghost": "bsse_shift_kcal", "cpcm": "cpcm_dft", "cds": "cds_dft",
                "barrier": "barrier_kcal"}
#: the blocks of the 182 global features in file order: label, number of columns
GLOBAL_BLOCKS = (("E73 distance", 11), ("E73 mulliken", 15), ("E73 wiberg", 15), ("E73 energy", 5),
                 ("E73 channel", 8), ("E73 aux", 19), ("B1 orbital overlap", 21), ("B2 contact geometry", 23),
                 ("B3 multipole", 7), ("B4 reactivity", 39), ("B5 distance scan", 16), ("B6 TS vibration", 3))
#: counts of the dataset definition, before the QC
EXPECTED = dict(reactions=8594, families=182, pairs=277374, cores=50)
VAL = tuple(f"val_f{k}" for k in range(K.N_FOLDS))
# Excluded: shorter forming bond > QC_LABEL_MIN in the label TS and < QC_INPUT_MAX in the input TS (angstrom). A label
# TS whose forming bonds are both long while the input TS is a normal TS is a dissociated complex, not the TS the input
# shows.
QC_LABEL_MIN = 3.0
QC_INPUT_MAX = 2.5
QC_RULE = (f"excluded when the shorter forming bond is > {QC_LABEL_MIN} A in the label TS (ts.xyz of stage labels) "
           f"and < {QC_INPUT_MAX} A in the input TS (token pos); forming bonds = token edges with etype "
           f"{K.TOKEN_FORMING}")
QC_COLUMNS = ["rxn_id", "job_id", "core", "d_label_short", "d_label_long", "d_input_short", "d_input_long"]
SYMBOL_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "S": 16, "Cl": 17, "Br": 35}


def stop(msg: str, code: int = 1):
    print(f"make_tables: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def need(path: Path) -> Path:
    if not path.is_file():
        stop(f"missing input: {path}", 2)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path: Path, data: bytes):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def check_record(labels: Path) -> dict:
    """labels must be the labels_d1_cr2.json of a finished stage references (MAKE_REFERENCES.json next to it)."""
    record = need(labels.parent / "MAKE_REFERENCES.json")
    rec = json.loads(record.read_text())
    digest = sha256(labels)
    recorded = (rec.get("outputs") or {}).get("labels_d1_cr2.json")
    if rec.get("rc") != 0 or rec.get("running") or recorded != digest:
        stop(f"{record}: rc {rec.get('rc')}, running {rec.get('running')}, labels_d1_cr2.json recorded with sha256 "
             f"{recorded}, {labels} has {digest}: not the output of a finished stage references")
    return dict(record=str(record), labels=str(labels), labels_sha256=digest)


def read_labels(labels: Path, jobs: list) -> pd.DataFrame:
    """The LABEL_SOURCE fields of `jobs`, in that order. The values pass once through CSV text and pandas' default
    float parser, as in the build that produced the committed tables: that parser reads at most 17 digits (leading
    zeros included) and can change the last one, so many values differ from the json floats in the last digits.
    Reading the json floats directly would not reproduce the committed reactions.csv."""
    rows = json.loads(labels.read_text())
    by_job = {r["job_id"]: r for r in rows}
    if len(by_job) != len(rows):
        stop(f"{labels}: a job_id occurs twice")
    missing = [j for j in jobs if j not in by_job]
    if missing:
        stop(f"{len(missing)} reactions of the definition have no row in {labels}, first {missing[:5]}")
    try:
        values = [[float(by_job[j][field]) for field in LABEL_SOURCE.values()] for j in jobs]
    except (KeyError, TypeError, ValueError) as e:
        stop(f"{labels}: a label field is missing or not a number ({type(e).__name__}: {e})")
    frame = pd.DataFrame(values, columns=list(LABEL_SOURCE))
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)))


def read_xyz(path: Path, where: str) -> tuple[list, np.ndarray]:
    try:
        lines = path.read_text().splitlines()
        n = int(lines[0].split()[0])
        rows = [line.split() for line in lines[2:2 + n]]
        xyz = np.array([[float(v) for v in row[1:4]] for row in rows], dtype=float).reshape(-1, 3)
    except (IndexError, ValueError) as e:
        stop(f"{where}: {path} is not an xyz file ({type(e).__name__}: {e})", 3)
    if len(rows) != n or len(xyz) != n:
        stop(f"{where}: {path} announces {n} atoms and has {len(rows)} coordinate lines", 3)
    return [row[0] for row in rows], xyz


def forming_bond_qc(table: pd.DataFrame, manifest: pd.DataFrame, geometries: Path, tokens: Path) -> pd.DataFrame:
    """One row per reaction of `table`: the two forming bonds, sorted, in the label TS and in the input TS (QC_COLUMNS),
    and `excluded`."""
    rows = []
    for rxn_id, job_id, core in zip(table.rxn_id.tolist(), table.job_id.tolist(), table.core.tolist()):
        where = f"reaction {rxn_id} ({job_id})"
        token = need(tokens / f"{rxn_id}.npz")
        if sha256(token) != manifest.at[rxn_id, "sha256"]:
            stop(f"{token}: sha256 differs from {DATASET / 'token_manifest.csv'}")
        with np.load(token) as t:
            z, pos, edges, etype = (np.asarray(t[key]) for key in ("Z", "pos", "edges", "etype"))
        ts = need(geometries / job_id / "ts.xyz")
        symbols, xyz = read_xyz(ts, where)
        if [SYMBOL_Z.get(s.capitalize()) for s in symbols] != [int(v) for v in z]:
            stop(f"{where}: the elements of {ts} are not the token Z in the same order", 3)
        forming = edges[etype == K.TOKEN_FORMING].astype(int)
        if forming.shape != (2, 2):
            stop(f"{where}: {len(forming)} edges with etype {K.TOKEN_FORMING} in {token}, expected 2", 3)
        d_label = np.sort(np.linalg.norm(xyz[forming[:, 0]] - xyz[forming[:, 1]], axis=1))
        d_input = np.sort(np.linalg.norm(pos[forming[:, 0]] - pos[forming[:, 1]], axis=1))
        rows.append((rxn_id, job_id, core, *d_label.tolist(), *d_input.tolist()))
    qc = pd.DataFrame(rows, columns=QC_COLUMNS)
    qc["excluded"] = (qc.d_label_short > QC_LABEL_MIN) & (qc.d_input_short < QC_INPUT_MAX)
    return qc


def same_bytes(frame: pd.DataFrame, data: bytes, path: Path):
    """families.csv and cores.csv are written with to_csv: the definition must come back byte for byte, so that with
    no exclusion the written file equals the definition file."""
    if frame.to_csv(index=False).encode() != data:
        stop(f"{path}: to_csv does not reproduce the file byte for byte")


def count(table: pd.DataFrame, families: pd.DataFrame, cores: pd.DataFrame) -> dict:
    pairs = set()
    for _, group in families.groupby("family"):
        pairs.update(combinations(sorted(group.rxn_id.tolist()), 2))
    return dict(reactions=len(table), families=int(families.family.nunique()), pairs=len(pairs), cores=len(cores))


def build(labels: Path, geometries: Path, tokens_dir: Path) -> tuple[dict, dict, pd.DataFrame]:
    """-> ({file name: bytes}, summary, QC table)"""
    if tuple(LABEL_SOURCE) != K.LABELS + ("barrier",):
        stop(f"LABEL_SOURCE {tuple(LABEL_SOURCE)} is not constants.LABELS + barrier")
    record = check_record(labels)
    source = {name: need(DATASET / name)
              for name in ("reactions.csv", "families.csv", "cores.csv", "token_manifest.csv", "token_report.json")}

    rxn = pd.read_csv(source["reactions.csv"], dtype={"job_id": str, "core": str}, keep_default_na=False)
    if list(rxn.columns) != ["rxn_id", "job_id", "core", "fold"] or rxn.rxn_id.duplicated().any() \
            or rxn.job_id.duplicated().any():
        stop(f"{source['reactions.csv']}: columns {list(rxn.columns)}, or a duplicate rxn_id / job_id")
    rxn = rxn.sort_values("rxn_id", kind="mergesort")
    values = read_labels(labels, rxn.job_id.tolist())
    table = pd.DataFrame(dict(rxn_id=rxn.rxn_id.to_numpy(int), job_id=rxn.job_id.to_numpy(str),
                              core=rxn.core.to_numpy(str), fold=rxn.fold.to_numpy(int)))
    for name in LABEL_SOURCE:
        table[name] = values[name].to_numpy(float)
    reactions = table.rxn_id.tolist()

    families_csv = source["families.csv"].read_bytes()
    families = pd.read_csv(io.BytesIO(families_csv), dtype={"family": str}, keep_default_na=False)
    if list(families.columns) != ["family", "rxn_id"] or families.duplicated().any() \
            or set(families.rxn_id.tolist()) != set(reactions):
        stop(f"{source['families.csv']}: columns, a duplicate row, or members other than the reactions")
    same_bytes(families, families_csv, source["families.csv"])

    cores_csv = source["cores.csv"].read_bytes()
    cores = pd.read_csv(io.BytesIO(cores_csv), dtype={"core": str}, keep_default_na=False)
    if list(cores.columns) != ["core", "fold", "n_reactions", *VAL] or any(cores[v].dtype != bool for v in VAL):
        stop(f"{source['cores.csv']}: columns {list(cores.columns)}, or val_f* not True / False")
    same_bytes(cores, cores_csv, source["cores.csv"])
    if table.groupby("core").fold.nunique().max() != 1:
        stop("a core spans two folds")
    per_core = table.groupby("core").agg(fold=("fold", "first"), n_reactions=("rxn_id", "size"))
    if not cores.set_index("core")[["fold", "n_reactions"]].sort_index().equals(per_core):
        stop(f"{source['cores.csv']}: cores, fold or n_reactions differ from the reactions")
    if any((cores[v] & (cores.fold == k)).any() for k, v in enumerate(VAL)):
        stop(f"{source['cores.csv']}: an inner-validation core of fold k is a test core of fold k")

    manifest = pd.read_csv(source["token_manifest.csv"], dtype={"sha256": str}).set_index("rxn_id")
    missing = sorted(set(reactions) - set(manifest.index.tolist()))
    if missing:
        stop(f"{source['token_manifest.csv']}: no token file for {len(missing)} reactions, first {missing[:5]}")

    report = json.loads(source["token_report.json"].read_text())
    if (tuple(int(z) for z in report["elements"]) != K.ELEMENTS or tuple(report["bin_cols"]) != K.FLAG_COLUMNS
            or tuple(report["num_cols"]) != K.TOKEN_NUMERIC_COLUMNS):
        stop("the token layout of token_report.json differs from constants.ELEMENTS / FLAG_COLUMNS / "
             "TOKEN_NUMERIC_COLUMNS")
    names = report["glob_cols"]
    blocks = [label for label, n in GLOBAL_BLOCKS for _ in range(n)]
    if len(names) != K.N_GLOBAL_TOKEN or len(blocks) != K.N_GLOBAL_TOKEN:
        stop(f"{len(names)} global feature names, {len(blocks)} block entries; expected {K.N_GLOBAL_TOKEN}")
    # the global features the model leaves out (constants.GLOBAL_LINEAR, GLOBAL_ON_GRAPH; k counts from 1) must sit
    # at the positions the constants name
    moved = {k: (want, names[k - 1]) for k, want in {**K.GLOBAL_LINEAR, **K.GLOBAL_ON_GRAPH}.items()
             if names[k - 1] != want}
    if moved:
        stop(f"token_report.json: the global features left out by the model are not where constants.py puts them "
             f"(k: expected, found) {moved}", 3)
    global_features = pd.DataFrame(dict(k=np.arange(1, len(names) + 1), name=names, block=blocks))

    counts_definition = count(table, families, cores)
    if counts_definition != EXPECTED:
        stop(f"dataset definition: counts {counts_definition}, expected {EXPECTED}")

    qc = forming_bond_qc(table, manifest, geometries, tokens_dir)
    excluded = set(qc.rxn_id[qc.excluded].tolist())
    table = table[~table.rxn_id.isin(excluded)]
    kept = families[~families.rxn_id.isin(excluded)]
    before, after = families.groupby("family").size(), kept.groupby("family").size()
    dropped_families = sorted(f for f, n in before.items() if after.get(f, 0) < min(n, 2))   # lost members, < 2 left
    families = kept[~kept.family.isin(dropped_families)]
    orphans = sorted(set(table.rxn_id.tolist()) - set(families.rxn_id.tolist()))
    if orphans:
        stop(f"after the QC {len(orphans)} reactions are in no family (dropped families {dropped_families}), "
             f"first {orphans[:5]}")
    n_left = table.groupby("core").rxn_id.size()
    cores = cores.assign(n_reactions=cores.core.map(n_left).fillna(0).astype(int))
    dropped_cores = cores.core[cores.n_reactions == 0].tolist()
    cores = cores[cores.n_reactions > 0]

    e = to_channels(table[list(K.LABELS)].to_numpy())
    finite = bool(np.isfinite(table[list(LABEL_SOURCE)].to_numpy(float)).all() and np.isfinite(e).all())
    closure = float(np.abs(table["barrier"].to_numpy() - e.sum(1)).max())
    if not finite or closure > K.CLOSURE_TOL:
        stop(f"labels: all finite {finite}, max |barrier - (strain + inter + solv)| {closure:.3g} kcal/mol "
             f"(limit {K.CLOSURE_TOL})")

    manifest = manifest.loc[table.rxn_id.tolist()]
    tokens = pd.DataFrame(dict(rxn_id=table.rxn_id.to_numpy(int), n_atoms=manifest.n_atoms.to_numpy(int),
                               sha256=manifest.sha256.to_numpy(str)))

    counts = count(table, families, cores)
    tables = {"reactions.csv": table.to_csv(index=False).encode(),
              "families.csv": families.to_csv(index=False).encode(),
              "cores.csv": cores.to_csv(index=False).encode(), "tokens.csv": tokens.to_csv(index=False).encode(),
              "global_features.csv": global_features.to_csv(index=False).encode()}
    dropped = qc[qc.excluded]
    info = dict(counts_definition=counts_definition, counts=counts,
                qc=dict(rule=QC_RULE, label_min_angstrom=QC_LABEL_MIN, input_max_angstrom=QC_INPUT_MAX,
                        geometries=str(geometries), tokens=str(tokens_dir), checked=len(qc),
                        excluded=[dict(rxn_id=int(r.rxn_id), job_id=r.job_id, core=r.core,
                                       d_label_short=round(float(r.d_label_short), 4),
                                       d_input_short=round(float(r.d_input_short), 4)) for r in dropped.itertuples()],
                        dropped_families=dropped_families, dropped_cores=dropped_cores),
                reactions_in_two_families=int((families.groupby("rxn_id").size() >= 2).sum()),
                max_closure_kcal=closure, stage_record=record)
    return tables, info, qc


def first_difference(old: bytes, new: bytes) -> str:
    a, b = old.splitlines(), new.splitlines()
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"line {i + 1} ({len(a)} lines in the file, {len(b)} rebuilt)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=paths.WORK / "references" / "labels_d1_cr2.json",
                        help="labels_d1_cr2.json of stage references "
                             "(default $PAIRGNN_WORK/references/labels_d1_cr2.json)")
    parser.add_argument("--geometries", type=Path, default=paths.WORK / "labels" / "geometries",
                        help="<job_id>/ts.xyz of stage labels (default $PAIRGNN_WORK/labels/geometries)")
    parser.add_argument("--tokens", type=Path, default=K.TOKENS,
                        help="folder of the token files <rxn_id>.npz (default $PAIRGNN_TOKENS, else work/tokens)")
    parser.add_argument("--out", type=Path, default=K.DATA, help="table folder (default pipeline/model/data)")
    parser.add_argument("--check", action="store_true",
                        help="compare the rebuilt tables byte for byte with the files in --out instead of writing")
    args = parser.parse_args()
    labels = need(Path(os.path.abspath(args.labels)))
    geometries, tokens = Path(os.path.abspath(args.geometries)), Path(os.path.abspath(args.tokens))
    for option, folder in (("--geometries", geometries), ("--tokens", tokens)):
        if not folder.is_dir():
            stop(f"missing input: {option} {folder} is not a folder", 2)
    record = paths.WORK / "tables" / "MAKE_TABLES.json"
    if not args.check and record.is_file():
        record.unlink()                                    # written again only when this run passes
    tables, info, qc = build(labels, geometries, tokens)
    print(json.dumps(info, indent=1))
    excluded = qc[qc.excluded]
    print(f"QC: {len(excluded)} of {len(qc)} reactions excluded: {', '.join(excluded.job_id) or 'none'}")
    print(f"counts after the QC: {info['counts']}")
    if args.check:
        status = 0
        for name, data in tables.items():
            path = args.out / name
            old = path.read_bytes() if path.is_file() else None
            if old == data:
                state = "identical"
            else:
                state = "missing" if old is None else f"DIFFERS, first at {first_difference(old, data)}"
                status = 1
            print(f"{name}: {state}")
        print(f"table check against {args.out}: {'PASS' if status == 0 else 'FAIL'}")
        return status
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in tables.items():
        path = args.out / name
        if path.is_file() and path.read_bytes() == data:
            print(f"{name}: unchanged")
            continue
        write_atomic(path, data)
        print(f"{name}: written")
    work = paths.work("tables")
    qc_csv = qc.to_csv(index=False, float_format="%.4f").encode()
    write_atomic(work / "qc.csv", qc_csv)
    outputs = {name: hashlib.sha256(data).hexdigest() for name, data in tables.items()}
    outputs["qc.csv"] = hashlib.sha256(qc_csv).hexdigest()
    info.update(stage="tables", rc=0, finished=time.strftime("%F %T"), out=str(Path(os.path.abspath(args.out))),
                outputs=outputs)
    write_atomic(record, (json.dumps(info, indent=1) + "\n").encode())
    print(f"qc.csv, MAKE_TABLES.json: written to {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
