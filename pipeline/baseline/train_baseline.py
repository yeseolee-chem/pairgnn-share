#!/usr/bin/env python3
"""Train the Espley-type pair baseline: build the inputs, then fit one unit per target and fold.

    python pipeline/baseline/train_baseline.py prep [--tokens DIR|TAR] [--t-report token_report.json]
    python pipeline/baseline/train_baseline.py run [--target T ...] [--fold K ...] [--model SVR|NN4] [--units NAME,NAME]
                                                   [--slice I N] [--workers W] [--njobs J] [--smoke]
    python pipeline/baseline/train_baseline.py list [--smoke]

Models (fixed, bl_common.SELECTION): SVR for strain and solv, NN4 for inter and barrier; antisymmetric pair models on
the 46 descriptors of Espley et al. (2024), trained on within-family pairs, core 5-fold. The fitting is the vendored
ef_train.py; this script builds its inputs and runs it for the 20 units (4 targets x 5 folds).

prep  reads pipeline/model/data/*.csv, the token files, upstream_data/dataset/token_report.json (glob_cols must equal
      global_features.csv) and the registered inner split upstream_data/baseline/inner_folds.csv and writes
      WORK/baseline/inputs/: X46.parquet (features from the token `glob` vectors), the pair pools
      fam_{train,test}_f<k>.parquet (every within-family pair; targets value(a) - value(b)), P_inner_folds.csv (the
      registered split, checked against cores.csv), P_fits.csv (the fit samples, rebuilt from the pools and that split)
      and prep_report.json. The counts (reactions, families, pairs, per fold) are computed from the tables, checked for
      consistency and recorded in prep_report.json `counts`. Token files: --tokens, else $PAIRGNN_TOKENS, else
      $PAIRGNN_WORK/tokens, else <repo>/work/tokens (see README.md for unpacking upstream_data/tokens).
run   trains the selected units into WORK/baseline/units/ (NN stage caches in WORK/baseline/nn/); a finished unit with
      the same fingerprint is skipped. Needs a passing prep whose inputs and outputs are unchanged.
list  shows which units are done.
--smoke runs 2 grid cells / 2 epochs into WORK/baseline/smoke/ (plumbing test only).
The `_nn` subcommand is internal (bl_common.SubprocessShim).
Exit codes: 0 done, 2 input missing or prep not done, 3 a check failed.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as BL  # noqa: E402

LABELS10 = ("d1", "d2", "elst", "pauli", "oi", "disp", "cpcm", "cds", "ghost", "barrier")   # 9 DFT terms + barrier
CHANNEL_GROUPS = {"strain": ("d1", "d2"), "inter": ("elst", "pauli", "oi", "disp", "ghost"), "solv": ("cpcm", "cds"),
                  "barrier": ("barrier",)}
DEFAULT_TOKENS = BL.REPO / "work" / "tokens"                                 # = pairgnn.constants.TOKENS default


# ================================================================ prep
def has_npz(folder: Path) -> bool:
    return any(folder.glob("*.npz"))


def token_source(arg):
    """First of --tokens, $PAIRGNN_TOKENS, $PAIRGNN_WORK/tokens, DEFAULT_TOKENS that holds <rxn_id>.npz files (--tokens
    may also be one tar of them). An explicit source that does not qualify stops; a default one is skipped."""
    unpack = (f'mkdir -p {BL.P.WORK / "tokens"} && for f in {BL.P.UPSTREAM / "tokens"}/tokens_*.tar.gz; do tar -xzf "$f" '
              f'-C {BL.P.WORK / "tokens"}; done')
    for c, explicit in ((arg, True), (os.environ.get("PAIRGNN_TOKENS"), True), (BL.P.WORK / "tokens", False),
                        (DEFAULT_TOKENS, False)):
        if not c:
            continue
        c = Path(c)
        if c.is_file() and explicit:
            return c                                                   # one tar of <rxn_id>.npz files
        if c.is_dir() and has_npz(c):
            return c
        if explicit:
            BL.stop(f"token files: {c} is not a folder of <rxn_id>.npz files or a tar of them; unpack the shipped "
                    f"parts first: {unpack}", 2)
    BL.stop(f"token files not found (no --tokens, no $PAIRGNN_TOKENS, no npz in {BL.P.WORK / 'tokens'} or "
            f"{DEFAULT_TOKENS}); unpack the shipped parts: {unpack}; then set PAIRGNN_TOKENS={BL.P.WORK / 'tokens'}", 2)


def read_globs(source: Path, rxn_ids, manifest):
    """{rxn_id: glob [182]} for rxn_ids from a folder of <rxn_id>.npz or a tar of them; sha256 checked against tokens.csv."""
    import hashlib

    import numpy as np
    want = {int(r) for r in rxn_ids}
    blobs = {}
    if source.is_dir():
        for r in sorted(want):
            f = source / f"{r}.npz"
            if f.is_file():
                blobs[r] = f.read_bytes()
    else:
        with tarfile.open(source) as tar:
            for m in tar:
                name = Path(m.name).name
                if m.isfile() and name.endswith(".npz") and name[:-4].isdigit() and int(name[:-4]) in want:
                    blobs[int(name[:-4])] = tar.extractfile(m).read()
    missing = sorted(want - set(blobs))
    bad_sha = [r for r, b in blobs.items() if hashlib.sha256(b).hexdigest() != manifest[r]]
    globs = {}
    for r, b in blobs.items():
        with np.load(io.BytesIO(b)) as token:
            globs[r] = np.asarray(token["glob"], dtype=np.float64)
    return globs, missing, bad_sha


def channel_targets(R):
    """[n, 4] strain, inter, solv, barrier: the 10 labels times a 10 x 4 0/1 matrix (as in the vendored code)."""
    import numpy as np
    M = np.asarray(tuple(tuple(1.0 if label in CHANNEL_GROUPS[t] else 0.0 for t in BL.TARGETS) for label in LABELS10),
                   dtype=np.float64)
    return np.asarray(R[list(LABELS10)].to_numpy(float), dtype=np.float64) @ M


def all_pairs(families, reactions):
    """Every (a, b), a < b, of two reactions of ``reactions`` in a common family, sorted."""
    import numpy as np
    out = set()
    for _, members in families.groupby("family", sort=True).rxn_id:
        present = sorted(int(r) for r in members if int(r) in reactions)
        out.update(combinations(present, 2))
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


def pool_table(combos, R):
    """Pair pool in POOL_COLUMNS: targets value(a) - value(b)."""
    import pandas as pd
    a, b = combos[:, 0], combos[:, 1]
    values = R.loc[a, list(BL.TARGETS)].to_numpy(float) - R.loc[b, list(BL.TARGETS)].to_numpy(float)
    frame = pd.DataFrame(dict(a_rxn=a, b_rxn=b, core=R.loc[a, "core"].to_numpy(str)))
    for i, c in enumerate(BL.TARGETS):
        frame[c] = values[:, i]
    return frame[BL.POOL_COLUMNS]


def inner_folds(inner, cores, R, n_inner):
    """Checks of the registered inner split (rows outer_fold, core, inner_fold) against cores.csv and reactions.csv, per
    outer fold k: every core listed once, every training core of reactions.csv listed, only training cores (fold != k),
    inner folds 0 .. n_inner - 1, and the cores of inner fold 0 = the val_f<k> cores of cores.csv. Only core names are
    compared, not reaction counts; a listed core in neither cores.csv nor reactions.csv is ignored (reported)."""
    gone = sorted(set(inner.core.astype(str)) - set(cores.index.astype(str)) - set(R.core.astype(str)))
    single, covered, train_only, values_ok, fold0_ok = {}, {}, {}, {}, {}
    for k in range(BL.N_FOLDS):
        part = inner[(inner.outer_fold == k) & ~inner.core.astype(str).isin(gone)]
        listed = part.core.astype(str)
        single[k] = bool(len(part) > 0 and not listed.duplicated().any())
        covered[k] = set(R.core[R.fold.astype(int) != k].astype(str)) <= set(listed)
        train_only[k] = bool(listed.isin(cores.index[cores.fold.astype(int) != k].astype(str)).all())
        values_ok[k] = bool(part.inner_fold.isin(list(range(n_inner))).all())
        fold0_ok[k] = sorted(listed[part.inner_fold == 0]) == sorted(cores.index[cores[f"val_f{k}"].astype(bool)].astype(str))
    other = sorted({int(f) for f in inner.outer_fold} - set(range(BL.N_FOLDS)))
    return dict(cores_listed_once=single, training_cores_covered=covered, training_cores_only=train_only,
                inner_fold_values_ok=values_ok, inner_fold_0_equals_cores_val_fk=fold0_ok, other_outer_folds=other,
                ignored_cores=gone,
                ok=bool(all(single.values()) and all(covered.values()) and all(train_only.values())
                        and all(values_ok.values()) and all(fold0_ok.values()) and not other))


def p_fits(C, pools, inner):
    """Per fold and fit: N_fit, pool rows, kernel sample and its sha256, V_fam rows, NN tune sample (ef_common rules)."""
    import numpy as np
    import pandas as pd
    fits = []
    for k in range(C.N_FOLDS):
        T = pools[("train", k)]
        jmap = inner[inner.outer_fold == k].set_index("core").inner_fold
        ci = T.core.map(jmap)
        if ci.isna().any():
            BL.stop(f"STOP: fold {k}: {int(ci.isna().sum())} pool rows whose core has no inner fold")
        ci = ci.to_numpy(int)
        for j in range(C.S2_J + 1):
            rows, val = C.fit_rows(ci, j)
            n_fit = C.n_reactions(T.a_rxn.to_numpy()[rows], T.b_rxn.to_numpy()[rows])
            size = 2 * n_fit if j == C.S2_J else n_fit
            sample = C.kernel_sample(k, j, len(rows), size)
            row = dict(fold=k, j=j, kind={C.FINAL_J: "final", C.S2_J: "s2"}.get(j, "inner"), n_fit=n_fit, m_pool=int(len(rows)),
                       m_sample=int(len(sample)), sample_sha256=C.sample_sha(sample), n_vfam=0 if val is None else int(len(val)),
                       tune_val_sha256="")
            if j == 0:
                rv = C.sample_rng(k, 0, C.TUNE_VAL_TAG).choice(len(val), size=min(C.TUNE_VAL_N, len(val)), replace=False)
                row["tune_val_sha256"] = C.sample_sha(np.sort(rv))
                row["n_tune_val"] = int(len(rv))
            fits.append(row)
    return pd.DataFrame(fits)


def cmd_prep(args) -> int:
    import numpy as np
    import pandas as pd
    t0 = time.time()
    cfg = BL.config()
    C, _ = BL.load(cfg)
    out = BL.inputs_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    gates, info = {}, {}
    data = {n: BL.DATA / n for n in ("reactions.csv", "families.csv", "cores.csv", "tokens.csv", "global_features.csv")}
    up_inner = BL.UP / "inner_folds.csv"
    t_report_path = Path(args.t_report).resolve() if args.t_report else BL.T_REPORT
    missing = [str(p) for p in (*data.values(), up_inner, t_report_path) if not p.is_file()]
    if missing:
        BL.stop(f"input files missing: {missing} (pipeline/model/data; upstream_data/baseline; "
                f"upstream_data/dataset/token_report.json)", 2)
    R = pd.read_csv(data["reactions.csv"]).set_index("rxn_id").sort_index()
    fam = pd.read_csv(data["families.csv"])
    cores = pd.read_csv(data["cores.csv"]).set_index("core")
    manifest = pd.read_csv(data["tokens.csv"]).set_index("rxn_id").sha256.astype(str).to_dict()
    gnames = pd.read_csv(data["global_features.csv"]).sort_values("k").name.astype(str).tolist()

    # channel targets; their difference from pairgnn.channels is only recorded in the report
    ch = channel_targets(R)
    for i, t in enumerate(BL.TARGETS):
        R[t] = ch[:, i]
    sys.path.insert(0, str(BL.PAIRGNN_PACKAGE_PARENT))
    from pairgnn import constants as PK  # noqa: E402  (numpy only)
    from pairgnn.channels import to_channels  # noqa: E402
    e3 = to_channels(R[list(PK.LABELS)].to_numpy())
    info["channels_vs_pairgnn_max_abs"] = float(np.abs(e3 - ch[:, :3]).max())
    info["closure_max_abs"] = float(np.abs(R.barrier.to_numpy() - ch[:, :3].sum(1)).max())

    # counts, from the tables (families = those with >= 2 member reactions)
    reactions_all = set(R.index.astype(int))
    members = set(fam.rxn_id.astype(int))
    size = fam[fam.rxn_id.astype(int).isin(reactions_all)].groupby("family").rxn_id.nunique()
    n_families = int((size >= 2).sum())
    n_all = int(len(all_pairs(fam, reactions_all)))
    core_fold = cores.fold.astype(int).to_dict()
    fold_is_core_fold = bool((R.fold.astype(int) == R.core.map(core_fold)).all())
    fold_values_ok = bool(R.fold.astype(int).isin([-1, *range(BL.N_FOLDS)]).all())
    gates["counts"] = dict(n_reactions=len(R), n_families=n_families, n_family_names=int(fam.family.nunique()),
                           n_all_pairs=n_all, rxn_ids_unique=bool(R.index.is_unique),
                           families_cover_reactions=members == reactions_all, reaction_fold_is_core_fold=fold_is_core_fold,
                           fold_values_ok=fold_values_ok,
                           ok=bool(len(R) > 0 and n_all > 0 and R.index.is_unique and members == reactions_all
                                   and fold_is_core_fold and fold_values_ok))

    # within-family pair pools per fold
    pools, per_fold, outputs = {}, {}, {}
    for k in range(BL.N_FOLDS):
        sets = {"train": set(R.index[R.fold != k].astype(int)), "test": set(R.index[R.fold == k].astype(int))}
        for kind, rxns in sets.items():
            table = pool_table(all_pairs(fam, rxns), R)
            pools[(kind, k)] = table
            path = C.pool_path(kind, k)
            BL.write_if_changed(path, lambda t, f=table: f.to_parquet(t, index=False))
            outputs[str(path)] = BL.sha256(path)
        E, T = pools[("test", k)], pools[("train", k)]
        rtr = set(T.a_rxn.astype(int)) | set(T.b_rxn.astype(int))
        rte = set(E.a_rxn.astype(int)) | set(E.b_rxn.astype(int))
        per_fold[k] = dict(n_train_rxn=len(sets["train"]), n_test_rxn=len(sets["test"]), n_train_pool=int(len(T)), n_test_pool=int(len(E)),
                           same_core=bool((T.a_rxn.map(R.core) == T.b_rxn.map(R.core)).all() and (E.a_rxn.map(R.core) == E.b_rxn.map(R.core)).all()),
                           no_test_rxn_in_train=not (rtr & rte),
                           every_pair_in_one_pool=int(len(T)) + int(len(E)) == n_all)
        per_fold[k]["ok"] = bool(per_fold[k]["same_core"] and per_fold[k]["no_test_rxn_in_train"]
                                 and per_fold[k]["every_pair_in_one_pool"] and len(sets["train"]) + len(sets["test"]) == len(R))
    totals = dict(test_rxn=sum(v["n_test_rxn"] for v in per_fold.values()), test_pool=sum(v["n_test_pool"] for v in per_fold.values()))
    gates["pools"] = dict(per_fold=per_fold, totals=totals, ok=all(v["ok"] for v in per_fold.values()))
    counts = dict(n_reactions=len(R), n_families=n_families, n_all_pairs=n_all, n_test_rxn=totals["test_rxn"],
                  n_test_pool=totals["test_pool"],
                  per_fold={key: {k: v[key] for k, v in per_fold.items()}
                            for key in ("n_train_rxn", "n_test_rxn", "n_train_pool", "n_test_pool")})

    # inner folds: the registered split, copied byte for byte (ef_train reads C.P_INNER) and checked against the tables
    inner = pd.read_csv(up_inner, dtype={"core": str})
    if list(inner.columns) != ["outer_fold", "core", "inner_fold"]:
        BL.stop(f"STOP: {up_inner} has the columns {list(inner.columns)}; want outer_fold, core, inner_fold")
    f_inner = C.P_INNER
    BL.write_if_changed(f_inner, lambda t: Path(t).write_bytes(up_inner.read_bytes()))
    outputs[str(f_inner)] = BL.sha256(f_inner)
    gates["inner_folds"] = dict(path=str(up_inner), **inner_folds(inner, cores, R, C.N_INNER))

    # tokens -> X46
    src = token_source(args.tokens)
    globs, miss, bad = read_globs(src, R.index, manifest)
    cols = BL.espley46()
    have_names = len(gnames) == 182 and len(set(gnames)) == 182
    idx = [gnames.index(c) for c in cols] if have_names and set(cols) <= set(gnames) else None
    t_report = BL.read_json(t_report_path).get("glob_cols") == gnames
    finite = bool(not miss and all(g.shape == (182,) and np.isfinite(g).all() for g in globs.values()))
    gates["tokens"] = dict(source=str(src), n_found=len(globs), n_missing=len(miss), missing=miss[:10], n_sha_mismatch=len(bad),
                           sha_mismatch=bad[:10], finite_182=finite, glob_names_182=have_names,
                           t_report=str(t_report_path), t_report_glob_cols_equal=t_report,
                           ok=bool(not miss and not bad and finite and have_names and t_report))
    gates["x46"] = dict(columns=cols, all_in_glob_names=idx is not None, ok=idx is not None)
    if gates["tokens"]["ok"] and gates["x46"]["ok"]:
        rx = R.index.to_numpy(int)
        X = pd.DataFrame(np.stack([globs[int(r)][idx] for r in rx]), columns=cols)
        X.insert(0, "rxn_id", rx)
        BL.write_if_changed(C.X46, lambda t: X.to_parquet(t, index=False))
        outputs[str(C.X46)] = BL.sha256(C.X46)

    # P_fits (needs the pools and the inner folds); ef_train checks every fit against it (unit key "gate_A6_sample")
    fits = p_fits(C, pools, inner)
    BL.write_if_changed(C.P_FITS, lambda t: fits.to_csv(t, index=False))
    outputs[str(C.P_FITS)] = BL.sha256(C.P_FITS)

    inputs = {str(p): BL.sha256(p) for p in (*data.values(), up_inner, t_report_path)}
    bad_gates = [g for g, v in gates.items() if not v.get("ok")]
    rep = dict(stage="pipeline/baseline prep", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), versions=BL.versions(), inputs=inputs, counts=counts,
               tokens=str(src), info=info, gates=gates, outputs=outputs, all_pass=not bad_gates, failed=bad_gates)
    BL.write_json(out / BL.PREP_REPORT, rep)
    print(json.dumps(dict(all_pass=not bad_gates, failed=bad_gates, gates={g: v.get("ok") for g, v in gates.items()},
                          counts=counts, info=info, outputs=outputs), indent=1, default=str))
    return 0 if not bad_gates else 3


# ================================================================ run
def select_units(args) -> list[dict]:
    units = BL.all_units()
    if args.units:
        names = [n.strip() for n in ",".join(args.units).split(",") if n.strip()]
        by_name = {BL.unit_name(u): u for u in units}
        unknown = [n for n in names if n not in by_name]
        if unknown:
            BL.stop(f"unknown unit(s) {unknown}; the units are {list(by_name)}", 2)
        units = [by_name[n] for n in names]
    if args.target:
        units = [u for u in units if u["target"] in args.target]
    if args.fold is not None:
        units = [u for u in units if u["fold"] in args.fold]
    if args.model:
        units = [u for u in units if u["model"] == args.model]
    if args.slice:
        i, n = args.slice
        units = units[i::n]
    return units


def _run_one(u):
    """Worker entry (spawned process): same configuration from BASELINE_CONFIG, then the vendored ef_train._worker."""
    _, T = BL.load(json.loads(os.environ["BASELINE_CONFIG"]))
    return T._worker(u)


def cmd_run(args) -> int:
    cfg = BL.config(smoke=args.smoke, njobs=args.njobs)
    BL.require_prep(cfg)
    os.environ["BASELINE_CONFIG"] = json.dumps(cfg)
    os.environ.setdefault("TMPDIR", os.environ.get("SLURM_TMPDIR", "/tmp"))
    _, T = BL.load(cfg)
    units = select_units(args)
    print(f"[baseline run] {len(units)} units, workers {args.workers}, n_jobs {cfg['njobs']}, smoke {cfg['smoke']}, "
          f"units -> {cfg['units']}; {BL.versions()}", flush=True)
    stop = []
    if args.workers <= 1:
        for u in units:
            name, status, dt = T._worker(u)
            print(f"  {name}: {status} ({dt:.0f} s)", flush=True)
            if status.startswith("STOP"):
                stop.append(name)
                break
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futures = [ex.submit(_run_one, u) for u in units]
            for fu in as_completed(futures):
                name, status, dt = fu.result()
                print(f"  {name}: {status} ({dt:.0f} s)", flush=True)
                if status.startswith("STOP"):
                    stop.append(name)
                    ex.shutdown(wait=True, cancel_futures=True)
                    break
    return 3 if stop else 0


def cmd_list(args) -> int:
    cfg = BL.config(smoke=args.smoke)
    for u in BL.all_units():
        name = BL.unit_name(u)
        done = all((Path(cfg["units"]) / f"{name}.{ext}").is_file() for ext in ("json", "parquet"))
        print(f"{name}\t{'done' if done else 'missing'}")
    return 0


def main() -> int:
    if sys.argv[1:2] == ["_nn"]:                       # child of ef_train.nn_call (bl_common.SubprocessShim)
        _, T = BL.load(json.loads(os.environ["BASELINE_CONFIG"]))
        print(json.dumps(T.nn_stage(sys.argv[2], json.loads(Path(sys.argv[3]).read_text()))))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--tokens", default=None, help="folder of <rxn_id>.npz or a tar of them (default: $PAIRGNN_TOKENS, "
                                                  "$PAIRGNN_WORK/tokens, <repo>/work/tokens)")
    p.add_argument("--t-report", default=None, help="token_report.json: glob_cols must equal global_features.csv "
                                                    "(default upstream_data/dataset/token_report.json)")
    r = sub.add_parser("run")
    r.add_argument("--target", nargs="*", choices=BL.TARGETS)
    r.add_argument("--fold", nargs="*", type=int, choices=range(BL.N_FOLDS))
    r.add_argument("--model", choices=sorted(set(BL.SELECTION.values())))
    r.add_argument("--units", nargs="*", help="unit names as the list command prints them (comma or space separated)")
    r.add_argument("--slice", nargs=2, type=int, metavar=("I", "N"), help="units[I::N] after the other filters")
    r.add_argument("--workers", type=int, default=1, help="units in parallel (spawned processes); NN: 5 x 2 TF threads")
    r.add_argument("--njobs", type=int, default=None, help="joblib n_jobs of the SVR grid (default $SLURM_CPUS_PER_TASK)")
    r.add_argument("--smoke", action="store_true")
    li = sub.add_parser("list")
    li.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    return {"prep": cmd_prep, "run": cmd_run, "list": cmd_list}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
