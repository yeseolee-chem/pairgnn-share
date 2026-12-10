#!/usr/bin/env python3
"""Score the baseline (EB-SVR for strain / solv, EB-NN4 for inter / barrier) on the test pairs of the five folds.

    python pipeline/baseline/evaluate_baseline.py [--units-dir DIR] [--out DIR] [--cv-out DIR]

Reads the 20 unit files of `train_baseline.py run` and the test pools of prep (prep_report.json must pass, with no
input or output changed since). Each unit must cover its fold's test pool in order, with the pool's target as y, finite
predictions and all unit gates true; otherwise exit 3 (exit 2 when a unit is missing).

Pair set: T_fam = every within-family test pair of the five folds (set "all" of pipeline/model/scripts/evaluate.py;
the number is printed, column n of metrics.csv, and equals counts.n_test_pool of prep_report.json). Per target: the MAE
with a 95 % core-bootstrap interval (same resampling as pipeline/model/scripts/evaluate.py), the MAE of the zero
predictor and Pearson r.

Writes (default WORK/baseline/eval): predictions_tfam.parquet (one row per pair and target), metrics.csv (set, target,
model, n, n_cores, mae, ci_lo, ci_hi, mae_zero, r, folds; set = "T_fam") and eval_report.json (units used, per-fold MAE,
sha256 of the pipeline/model/data tables prep read and of both outputs; pipeline/figures checks these). Also
WORK/baseline/cv/fold<k>.parquet in the layout of pipeline/model/scripts/train_cv.py, so
`pipeline/model/scripts/evaluate.py --cv WORK/baseline/cv` can score it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bl_common as BL  # noqa: E402

UNIT_GATES = ("gate_A2_finite", "gate_A3_leak", "gate_A4_M1", "gate_A5_seeds", "gate_A6_sample")
SET = "T_fam"
LONG_COLUMNS = ["a_rxn", "b_rxn", "fold", "core", "target", "model", "y", "yhat", "yhat_seed_sd"]


def core_bootstrap(errors, cores, n_resamples: int = BL.BOOT_N, seed: int = BL.BOOT_SEED):
    """(MAE, 2.5 %, 97.5 %) of ``errors`` with cores resampled (same steps and rng as pipeline/model/scripts/evaluate.py)."""
    abs_x = np.abs(np.asarray(errors, dtype=float))
    abs_b = np.zeros_like(abs_x)
    unique, index = np.unique(np.asarray(cores), return_inverse=True)
    sum_x, sum_b, count = np.bincount(index, abs_x), np.bincount(index, abs_b), np.bincount(index)
    rng = np.random.default_rng(seed)
    n_cores = len(unique)
    weights = np.stack([np.bincount(rng.integers(0, n_cores, n_cores), minlength=n_cores) for _ in range(n_resamples)])
    n_resampled = weights @ count
    resampled = (weights @ sum_x) / n_resampled - (weights @ sum_b) / n_resampled
    lower, upper = np.percentile(resampled, [2.5, 97.5])
    return float(abs_x.mean() - abs_b.mean()), float(lower), float(upper)


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def test_pools(inputs: Path) -> dict:
    return {k: pd.read_parquet(inputs / f"fam_test_f{k}.parquet") for k in range(BL.N_FOLDS)}


def collect(units_dir: Path, pools: dict):
    """Long frame over the 20 units + per-unit records; exit 2 if a unit is missing, 3 if inconsistent."""
    frames, records, missing, problems = [], {}, [], []
    for u in BL.all_units():
        name = BL.unit_name(u)
        pj, pq = units_dir / f"{name}.json", units_dir / f"{name}.parquet"
        if not (pj.is_file() and pq.is_file()):
            missing.append(name)
            continue
        rec = BL.read_json(pj)
        d = pd.read_parquet(pq)
        E = pools[u["fold"]]
        same_pairs = len(d) == len(E) and np.array_equal(d[["a_rxn", "b_rxn"]].to_numpy(int), E[["a_rxn", "b_rxn"]].to_numpy(int))
        gates = {g: rec.get(g) for g in UNIT_GATES}
        if not same_pairs:
            problems.append(dict(unit=name, same_pairs=False, n_rows=int(len(d)), n_pool=int(len(E)), gates=gates))
            continue
        same_y = bool(np.array_equal(d.y.to_numpy(float), E[u["target"]].to_numpy(float)))
        seed_cols = [c for c in d.columns if c.startswith("yhat_s")]
        finite = bool(np.isfinite(d.yhat.to_numpy(float)).all())
        if not same_y or not finite or not all(v is True for v in gates.values()) or rec.get("smoke"):
            problems.append(dict(unit=name, same_pairs=True, same_y=same_y, finite=finite, gates=gates, smoke=rec.get("smoke")))
        sd = d[seed_cols].to_numpy(float).std(axis=1) if seed_cols else np.zeros(len(d))
        frames.append(pd.DataFrame(dict(a_rxn=d.a_rxn.to_numpy(int), b_rxn=d.b_rxn.to_numpy(int), fold=int(u["fold"]),
                                        core=E.core.to_numpy(str), target=u["target"], model=f"EB-{u['model']}",
                                        y=d.y.to_numpy(float), yhat=d.yhat.to_numpy(float), yhat_seed_sd=sd)))
        records[name] = dict(sha256_parquet=BL.sha256(pq), sha256_json=BL.sha256(pj), fingerprint=rec.get("fingerprint"),
                             best_params=rec.get("best_params"), inner_cv_mae=rec.get("inner_cv_mae"),
                             test_mae_T_fam=rec.get("test_mae_T_fam"), seconds=rec.get("seconds"), host=rec.get("host"),
                             code=rec.get("code"), versions=rec.get("versions"), n_seed_columns=len(seed_cols), **gates)
    if missing:
        print(f"units missing in {units_dir}: {missing}", file=sys.stderr)
        sys.exit(2)
    if problems:
        print(json.dumps(problems, indent=1, default=str), file=sys.stderr)
        BL.stop("STOP: inconsistent unit files (above)")
    long = pd.concat(frames, ignore_index=True)[LONG_COLUMNS]
    long = long.sort_values(["target", "fold", "a_rxn", "b_rxn"], kind="mergesort").reset_index(drop=True)
    return long, records


def metrics(long: pd.DataFrame) -> pd.DataFrame:
    """One row per target, set T_fam (every test pair)."""
    rows = []
    for target in BL.TARGETS:
        f = long[long.target == target].sort_values(["fold", "a_rxn", "b_rxn"], kind="mergesort")
        y, yhat = f.y.to_numpy(float), f.yhat.to_numpy(float)
        mae, lo, hi = core_bootstrap(yhat - y, f.core.astype(str).to_numpy())
        rows.append(dict(set=SET, target=target, model=str(f.model.iloc[0]) if len(f) else "", n=int(len(f)),
                         n_cores=int(f.core.nunique()), mae=mae, ci_lo=lo, ci_hi=hi, mae_zero=float(np.abs(y).mean()),
                         r=pearson(y, yhat), folds=",".join(str(k) for k in sorted(f.fold.unique()))))
    return pd.DataFrame(rows)


def cv_frames(long: pd.DataFrame) -> dict:
    """pipeline/model/scripts/train_cv.py layout per fold: i_rxn, j_rxn, core, fold, y_<t>, yhat_<t>, sd_<t>."""
    out = {}
    for k in range(BL.N_FOLDS):
        part = long[long.fold == k]
        base = None
        for target in BL.TARGETS:
            f = part[part.target == target].sort_values(["a_rxn", "b_rxn"], kind="mergesort").reset_index(drop=True)
            if base is None:
                base = pd.DataFrame(dict(i_rxn=f.a_rxn.to_numpy(int), j_rxn=f.b_rxn.to_numpy(int), core=f.core.to_numpy(str), fold=k))
            elif not np.array_equal(base[["i_rxn", "j_rxn"]].to_numpy(), f[["a_rxn", "b_rxn"]].to_numpy()):
                BL.stop(f"STOP: fold {k}: the targets do not cover the same pairs")
            base[f"y_{target}"] = f.y.to_numpy(float)
            base[f"yhat_{target}"] = f.yhat.to_numpy(float)
            base[f"sd_{target}"] = f.yhat_seed_sd.to_numpy(float)
        out[k] = base
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units-dir", type=Path, default=None, help="default WORK/baseline/units")
    ap.add_argument("--out", type=Path, default=None, help="default WORK/baseline/eval")
    ap.add_argument("--cv-out", type=Path, default=None, help="default WORK/baseline/cv (only with the default --out)")
    args = ap.parse_args()
    t0 = time.time()
    cfg = BL.config()
    rep_prep = BL.require_prep(cfg)
    units_dir = args.units_dir or Path(cfg["units"])
    out = args.out or Path(cfg["eval"])
    cv_out = args.cv_out or (Path(cfg["cv"]) if args.out is None else None)
    pools = test_pools(BL.inputs_dir(cfg))
    long, records = collect(units_dir, pools)
    table = metrics(long)
    per_fold = {f"{t}_f{k}": float(np.abs(g.yhat - g.y).mean()) for (t, k), g in long.groupby(["target", "fold"])}
    BL.write_atomic(out / "predictions_tfam.parquet", lambda p: long.to_parquet(p, index=False))
    BL.write_atomic(out / "metrics.csv", table.to_csv(index=False))
    if cv_out is not None:
        for k, frame in cv_frames(long).items():
            BL.write_atomic(cv_out / f"fold{k}.parquet", lambda p, f=frame: f.to_parquet(p, index=False))
    rep = dict(stage="pipeline/baseline evaluate", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               wall_s=round(time.time() - t0, 1), units_dir=str(units_dir), selection=BL.SELECTION, units=records,
               tables=BL.data_tables(rep_prep), prep_outputs=rep_prep.get("outputs"),
               bootstrap=dict(n=BL.BOOT_N, seed=BL.BOOT_SEED, unit="core"),
               n_rows=int(len(long)), per_fold_T_fam_mae=per_fold, metrics=table.to_dict(orient="records"),
               outputs={str(out / n): BL.sha256(out / n) for n in ("predictions_tfam.parquet", "metrics.csv")},
               versions=BL.versions())
    BL.write_json(out / "eval_report.json", rep)
    print("| set | target | model | n | MAE [95 % CI] | MAE of 0 | r |\n|---|---|---|---|---|---|---|")
    for r in table.itertuples():
        print(f"| {r.set} | {r.target} | {r.model} | {r.n:,} | {r.mae:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}] | {r.mae_zero:.3f} | {r.r:.3f} |")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
