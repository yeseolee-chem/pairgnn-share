#!/usr/bin/env python3
"""Compare the variants 1-6 with the full model; antisymmetry and transitivity of the predictions.

    python ablation/evaluate.py [--out DIR] [--data DIR]

Reads DIR/units (train_units.py) and writes DIR/results, over every within-family test pair of the five folds:
  comparison.csv   per variant and target: MAE of the full model and of the variant, d = MAE(variant) - MAE(full)
                   with a 95 % interval and two-sided p from 2,000 core bootstrap resamples, r = d / MAE(full) with its
                   interval, Holm-adjusted p over the four targets, verdict (full model better / variant better /
                   no difference at Holm p < 0.05), equivalent (r upper bound <= 5 % on all four targets)
  full_model.csv   MAE of the full model with its interval and the MAE of predicting zero, per target
  consistency.csv  per model: |f(i,j) + f(j,i)| over the test pairs, |f(i,i)| over the test reactions and
                   |f(x,z) - f(x,y) - f(y,z)| over 20,000 random same-family test triplets per fold (kcal/mol)
"""
from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import variants as A  # noqa: E402

N_RESAMPLES, BOOT_SEED = 2000, 20261019
N_TRIPLETS, TRIPLET_SEED = 20000, 20261130
MARGIN = 0.05


def bootstrap(errors_x, errors_b, cores) -> dict:
    abs_x, abs_b = np.abs(errors_x), np.abs(errors_b)
    unique, index = np.unique(cores, return_inverse=True)
    sum_x, sum_b, count = np.bincount(index, abs_x), np.bincount(index, abs_b), np.bincount(index)
    rng = np.random.default_rng(BOOT_SEED)
    n = len(unique)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(N_RESAMPLES)])
    n_w = w @ count
    mae_x, mae_b = (w @ sum_x) / n_w, (w @ sum_b) / n_w
    diff = mae_x - mae_b
    d = abs_x.mean() - abs_b.mean()
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p = min(1.0, 2 * min((1 + (diff <= 0).sum()) / (N_RESAMPLES + 1), (1 + (diff >= 0).sum()) / (N_RESAMPLES + 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_lo, r_hi = np.percentile((mae_x - mae_b) / mae_b, [2.5, 97.5])
        r = d / abs_b.mean()
    return dict(n=len(abs_x), n_cores=n, d=float(d), ci_lo=float(lo), ci_hi=float(hi), p=float(p), r=float(r),
                r_lo=float(r_lo), r_hi=float(r_hi))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p, kind="mergesort")):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def load_variant(units: Path, variant: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    names = [units / f"{variant}__f{k}.parquet" for k in range(A.N_FOLDS)]
    if not all(p.is_file() for p in names):
        return None
    pairs = pd.concat([pd.read_parquet(p) for p in names], ignore_index=True)
    selfs = pd.concat([pd.read_parquet(units / f"{variant}__f{k}_self.parquet").assign(fold=k) for k in range(A.N_FOLDS)],
                      ignore_index=True)
    return pairs.sort_values(["fold", "i_rxn", "j_rxn"], kind="mergesort").reset_index(drop=True), selfs


def triplets(fold: int, reactions: np.ndarray, families: list) -> np.ndarray:
    keep = {int(r) for r in reactions}
    out = set()
    for members in families:
        out.update(combinations(sorted(int(r) for r in members if int(r) in keep), 3))
    found = np.array(sorted(out), dtype=int).reshape(-1, 3)
    if len(found) <= N_TRIPLETS:
        return found
    rng = np.random.default_rng(TRIPLET_SEED + fold)
    return found[np.sort(rng.choice(len(found), size=N_TRIPLETS, replace=False))]


def stats(values) -> dict:
    v = np.asarray(values, float)
    return dict(mean=float(v.mean()), p95=float(np.percentile(v, 95)), max=float(v.max()))


def consistency(pairs: pd.DataFrame, selfs: pd.DataFrame, families: list) -> dict:
    out = {t: dict(anti=[], self=[], trans=[]) for t in A.TARGETS}
    for k, part in pairs.groupby("fold", sort=True):
        series = {t: pd.Series(part[f"yhat_{t}"].to_numpy(), index=pd.MultiIndex.from_arrays([part.i_rxn, part.j_rxn]))
                  for t in A.TARGETS}
        test = np.unique(np.r_[part.i_rxn, part.j_rxn])
        x, y, z = triplets(int(k), test, families).T
        own = selfs[selfs.fold == k]
        for t in A.TARGETS:
            out[t]["anti"].append(np.abs(part[f"yhat_{t}"].to_numpy() + part[f"rev_{t}"].to_numpy()))
            out[t]["self"].append(np.abs(own[f"self_{t}"].to_numpy()))
            f = series[t]
            out[t]["trans"].append(np.abs(f.loc[list(zip(x, z))].to_numpy() - f.loc[list(zip(x, y))].to_numpy()
                                          - f.loc[list(zip(y, z))].to_numpy()))
    rows = {t: {m: stats(np.concatenate(v)) for m, v in out[t].items()} for t in A.TARGETS}
    rows["all"] = {m: stats(np.concatenate([np.concatenate(out[t][m]) for t in A.TARGETS])) for m in ("anti", "self", "trans")}
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("ABLATION_OUT", REPO / "work" / "ablation")))
    ap.add_argument("--data", type=Path, default=REPO / "pipeline" / "model" / "data")
    args = ap.parse_args()
    units, results = args.out / "units", args.out / "results"
    fam = pd.read_csv(args.data / "families.csv")
    families = [np.sort(g.rxn_id.to_numpy(int)) for _, g in fam.groupby("family", sort=True)]
    loaded = {variant: load_variant(units, variant) for variant in A.VARIANTS}
    missing = [variant for variant, v in loaded.items() if v is None]
    if A.FULL in missing:
        raise SystemExit(f"units of the full model ({A.FULL}) missing in {units}")
    if missing:
        print(f"skipped (units missing): {missing}")
    loaded = {variant: v for variant, v in loaded.items() if v is not None}

    rows, full_rows = [], []
    full = loaded[A.FULL][0]
    for t in A.TARGETS:
        e = (full[f"yhat_{t}"] - full[f"y_{t}"]).to_numpy()
        s = bootstrap(e, np.zeros(len(e)), full.core.to_numpy())
        full_rows.append(dict(target=t, n=s["n"], n_cores=s["n_cores"], mae=s["d"], ci_lo=s["ci_lo"], ci_hi=s["ci_hi"],
                              mae_zero=float(np.abs(full[f"y_{t}"]).mean())))
    for variant, (frame, _) in loaded.items():
        if variant == A.FULL:
            continue
        if not (np.array_equal(frame.i_rxn, full.i_rxn) and np.array_equal(frame.j_rxn, full.j_rxn)):
            raise SystemExit(f"{variant}: test pairs differ from the full model's")
        group = []
        for t in A.TARGETS:
            ex = (frame[f"yhat_{t}"] - frame[f"y_{t}"]).to_numpy()
            eb = (full[f"yhat_{t}"] - full[f"y_{t}"]).to_numpy()
            group.append(dict(variant=variant, change=A.VARIANTS[variant].change, target=t, mae_full=float(np.abs(eb).mean()),
                              mae_variant=float(np.abs(ex).mean()), **bootstrap(ex, eb, frame.core.to_numpy())))
        equivalent = all(g["r_hi"] <= MARGIN for g in group)
        for g, p in zip(group, holm([g["p"] for g in group])):
            g["p_holm"] = float(p)
            g["verdict"] = ("full model better" if g["d"] > 0 else "variant better") if p < 0.05 else "no difference"
            g["equivalent"] = equivalent
        rows += group

    cons = []
    for variant, (pairs, selfs) in loaded.items():
        for target, values in consistency(pairs, selfs, families).items():
            cons.append(dict(variant=variant, target=target, **{f"{m}_{s}": v for m, d in values.items() for s, v in d.items()}))

    results.mkdir(parents=True, exist_ok=True)
    for name, table in (("comparison", rows), ("full_model", full_rows), ("consistency", cons)):
        pd.DataFrame(table).to_csv(results / f"{name}.csv", index=False)
    print("MAE (kcal/mol), full model: " + ", ".join(f"{r['target']} {r['mae']:.3f}" for r in full_rows))
    if rows:
        shown = pd.DataFrame(rows).pivot(index="variant", columns="target", values="mae_variant")
        print(shown[list(A.TARGETS)].round(3).to_string())
    print(f"-> {results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
