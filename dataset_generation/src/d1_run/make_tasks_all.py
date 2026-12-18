#!/usr/bin/env python3
"""tasks_all.csv -- all 11,596 rows in one task list.

  python make_tasks_all.py           # write tasks_all.csv (needs rdkit: atom counts)
  python make_tasks_all.py --check   # check the format only, no recomputation (no rdkit): rows = tasks.csv minus
                                     # the excluded rows, pred_h > 0, largest first

Columns: the columns of tasks.csv + pred_h (expected wall-clock time in hours for one row on 8 KNL cores -- an
estimate, +/-50%)
  pred_h = (C - S)/8 + S/8 * (1/6.3 + 0.1)
    C = 0.18 * (atom count)^1.8      fit to the 7 successful trial rows: core hours occupied per row (8 cores,
                                     EDA on 1 core)
    S = 6.8 * (atom count/14)^2.07   core hours occupied by the trial-run sp stage (7-point fit)
    EDA with 8 processes: 6.3x speed-up for 8 processes on KNL (results/HW_REPORT.md); the 4 standalone fragment
    runs take about 10% of the EDA time
Order: largest pred_h first (ties keep the tasks.csv order) -- the worker slots take the longest rows first (LPT)
and then only rows that fit in the remaining time.
Excluded: T02935 (running in the trial job; left to finish). Finished trial rows stay in the list but are skipped
through their done marker.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXCLUDE = {"T02935"}


def pred_h(n_atoms: int) -> float:
    c = 0.18 * n_atoms ** 1.8
    s = 6.8 * (n_atoms / 14) ** 2.07
    return (c - s) / 8 + s / 8 * (1 / 6.3 + 0.1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(HERE / "tasks.csv"))
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--out", default=str(HERE / "tasks_all.csv"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rd = csv.DictReader(open(a.tasks)); cols = list(rd.fieldnames or []); T = [t for t in rd if t["job_id"] not in EXCLUDE]
    if a.check:
        p = Path(a.out)
        if not p.is_file():
            print("tasks_all.csv 없음"); return 1
        R = list(csv.DictReader(open(p)))
        ids_ok = sorted(r["task_id"] for r in R) == sorted(t["task_id"] for t in T)
        pr = [float(r.get("pred_h") or 0) for r in R]
        same = all({k: r[k] for k in cols} == t for r, t in zip(sorted(R, key=lambda r: r["task_id"]), sorted(T, key=lambda t: t["task_id"])))
        ok = ids_ok and same and all(x > 0 for x in pr) and pr == sorted(pr, reverse=True)
        print(f"tasks_all.csv: {len(R):,}행 · " + ("tasks.csv − T02935 와 같고 pred_h 큰 것부터" if ok else "형식이 다르다"))
        return 0 if ok else 1
    from rdkit import Chem
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    out = []
    for i, t in enumerate(T):
        n = Chem.AddHs(Chem.MolFromSmiles(man[t["job_id"]]["product_smiles"])).GetNumAtoms()
        out.append((-round(pred_h(n), 2), i, dict(t, pred_h=f"{pred_h(n):.2f}")))
    out.sort()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols + ["pred_h"], lineterminator="\n"); w.writeheader(); w.writerows(r for _, _, r in out)
    tmp = Path(a.out + ".tmp"); tmp.write_text(buf.getvalue()); tmp.replace(a.out)
    tot = sum(-p for p, _, _ in out)
    print(f"썼다: {a.out} · {len(out):,}행 · pred_h 합 {tot:,.0f} (KNL 8코어 칸시간) · 최대 {-out[0][0]:.1f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
