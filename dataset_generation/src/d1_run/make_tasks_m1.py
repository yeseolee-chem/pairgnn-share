#!/usr/bin/env python3
"""Build the task list tasks_m1.csv of the first production batch (manifest stage 1) from tasks.csv (the bundled
tasks.csv is not modified).

  python make_tasks_m1.py            # write tasks_m1.csv and print the row count per priority
  python make_tasks_m1.py --check    # write nothing; only check that the existing tasks_m1.csv has the same content

Rows included: manifest stage == 1 (2,956 rows) minus the 2 carbonyl ylide rows run in the trial run (T02894, T02935).
  (Those 2 rows keep their trial-run results. The other trial rows of this batch stay in the list but are already
  finished and are not recomputed.)
Priority (priority column; the worker takes rows in file order, so the rows are written in priority order)
  0  3 probe rows: T02373, T02565, T02741
  1  rows of this batch that are not carbonyl ylides (2,362 rows)
  2  carbonyl ylides with skeleton A, Ap, AppE, AppZ, B, Bp, C, Cp (427 rows, probes excluded)
  3  carbonyl ylides with skeleton `D`, `Dp`, `DppC`, `DppT` (162 rows, the 2 trial rows excluded)
Within a priority, the largest heavy-atom count comes first (ties keep the tasks.csv order): in a generation where
everything runs at once, reactions of similar size land on the same node, so a node waits less for its slowest
reaction, and the reactions that take longest start first.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBES = ("T02373", "T02565", "T02741")
PILOT_CY = ("T02894", "T02935")
G2 = {"A", "Ap", "AppE", "AppZ", "B", "Bp", "C", "Cp"}
G3 = {"D", "Dp", "DppC", "DppT"}
EXPECT = {0: 3, 1: 2362, 2: 427, 3: 162}


def build(tasks_path: Path, manifest_path: Path) -> tuple[list[str], list[dict], dict[int, int]]:
    man = {r["job_id"]: r for r in csv.DictReader(open(manifest_path))}
    rd = csv.DictReader(open(tasks_path))
    cols = list(rd.fieldnames or [])
    out: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    for t in rd:
        m = man[t["job_id"]]
        if m["stage"] != "1" or t["job_id"] in PILOT_CY:
            continue
        if t["job_id"] in PROBES:
            p = 0
        elif m["dipole"] != "carbonyl ylide":
            p = 1
        elif m["skeleton"] in G2:
            p = 2
        elif m["skeleton"] in G3:
            p = 3
        else:
            raise SystemExit(f"{t['job_id']}: 카르보닐 일라이드인데 골격 {m['skeleton']} 이 어느 묶음에도 없다")
        out[p].append(dict(t, priority=str(p)))
    nh = lambda r: int(man[r["job_id"]]["n_heavy"])
    rows = [r for p in sorted(out) for r in sorted(out[p], key=lambda r: -nh(r))]   # stable sort: ties keep their order
    counts = {p: len(v) for p, v in out.items()}
    return cols, rows, counts


def render(cols: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(HERE / "tasks.csv"))
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--out", default=str(HERE / "tasks_m1.csv"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--held", default=str(HERE / "tasks_held.csv"), help="§9 보류 판정이 옮긴 행 (있으면 목록에서 뺀다)")
    a = ap.parse_args()
    cols, rows, counts = build(Path(a.tasks), Path(a.manifest))
    held = {t["task_id"] for t in csv.DictReader(open(a.held))} if Path(a.held).is_file() else set()
    if held:                                   # held rows were moved to tasks_held.csv
        print(f"보류(tasks_held.csv) {len(held)}행은 목록에서 뺀다")
        rows = [r for r in rows if r["task_id"] not in held]
    text = render(cols, rows)
    print("우선순위별 행 수: " + " · ".join(f"{p}: {n:,}" for p, n in sorted(counts.items())) + f" · 합 {len(rows):,}")
    bad = [p for p, n in EXPECT.items() if counts.get(p) != n]
    if bad:
        print(f"⚠ FIX1 §9 의 행 수와 다르다: 우선순위 {bad} (기대 {EXPECT})"); return 1
    if a.check:
        same = Path(a.out).is_file() and Path(a.out).read_text() == text
        print("tasks_m1.csv: " + ("같다" if same else "다르다 또는 없다")); return 0 if same else 1
    tmp = Path(a.out + ".tmp"); tmp.write_text(text); tmp.replace(a.out)
    print(f"썼다: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
