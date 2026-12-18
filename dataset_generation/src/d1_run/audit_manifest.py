#!/usr/bin/env python3
"""Check d1_manifest.csv and tasks.csv against the expected design counts (EXPECT) (no QM, stdlib only).

The expected numbers are not taken on trust: every count is recomputed from the files, so a mismatch shows up at once.
  python audit_manifest.py            # summary
  python audit_manifest.py --json     # also write manifest_audit.json (machine-readable)
"""
from __future__ import annotations

import collections, csv, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

EXPECT = {                                   # expected counts of the reaction design
    "rows": 11596,
    "cells": 6460,
    "regio_reactions": 8226,
    "sibling_reactions": 2410,
    "sib2": 1930, "sib4": 480,
    "elements": {"H", "C", "N", "O", "F", "Si", "S", "Cl", "Br"},
    "n_heavy_median": 17, "n_heavy_max": 30,
    "stage_cum": {1: 2956, 2: 5836, 3: 8716, 4: 11596},
    "dipole": {"nitrile oxide": 2096, "azide": 2096, "azomethine ylide": 2334,
               "nitrone": 2736, "carbonyl ylide": 2334},
    "skeleton": {"A": 1045, "Ap": 808, "AppE": 645, "AppZ": 645, "B": 2570, "Bp": 1290,
                 "C": 1045, "Cp": 405, "D": 1045, "Dp": 808, "DppC": 645, "DppT": 645},
}
ELEM = re.compile(r"(Cl|Br|Si|[BCNOFPSIHK])")   # element extraction from SMILES (valid only for this dataset)


def read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cmp_line(name, got, exp):
    ok = got == exp
    return ok, f"  [{'OK' if ok else 'MISMATCH'}] {name}: {got}" + ("" if ok else f"  (스펙 {exp})")


def main():
    rows = read(HERE / "d1_manifest.csv")
    tasks = read(HERE / "tasks.csv")
    ptasks = read(HERE / "pilot_tasks.csv")
    pman = read(HERE / "pilot_manifest.csv")
    res, out = {}, []
    allok = True

    def chk(name, got, exp):
        nonlocal allok
        ok, line = cmp_line(name, got, exp)
        allok &= ok; out.append(line); res[name] = {"got": got, "expected": exp, "ok": ok}

    chk("행 수", len(rows), EXPECT["rows"])
    chk("job_id 유일", len(set(r["job_id"] for r in rows)), EXPECT["rows"])
    chk("job_id 범위", f'{rows[0]["job_id"]}–{rows[-1]["job_id"]}', "T00001–T11596")
    chk("ts_id 유일", len(set(r["ts_id"] for r in rows)), EXPECT["rows"])
    chk("반응물 조합(cell_id)", len(set(r["cell_id"] for r in rows)), EXPECT["cells"])
    chk("regio 까지 구분", len(set((r["cell_id"], r["regio"]) for r in rows)), EXPECT["regio_reactions"])

    sib = collections.Counter((r["cell_id"], r["regio"]) for r in rows)
    multi = {k: v for k, v in sib.items() if v > 1}
    chk("형제 있는 반응", len(multi), EXPECT["sibling_reactions"])
    chk("  형제 2개", sum(1 for v in multi.values() if v == 2), EXPECT["sib2"])
    chk("  형제 4개", sum(1 for v in multi.values() if v == 4), EXPECT["sib4"])
    bad_ns = [r["job_id"] for r in rows if int(r["n_siblings"]) != sib[(r["cell_id"], r["regio"])]]
    chk("n_siblings 열이 실제와 일치", len(bad_ns), 0)

    chk("dipole 분포", dict(collections.Counter(r["dipole"] for r in rows)), EXPECT["dipole"])
    chk("skeleton 분포", dict(collections.Counter(r["skeleton"] for r in rows)), EXPECT["skeleton"])
    stage = collections.Counter(int(r["stage"]) for r in rows)
    chk("부착 단계 누적", {s: sum(v for k, v in stage.items() if k <= s) for s in (1, 2, 3, 4)},
        EXPECT["stage_cum"])

    heavy = sorted(int(r["n_heavy"]) for r in rows)
    chk("무거운 원자 중앙값", heavy[len(heavy) // 2], EXPECT["n_heavy_median"])
    chk("무거운 원자 최대", heavy[-1], EXPECT["n_heavy_max"])

    elems = set()
    for r in rows:
        elems |= set(ELEM.findall(r["rxn_smiles"]))
    chk("원소 집합", sorted(elems), sorted(EXPECT["elements"]))
    chk("전하 전부 0", sorted(set(r["charge"] for r in rows)), ["0"])
    chk("다중도 전부 1", sorted(set(r["mult"] for r in rows)), ["1"])

    si_rows = [r for r in rows if "Si" in r["rxn_smiles"]]
    out.append(f"  [info] Si 포함 행: {len(si_rows)}  (스펙 §4.4 는 576행이라 적음)")
    res["si_rows"] = len(si_rows)

    # consistency with tasks.csv
    chk("tasks 행 수", len(tasks), EXPECT["rows"])
    chk("tasks job_id == manifest", sorted(t["job_id"] for t in tasks) == sorted(r["job_id"] for r in rows), True)
    chk("tasks 우선순위 == stage", all(t["priority"] == m["stage"] for t, m in
                                      zip(sorted(tasks, key=lambda x: x["job_id"]),
                                          sorted(rows, key=lambda x: x["job_id"]))), True)
    chk("tasks 단계 문자열 단일", sorted(set(t["stages"] for t in tasks)),
        ["ts;stereo;ref;inputs;sp;label"])

    # trial run
    chk("파일럿 행 수", len(pman), 12)
    chk("파일럿 D0 대조 2행", sorted(r["job_id"] for r in pman if r["kind"] != "D1"), ["C0020", "C0105"])
    pm_ids = set(r["job_id"] for r in pman) - {"C0020", "C0105"}
    chk("파일럿 D1 10행이 본 매니페스트에 있음", pm_ids <= set(r["job_id"] for r in rows), True)
    chk("파일럿 tasks 행 수", len(ptasks), 12)

    # does the main run include the trial rows? (same scratch folder, so they are not computed again)
    chk("본 tasks 가 파일럿 D1 10행 포함", pm_ids <= set(t["job_id"] for t in tasks), True)

    print("\n".join(out))
    print(f"\n{'모두 일치' if allok else '불일치 있음 — 위 MISMATCH 줄 확인'}")
    if "--json" in sys.argv:
        json.dump(res, open(HERE / "manifest_audit.json", "w"), indent=2, ensure_ascii=False, default=str)
        print("manifest_audit.json 기록")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
