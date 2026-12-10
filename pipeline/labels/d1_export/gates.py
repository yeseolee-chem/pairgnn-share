#!/usr/bin/env python3
"""SPEC_D1_RUN §7.2 라벨 게이트 (stdlib 만).

  G1 g1_identity          |d1 + d2 + eint_spe − barrier|                  ≤ 1e-6
  G2 g2_sum6_minus_bond   |Σ6채널 − Bond Energy|                           ≤ 0.11
  G3 g3_channel_closure   |d1 + d2 + Σ6채널 + bsse_shift − barrier|         ≤ 0.11
  보조 g_bond_reference   |E(AB) − E(eda_frag1) − E(eda_frag2) − Bond|     ≤ 0.02
      g_audit_no_problems 조각 핵반발 일치(같은 기하) + eda.inp 의 SMD 3회 + 전하·다중도
      g_uniform_orca611_smd_water  출력 7개의 버전·SMD·유전율·CDS·정상종료

왜 G2 와 G3 가 따로인가: G3 는 G1 이 성립하면 수학적으로 G2 와 같아진다
(Σ6+shift = Σ6 + eint − bond ≈ eint). 그래도 둘 다 둔다 — G1 이 깨졌을 때
어느 쪽이 원인인지 분리해서 보여 주기 때문이다.

이음매 항: bsse_shift_kcal = eint_spe − bond. d1,d2 는 자기 basis, 6채널은 합친 basis라
8채널 합이 barrier 와 "정확히" 같으면 오히려 조립이 틀린 것이다 (§1.3).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import orca_parse as op

DEFAULT_TOL = {
    "identity_tol": 1.0e-6,
    "closure_tol": 0.11,
    "bond_ref_tol": 0.02,
    "enuc_tol_eh": 1.0e-6,
    "d_min_kcal": -0.5,
    "forming_max_A": 3.0,
}


def label_gates(lab: dict, tol: dict | None = None) -> dict:
    """라벨 숫자만으로 판정되는 G1–G3. lab 은 orca_parse.asm() 또는 label.json."""
    t = {**DEFAULT_TOL, **(tol or {})}
    d1, d2 = lab["d1"], lab["d2"]
    eint, barrier = lab["eint_spe"], lab["barrier"]
    s6, bond = lab["sum6"], lab["bond"]
    shift = lab.get("bsse_shift_kcal", eint - bond)
    r1 = abs(d1 + d2 + eint - barrier)
    r2 = abs(s6 - bond)
    r3 = abs(d1 + d2 + s6 + shift - barrier)
    return {
        "g1_identity": {"residual": r1, "tol": t["identity_tol"], "pass": r1 <= t["identity_tol"]},
        "g2_sum6_minus_bond": {"residual": r2, "tol": t["closure_tol"], "pass": r2 <= t["closure_tol"]},
        "g3_channel_closure": {"residual": r3, "tol": t["closure_tol"], "pass": r3 <= t["closure_tol"]},
    }


def bond_reference_gate(job_dir, lab: dict, tol: dict | None = None) -> dict:
    """Bond Energy 가 ORCA 자신의 조각 SCF 차이와 같은가 (§7.2 g_bond_reference)."""
    t = {**DEFAULT_TOL, **(tol or {})}
    e = op.energies(job_dir)
    got = (e["eda"] - e["eda_frag1"] - e["eda_frag2"]) * op.EH_TO_KCAL
    r = abs(got - lab["bond"])
    return {"residual": r, "tol": t["bond_ref_tol"], "pass": r <= t["bond_ref_tol"],
            "bond_from_eda_frags": got, "bond_table": lab["bond"]}


_ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s*(:?\(\d+\))?\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def _real_atoms(path, tag: str | None):
    """입력의 *xyz 블록에서 실제 원자 (원소, 좌표). tag 가 있으면 '(tag)' 표시 원자만, ':' 유령은 뺀다."""
    out, inblk = [], False
    for line in open(path, errors="replace"):
        if line.strip().lower().startswith("*xyz") or line.strip().lower().startswith("* xyz"):
            inblk = True; continue
        if inblk and line.strip().startswith("*"):
            break
        if not inblk:
            continue
        m = _ATOM.match(line)
        if not m:
            continue
        el, lab = m.group(1), m.group(2) or ""
        if lab.startswith(":"):
            continue                                   # 유령 원자
        if tag is not None and lab and lab.strip("()") != tag:
            continue
        out.append((el, tuple(float(m.group(i)) for i in (3, 4, 5))))
    return out


def _same_geometry(inp_eda, inp_frag, tag: str):
    """(최대 좌표 차 Å, 문제 문구). 원소가 같은 가장 가까운 원자끼리 짝짓는다."""
    import math
    A = _real_atoms(inp_eda, tag)
    B = _real_atoms(inp_frag, None)
    if not A or not B:
        return 0.0, f"좌표를 읽지 못함 ({len(A)}/{len(B)} 원자)"
    if sorted(e for e, _ in A) != sorted(e for e, _ in B):
        return 0.0, f"원자 구성이 다르다 ({len(A)} vs {len(B)} 원자)"
    dev = 0.0
    for el, p in A:
        dev = max(dev, min(math.dist(p, q) for e2, q in B if e2 == el))
    return dev, ""


def audit_gate(job_dir, tol: dict | None = None) -> dict:
    """§7.2 g_audit_no_problems — 기하 동일성(핵반발)과 입력 문구."""
    import method_lines as ml
    t = {**DEFAULT_TOL, **(tol or {})}
    d = op.sp_dir(job_dir)                 # <job>/sp/ 든 <job>/ 든 ORCA 파일이 있는 곳
    problems: list[str] = []

    # 1) EDA 안의 조각 계산(eda_fragk)과 단독 계산(fragk_dist)이 같은 기하인가.
    #    ORCA 는 eda_fragk.inp 를 스스로 만들며 좌표를 소수 7자리로 반올림한다
    #    (T00879 실측: -2.82760494 → -2.8276050). 그래서 출력의 핵반발 에너지끼리는
    #    1e-6 Eh 수준으로 어긋날 수 있다 — 기하가 같아도. 입력 좌표를 직접 비교하는 것이
    #    "같은 기하" 라는 원래 뜻에 맞다. 입력이 없으면(합성 시험) 핵반발 비교로 돌아간다.
    for k, (a, b) in enumerate((("eda_frag1", "frag1_dist"), ("eda_frag2", "frag2_dist")), start=1):
        ia, ib = d / f"{a}.inp", d / f"{b}.inp"
        if ia.is_file() and ib.is_file():
            dev, msg = _same_geometry(ia, ib, tag=str(k))
            if msg:
                problems.append(f"frag{k}: {msg}")
            elif dev > 1e-6:          # 7자리 반올림 오차는 5e-8 Å 이하
                problems.append(f"frag{k}: 좌표가 다르다 (최대 {dev:.2e} Å)")
            continue
        na, nb = op.nuclear_repulsion(d / f"{a}.out"), op.nuclear_repulsion(d / f"{b}.out")
        if na is None or nb is None:
            problems.append(f"frag{k}: 핵반발 에너지를 읽지 못함 ({a}={na}, {b}={nb})")
        elif abs(na - nb) > t["enuc_tol_eh"]:
            problems.append(f"frag{k}: 핵반발 불일치 {na:.8f} vs {nb:.8f} Eh (기하가 다르다)")

    # 2) 입력 문구 (SMD 3회, %cpcm 없음, 전하·다중도)
    r = ml.check_job(d)
    problems += r["problems"]
    return {"pass": not problems, "problems": problems}


def flags(lab: dict, ts_info: dict | None = None, tol: dict | None = None) -> dict:
    """탈락이 아니라 표시만 하는 것들 (§7.2 마지막 줄)."""
    t = {**DEFAULT_TOL, **(tol or {})}
    f = {
        "flag_negative_strain": lab["d1"] < t["d_min_kcal"] or lab["d2"] < t["d_min_kcal"],
        "flag_pauli_nonpositive": lab["pauli_dft"] <= 0,
        "flag_oi_nonnegative": lab["oi"] >= 0,
    }
    if ts_info:
        d2a = ts_info.get("formed_d2")
        f["flag_asynchronous"] = (d2a is not None and d2a > t["forming_max_A"])
    return f


def evaluate(job_dir, lab: dict | None = None, ts_info: dict | None = None,
             tol: dict | None = None) -> dict:
    """반응 폴더 하나의 전체 판정. lab 이 없으면 출력에서 직접 조립한다."""
    d = Path(job_dir)
    sd = op.sp_dir(d)                    # ORCA 출력이 있는 폴더 (<job>/sp/ 또는 <job>/)
    if lab is None:
        lab = op.asm(op.energies(sd), op.eda_table(sd / "eda.out"))
    g = label_gates(lab, tol)
    g["g_bond_reference"] = bond_reference_gate(sd, lab, tol)
    g["g_audit_no_problems"] = audit_gate(sd, tol)
    uok, uprob = op.check_uniform_orca611_smd_water(sd)
    g["g_uniform_orca611_smd_water"] = {"pass": uok, "problems": uprob}
    all_pass = all(v["pass"] for v in g.values())
    return {"job": str(d), "pass": all_pass, "gates": g,
            "flags": flags(lab, ts_info, tol), "label": lab}


def main() -> int:
    import sys
    if len(sys.argv) < 2:
        print(__doc__)
        print("사용법: python gates.py <job_dir> [...]")
        return 2
    bad = 0
    for j in sys.argv[1:]:
        try:
            r = evaluate(j)
        except Exception as e:  # noqa: BLE001
            bad += 1; print(f"[ERROR] {j}: {type(e).__name__}: {e}"); continue
        bad += 0 if r["pass"] else 1
        print(f"[{'PASS' if r['pass'] else 'FAIL'}] {j}")
        for k, v in r["gates"].items():
            if "residual" in v:
                print(f"    {k:28s} {v['residual']:.3e} ≤ {v['tol']}  {'ok' if v['pass'] else 'FAIL'}")
            else:
                print(f"    {k:28s} {'ok' if v['pass'] else 'FAIL'}")
                for p in v.get("problems", [])[:6]:
                    print(f"        - {p}")
        on = [k for k, v in r["flags"].items() if v]
        if on:
            print(f"    flags: {', '.join(on)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
