#!/usr/bin/env python3
"""verify_job.py — 라벨이 나온 반응 하나의 독립 검사. 저장소 코드를 쓰지 않고 출력을 직접 다시 읽는다.

  python verify_job.py <job_dir>          # JSON 을 stdout 으로 (pack_job.sh 가 verify.json 으로 저장)

  gates.evaluate()       G1–G3, bond reference, 기하 동일성, SMD 균일성 (출력 7개 전부)
  method_lines.check_job SMD(water) 3곳(머리줄 + FRAG1 + FRAG2) · %cpcm 없음 · 단독 4개 smd true · 전하 합
  label.json 대조        저장소가 쓴 숫자 12개 = 출력에서 직접 다시 읽은 숫자 (|Δ| ≤ 1e-6 kcal/mol)

pass = 세 가지 모두 통과. 사용자 규칙: FRAG 문자열에서 SMD 가 빠지면 elst 가 약 −11 kcal/mol 틀어지고
cpcm 의 부호가 뒤집히는데, 항등식(G1–G3) 검사로는 잡히지 않는다 — 그래서 입력 문자열을 직접 본다.
"""
from __future__ import annotations

import json, sys, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LABEL_TOL_KCAL = 1e-6
MAP = {"d1": "d1_kcal", "d2": "d2_kcal", "eint_spe": "eint_spe_kcal", "barrier": "barrier_kcal",
       "elst": "elst_dft", "pauli_dft": "pauli_dft", "oi": "oi_dft", "disp": "disp_dft",
       "cpcm": "cpcm_dft", "cds": "cds_dft", "bond": "e_bond_kcal", "bsse_shift_kcal": "bsse_shift_kcal"}


def verify(jd) -> dict:
    jd = str(jd)
    out: dict = {"job_dir": jd}
    try:
        import gates
        r = gates.evaluate(jd)
        out["gates_pass"] = bool(r["pass"])
        out["gates"] = {k: {kk: vv for kk, vv in v.items() if kk in ("pass", "residual", "tol", "problems")}
                        for k, v in r["gates"].items()}
        out["flags"] = r.get("flags", {})
        L = json.loads((Path(jd) / "label.json").read_text())
        lab = r["label"]
        diffs = {v: abs(float(lab[k]) - float(L[v])) for k, v in MAP.items() if v in L}
        missing = [v for v in MAP.values() if v not in L]
        worst = max(diffs.values()) if diffs else None
        out["label_match"] = {"max_abs_diff_kcal": worst, "tol_kcal": LABEL_TOL_KCAL, "missing": missing,
                              "worst_key": max(diffs, key=diffs.get) if diffs else None}
        out["label_match_ok"] = (not missing) and worst is not None and worst <= LABEL_TOL_KCAL
    except Exception as e:  # noqa: BLE001
        out["gates_pass"] = False; out["gates_error"] = f"{type(e).__name__}: {e}"
        out["gates_traceback"] = traceback.format_exc()[-2000:]
        out["label_match_ok"] = False
    try:
        import method_lines as ml
        m = ml.check_job(jd)
        out["method_lines_ok"] = bool(m["ok"]); out["method_lines_problems"] = m["problems"]
    except Exception as e:  # noqa: BLE001
        out["method_lines_ok"] = False; out["method_lines_error"] = f"{type(e).__name__}: {e}"
    out["pass"] = bool(out.get("gates_pass")) and bool(out.get("method_lines_ok")) and bool(out.get("label_match_ok"))
    return out


def summary(d: dict) -> str:
    if d.get("pass"):
        return "통과"
    bad = [k for k, v in (d.get("gates") or {}).items() if not v.get("pass")]
    if not d.get("label_match_ok"):
        bad.append("label_match " + json.dumps(d.get("label_match"), ensure_ascii=False, default=str))
    return "탈락 " + str(d.get("method_lines_problems") or d.get("gates_error") or d.get("method_lines_error") or bad)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__); raise SystemExit(2)
    print(json.dumps(verify(sys.argv[1]), indent=1, default=str, ensure_ascii=False))
