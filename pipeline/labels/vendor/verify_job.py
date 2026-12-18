#!/usr/bin/env python3
"""verify_job.py — independent check of one labelled reaction. Does not use the repository code; re-reads
the outputs directly.

  python verify_job.py <job_dir>          # JSON to stdout (pack_job.sh saves it as verify.json)

  gates.evaluate()       energy identities, bond reference, geometry identity, SMD uniformity (all 7 outputs)
  method_lines.check_job SMD(water) in 3 places (header line + FRAG1 + FRAG2) · no %cpcm · smd true in the
                         4 standalone inputs · charge sum
  label.json comparison  the 12 numbers written by the repository = the numbers re-read from the outputs
                         (|Δ| ≤ 1e-6 kcal/mol)

pass = all three pass. Why the input strings are read directly: if SMD is missing from the FRAG strings,
elst is off by about −11 kcal/mol and the sign of cpcm flips, which the identity checks (gates.py) do not catch.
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
