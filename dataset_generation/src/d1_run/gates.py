#!/usr/bin/env python3
"""Label gates of the DFT run (stage 1; stdlib only).

  g1_identity          |d1 + d2 + eint_spe − barrier|                  ≤ 1e-6
  g2_sum6_minus_bond   |Σ6 channels − Bond Energy|                     ≤ 0.11
  g3_channel_closure   |d1 + d2 + Σ6 channels + bsse_shift − barrier|  ≤ 0.11
  aux g_bond_reference    |E(AB) − E(eda_frag1) − E(eda_frag2) − Bond|     ≤ 0.02
      g_audit_no_problems fragment nuclear repulsion agrees (same geometry) + SMD 3 times in eda.inp
                          + charge/multiplicity
      g_uniform_orca611_smd_water  version, SMD, dielectric constant, CDS and normal termination of the 7 outputs

Why g2 and g3 are separate: when g1 holds, g3 becomes mathematically equal to g2
(Σ6 + shift = Σ6 + eint − bond ≈ eint). Both are kept anyway — when g1 breaks,
they show separately which side is the cause.

Seam term: bsse_shift_kcal = eint_spe − bond. d1, d2 use each fragment's own basis and the 6 channels the combined
basis, so if the 8-channel sum equals the barrier "exactly", the assembly is in fact wrong.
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
    """g1–g3, judged from the label numbers alone. lab is the output of orca_parse.asm() or a label.json."""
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
    """g_bond_reference: does the Bond Energy equal ORCA's own fragment SCF energy difference?"""
    t = {**DEFAULT_TOL, **(tol or {})}
    e = op.energies(job_dir)
    got = (e["eda"] - e["eda_frag1"] - e["eda_frag2"]) * op.EH_TO_KCAL
    r = abs(got - lab["bond"])
    return {"residual": r, "tol": t["bond_ref_tol"], "pass": r <= t["bond_ref_tol"],
            "bond_from_eda_frags": got, "bond_table": lab["bond"]}


_ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s*(:?\(\d+\))?\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def _real_atoms(path, tag: str | None):
    """Real atoms (element, coordinates) from the *xyz block of an input. With tag, only atoms marked '(tag)';
    ':' ghost atoms are skipped."""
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
            continue                                   # ghost atom
        if tag is not None and lab and lab.strip("()") != tag:
            continue
        out.append((el, tuple(float(m.group(i)) for i in (3, 4, 5))))
    return out


def _same_geometry(inp_eda, inp_frag, tag: str):
    """(max coordinate difference in Å, problem message). Each atom is paired with the nearest atom of the same
    element."""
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
    """g_audit_no_problems — geometry identity (nuclear repulsion) and input wording."""
    import method_lines as ml
    t = {**DEFAULT_TOL, **(tol or {})}
    d = op.sp_dir(job_dir)                 # wherever the ORCA files are: <job>/sp/ or <job>/
    problems: list[str] = []

    # 1) Do the fragment calculations inside the EDA (eda_fragk) and the standalone ones (fragk_dist) use the same
    #    geometry? ORCA writes eda_fragk.inp itself and rounds the coordinates to 7 decimals
    #    (measured on T00879: -2.82760494 → -2.8276050). So the nuclear repulsion energies in the outputs can
    #    differ at the 1e-6 Eh level even for the same geometry. Comparing the input coordinates directly matches
    #    what "same geometry" means. Without inputs (synthetic tests) it falls back to comparing nuclear repulsion.
    for k, (a, b) in enumerate((("eda_frag1", "frag1_dist"), ("eda_frag2", "frag2_dist")), start=1):
        ia, ib = d / f"{a}.inp", d / f"{b}.inp"
        if ia.is_file() and ib.is_file():
            dev, msg = _same_geometry(ia, ib, tag=str(k))
            if msg:
                problems.append(f"frag{k}: {msg}")
            elif dev > 1e-6:          # the 7-decimal rounding error is at most 5e-8 Å
                problems.append(f"frag{k}: 좌표가 다르다 (최대 {dev:.2e} Å)")
            continue
        na, nb = op.nuclear_repulsion(d / f"{a}.out"), op.nuclear_repulsion(d / f"{b}.out")
        if na is None or nb is None:
            problems.append(f"frag{k}: 핵반발 에너지를 읽지 못함 ({a}={na}, {b}={nb})")
        elif abs(na - nb) > t["enuc_tol_eh"]:
            problems.append(f"frag{k}: 핵반발 불일치 {na:.8f} vs {nb:.8f} Eh (기하가 다르다)")

    # 2) input wording (SMD 3 times, no %cpcm, charge and multiplicity)
    r = ml.check_job(d)
    problems += r["problems"]
    return {"pass": not problems, "problems": problems}


def flags(lab: dict, ts_info: dict | None = None, tol: dict | None = None) -> dict:
    """Properties that are only flagged, not failed."""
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
    """Full verdict for one reaction folder. Without lab, the label is assembled directly from the outputs."""
    d = Path(job_dir)
    sd = op.sp_dir(d)                    # folder with the ORCA outputs (<job>/sp/ or <job>/)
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
