#!/usr/bin/env python3
"""Unit tests of method_lines.py / orca_parse.py / gates.py; no QM, stdlib only.

  python tests/test_method_lines_gates.py

Builds synthetic ORCA outputs and checks that the defect the energy numbers do not reveal (SMD missing from the
FRAG strings) is really caught. The pass criterion is simple: correct inputs/outputs PASS, broken ones FAIL.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import gates  # noqa: E402
import method_lines as ml  # noqa: E402
import orca_parse as op  # noqa: E402

FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}" + ("" if cond else f"  — {detail}"))
    if not cond:
        FAIL.append(name)


# ──────────────────────────────────────────────────────────── synthetic inputs
EDA_GOOD = """! B3LYP D3BJ def2-TZVP SMD(water) NoSym EDA TightSCF
%maxcore 3500

%pal nprocs 1 end

%eda
  FRAG1 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"
  FRAG2 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"
  FRAG1_C 0
  FRAG1_M 1
  FRAG2_C 0
  FRAG2_M 1
end

* xyz 0 1
  C(1)   0.0 0.0 0.0
  C(2)   1.5 0.0 0.0
*
"""

FRAG_GOOD = """! B3LYP D3BJ def2-TZVP CPCM(water) NoSym TightSCF
%maxcore 3500

%cpcm
  smd true
  smdsolvent "water"
end

* xyz 0 1
  C   0.0 0.0 0.0
*
"""

# the form actually used for the earlier development dataset (CPCM in the header line + %cpcm block + no SMD in FRAG)
EDA_OLD = EDA_GOOD.replace("def2-TZVP SMD(water) NoSym EDA", "def2-TZVP CPCM(water) NoSym EDA") \
                  .replace('FRAG1 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"',
                           'FRAG1 "B3LYP D3BJ def2-TZVP CPCM(water) NoSym TightSCF"') \
                  .replace('FRAG2 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"',
                           'FRAG2 "B3LYP D3BJ def2-TZVP CPCM(water) NoSym TightSCF"') \
                  .replace("%pal nprocs 1 end\n", "%pal nprocs 1 end\n\n%cpcm\n  smd true\n  smdsolvent \"water\"\nend\n")


def test_method_lines():
    print("method_lines")
    check("올바른 eda.inp 통과", ml.check_eda_inp(EDA_GOOD) == [], str(ml.check_eda_inp(EDA_GOOD)))
    probs = ml.check_eda_inp(EDA_OLD)
    check("구 규칙 eda.inp 탈락", probs != [])
    check("  FRAG 의 SMD 누락을 지목", any("FRAG1 문자열에 SMD(water) 없음" in p for p in probs), str(probs))
    check("  %cpcm 블록을 지목", any("%cpcm" in p for p in probs), str(probs))
    check("  SMD 횟수를 지목", any("SMD(water) 가 1회" in p or "0회" in p for p in probs), str(probs))

    half = EDA_GOOD.replace('FRAG2 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"',
                            'FRAG2 "B3LYP D3BJ def2-TZVP CPCM(water) NoSym TightSCF"')
    check("FRAG2 만 빠져도 탈락", any("FRAG2" in p for p in ml.check_eda_inp(half)))

    bad_q = EDA_GOOD.replace("FRAG1_C 0", "FRAG1_C -1")
    check("전하 합 불일치 탈락", any("전하 불일치" in p for p in ml.check_eda_inp(bad_q)))

    check("올바른 frag.inp 통과", ml.check_frag_inp(FRAG_GOOD) == [], str(ml.check_frag_inp(FRAG_GOOD)))
    no_smd = FRAG_GOOD.replace("  smd true\n", "")
    check("frag.inp 에 smd true 없으면 탈락", any("smd true" in p for p in ml.check_frag_inp(no_smd)))
    check("frag.inp 에 EDA 키워드 있으면 탈락",
          any("EDA" in p for p in ml.check_frag_inp(FRAG_GOOD.replace("NoSym Tight", "NoSym EDA Tight"))))


# ──────────────────────────────────────────────────────── synthetic ORCA outputs
def orca_out(fspe: float, *, eps: float = op.EPS_SMD_WATER, smd: bool = True,
             version: str = "6.1.1", enuc: float = 123.45678901, table: bool = False,
             normal: bool = True) -> str:
    t = [f"Program Version {version}  - RELEASE -", ""]
    if smd:
        t += ["Your calculation utilizes the SMD solvation module", ""]
    t += ["CPCM SOLVATION MODEL", "CPCM parameters:",
          f"  Epsilon                                         ...      {eps:.4f}",
          f"  Nuclear Repulsion  :  {enuc:.8f} Eh", ""]
    if table:
        t += ["                         Energy Decomposition Analysis",
              "-" * 70,
              "     Energy Term                      Hartree         Kcal/mol",
              "-" * 70,
              "     Bond Energy                   -0.0100000000        -6.28",
              "     Orbital Energy                -0.0400000000       -25.10",
              "     Electrostatic Energy          -0.0300000000       -18.83",
              "     Pauli Energy                   0.1000000000        62.75",
              "     Delta E^0(XC)                 -0.0350000000       -21.96",
              "     Delta Dispersion              -0.0050000000        -3.14",
              "     Delta CPCM Dielectric          0.0020000000         1.26",
              "     Delta SMD CDS correction      -0.0020000000        -1.26",
              "-" * 70, ""]
    t += [f"SMD CDS free energy correction energy :   1.23456  Kcal/mol",
          f"FINAL SINGLE POINT ENERGY   {fspe:.9f}", ""]
    if normal:
        t += ["                             ****ORCA TERMINATED NORMALLY****",
              "TOTAL RUN TIME: 0 days 0 hours 1 minutes 0 seconds 0 msec"]
    return "\n".join(t)


def make_job(root: Path, *, good_inputs=True, frag_smd=True, enuc_mismatch=False) -> Path:
    """Synthetic reaction folder that must pass the checks. The numbers are chosen so the identities hold exactly."""
    d = root / "T00001"; d.mkdir(parents=True, exist_ok=True)
    (d / "eda.inp").write_text(EDA_GOOD if good_inputs else EDA_OLD)
    for s in ("frag1_dist", "frag1_rel", "frag2_dist", "frag2_rel"):
        (d / f"{s}.inp").write_text(FRAG_GOOD)
    # energies: the table's Bond (-0.01 Eh) equals the eda_frag difference exactly
    E = {"eda": -200.0, "eda_frag1": -120.0, "eda_frag2": -79.99,          # bond = -0.01 Eh
         "frag1_dist": -119.995, "frag1_rel": -120.000,
         "frag2_dist": -79.985, "frag2_rel": -79.990}
    (d / "eda.out").write_text(orca_out(E["eda"], table=True))
    (d / "eda_frag1.out").write_text(orca_out(E["eda_frag1"], smd=frag_smd,
                                              eps=op.EPS_SMD_WATER if frag_smd else op.EPS_CPCM_WATER,
                                              enuc=11.0))
    (d / "eda_frag2.out").write_text(orca_out(E["eda_frag2"], smd=frag_smd,
                                              eps=op.EPS_SMD_WATER if frag_smd else op.EPS_CPCM_WATER,
                                              enuc=22.0))
    (d / "frag1_dist.out").write_text(orca_out(E["frag1_dist"], enuc=11.0 + (1.0 if enuc_mismatch else 0.0)))
    (d / "frag1_rel.out").write_text(orca_out(E["frag1_rel"], enuc=11.5))
    (d / "frag2_dist.out").write_text(orca_out(E["frag2_dist"], enuc=22.0))
    (d / "frag2_rel.out").write_text(orca_out(E["frag2_rel"], enuc=22.5))
    return d


def test_parse_and_gates():
    print("orca_parse / gates")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d = make_job(root)
        e = op.energies(d)
        check("FSPE 7개 읽힘", len(e) == 7, str(sorted(e)))
        raw = op.eda_table(d / "eda.out")
        check("EDA 표 8행", len(raw) == 8, str(sorted(raw)))
        lab = op.asm(e, raw)
        check("d1 부호·크기", abs(lab["d1"] - 0.005 * op.EH_TO_KCAL) < 1e-6, f"{lab['d1']}")
        check("bsse_shift 존재", "bsse_shift_kcal" in lab)

        r = gates.evaluate(d, lab)
        check("정상 폴더는 전체 통과", r["pass"], str({k: v.get("problems", v.get("residual"))
                                                    for k, v in r["gates"].items() if not v["pass"]}))
        check("  G1 잔차 ~0", r["gates"]["g1_identity"]["residual"] < 1e-9)
        check("  G2 통과", r["gates"]["g2_sum6_minus_bond"]["pass"])
        check("  bond_reference 통과", r["gates"]["g_bond_reference"]["pass"])

        # 1) no SMD in the fragment outputs: the numbers are unchanged, but the uniformity check must catch it
        shutil.rmtree(d); d = make_job(root, frag_smd=False)
        r2 = gates.evaluate(d)
        check("조각 SMD 누락 → 탈락", not r2["pass"])
        probs = r2["gates"]["g_uniform_orca611_smd_water"]["problems"]
        check("  CPCM 유전율 80.1510 을 지목", any("80.151" in p for p in probs), str(probs[:4]))
        check("  G1 은 여전히 통과 (숫자로는 안 잡힘)", r2["gates"]["g1_identity"]["pass"])

        # 2) inputs in the form of the earlier development dataset (EDA_OLD)
        shutil.rmtree(d); d = make_job(root, good_inputs=False)
        r3 = gates.evaluate(d)
        check("구 규칙 입력 → 탈락", not r3["pass"])
        check("  audit 게이트가 지목", not r3["gates"]["g_audit_no_problems"]["pass"])

        # 3) nuclear repulsion mismatch (fragment geometries differ)
        shutil.rmtree(d); d = make_job(root, enuc_mismatch=True)
        r4 = gates.evaluate(d)
        check("핵반발 불일치 → 탈락", not r4["pass"])
        check("  audit 가 기하 차이를 지목",
              any("핵반발 불일치" in p for p in r4["gates"]["g_audit_no_problems"]["problems"]))

        # 4) different ORCA version
        shutil.rmtree(d); d = make_job(root)
        (d / "frag1_rel.out").write_text(orca_out(-120.0, version="6.0.1"))
        r5 = gates.evaluate(d)
        check("ORCA 버전 불일치 → 탈락", not r5["pass"])

        # 5) flags
        lab_neg = dict(lab, d1=-1.0)
        check("음의 변형 플래그", gates.flags(lab_neg)["flag_negative_strain"])
        check("비동시 플래그", gates.flags(lab, {"formed_d2": 3.5})["flag_asynchronous"])


def main() -> int:
    test_method_lines()
    test_parse_and_gates()
    print(f"\n{'모두 통과' if not FAIL else f'실패 {len(FAIL)}건: {FAIL}'}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
