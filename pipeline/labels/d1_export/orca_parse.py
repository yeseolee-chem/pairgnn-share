#!/usr/bin/env python3
"""ORCA 6.1.1 출력 읽기 — 라벨 조립과 균일성 게이트가 쓰는 최소 기능 (stdlib 만).

SPEC_D1_RUN §1.3, §7.2.
라벨 숫자 자체는 저장소의 `label_true/scripts/stage3_parse.py` 가 만든다. 이 파일은
게이트가 필요로 하는 **교차 확인용** 읽기를 한다 (같은 값을 다른 코드로 한 번 더 읽어
파서 결함을 드러내는 용도이기도 하다).

가장 쓸모 있는 진단 한 줄
------------------------
SMD 가 실제로 걸린 계산은 유전율이 **78.3550**, `CPCM(water)` 만 걸린 계산은 **80.1510** 이다.
`%eda` 의 FRAG 문자열에서 SMD 가 빠지면 `eda_frag*.out` 에 80.1510 이 찍힌다.
`elst` 가 약 −11 kcal/mol 틀어지고 `cpcm` 의 부호가 뒤집히지만 G1~G3 항등식은 그대로
성립하므로, 이 유전율 값과 SMD 모듈 줄이 유일하게 빠른 증거다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

EH_TO_KCAL = 627.5094740631
EPS_SMD_WATER = 78.3550      # SMD(water)
EPS_CPCM_WATER = 80.1510     # CPCM(water) — 조각 출력에서 이 값이 보이면 FRAG 문자열에 SMD 누락
EPS_TOL = 1e-3
ORCA_VERSION = "6.1.1"

SPES = ("eda", "frag1_dist", "frag1_rel", "frag2_dist", "frag2_rel")
EDA_OUTS = ("eda", "eda_frag1", "eda_frag2")
ALL_OUTS = ("eda", "eda_frag1", "eda_frag2", "frag1_dist", "frag1_rel", "frag2_dist", "frag2_rel")

_FSPE = re.compile(r"^FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", re.M)
_VERSION = re.compile(r"Program Version\s+(\S+)")
_EPS = re.compile(r"^\s*Epsilon\s+\.+\s+(\d+\.\d+)", re.M)
_ENUC = re.compile(r"Nuclear Repulsion\s*:?\s*(?:ENuc)?\s*\.*\s*(-?\d+\.\d+)")
_TABLE = re.compile(r"Energy Term\s+Hartree\s+Kcal/mol\s*\n\s*-+\s*\n(.*?)\n\s*-+", re.S)
_ROW = re.compile(r"^\s+(.+?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$", re.M)

LABEL_TO_KEY = {
    "Bond Energy": "bond", "Orbital Energy": "orb", "Electrostatic Energy": "elst",
    "Pauli Energy": "pauli", "Delta E^0(XC)": "xc", "Delta Dispersion": "disp",
    "Delta CPCM Dielectric": "cpcm", "Delta SMD CDS correction": "smd_cds",
}
NEED_ROWS = tuple(LABEL_TO_KEY.values())

SMD_MARK = "utilizes the SMD solvation module"
CDS_MARK = "SMD CDS free energy correction energy"
NORMAL_MARK = "ORCA TERMINATED NORMALLY"


def read(path: str | Path, limit: int | None = None) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    if limit is None:
        return p.read_text(errors="replace")
    with open(p, errors="replace") as f:
        return f.read(limit)


# ---------------------------------------------------------------- autodE 의 정상 종료 규칙
# D1_build/validation/analysis/validation_report.py 의 _orca_ok · engine_scan 을 그대로 옮긴 것
# (autodE 1.4.5 ORCA.terminated_normally_in). §9.3 재실행 판정과 §10.2 engine_abnormal 분류가 쓴다.
ORCA_OUT = re.compile(r"_orca\d*\.out$")
ORCA_TERM = ("$end", "ORCA TERMINATED NORMALLY", "The optimization did not converge")


def orca_ok(lines) -> bool:
    for n, l in enumerate(reversed(lines)):
        if any(t in l for t in ORCA_TERM):
            return True
        if n > 30:
            return False
    return False


def engine_scan(stage_dir) -> dict:
    """단계 폴더 아래(재귀) *_orca*.out 중 autodE 가 비정상으로 볼 것들."""
    d = Path(stage_dir)
    if not d.is_dir():
        return {"tree": False, "n_orca": 0, "orca_abnormal": []}
    bad, n = [], 0
    for f in sorted(d.rglob("*.out")):
        if ORCA_OUT.search(f.name):
            n += 1
            if not orca_ok(f.read_text(errors="replace").splitlines()):
                bad.append(str(f.relative_to(d)))
    return {"tree": True, "n_orca": n, "orca_abnormal": bad}


def infra_evidence(stage_dir) -> list[str]:
    """§9.3: 비정상 *_orca.out 이 있고, 그 파일이나 autode.log 에 'error termination' 이 있으면 근거 목록."""
    d = Path(stage_dir)
    scan = engine_scan(d)
    if not scan["orca_abnormal"]:
        return []
    alog = d / "autode.log"
    in_log = alog.is_file() and "error termination" in alog.read_text(errors="replace").lower()
    ev = []
    for rel in scan["orca_abnormal"]:
        if "error termination" in (d / rel).read_text(errors="replace").lower():
            ev.append(rel)
    if not ev and in_log:
        ev = ["autode.log"]
    return ev


def sp_dir(job_dir) -> Path:
    """SP 출력이 있는 폴더. 저장소 파이프라인은 <job>/sp/ 에 둔다 (합성 시험은 <job>/ 바로 아래)."""
    d = Path(job_dir)
    return d / "sp" if (d / "sp" / "eda.out").is_file() or (d / "sp" / "eda.inp").is_file() else d


def final_energy(path) -> float:
    """마지막 FINAL SINGLE POINT ENERGY. 단일점이므로 정확히 1개여야 한다."""
    v = _FSPE.findall(read(path))
    if not v:
        raise ValueError(f"{Path(path).name}: FINAL SINGLE POINT ENERGY 없음")
    if len(v) != 1:
        raise ValueError(f"{Path(path).name}: FSPE 가 {len(v)}개 (단일점은 1개)")
    return float(v[0])


def eda_table(path) -> dict[str, float]:
    """EDA 표의 Hartree 열. kcal/mol 열은 소수 둘째 자리라 쓰지 않는다."""
    t = read(path)
    m = _TABLE.search(t)
    if not m:
        raise ValueError(f"{Path(path).name}: EDA 표 없음")
    out: dict[str, float] = {}
    for row in _ROW.finditer(m.group(1)):
        key = LABEL_TO_KEY.get(row.group(1).strip())
        if key:
            out[key] = float(row.group(2))
    missing = [k for k in NEED_ROWS if k not in out]
    if missing:
        raise ValueError(f"{Path(path).name}: EDA 표에 빠진 항목 {missing}")
    return out


def channels(raw_eh: dict[str, float]) -> dict[str, float]:
    """표 8행 → 6채널 (kcal/mol). pauli_dft = Pauli + Delta E^0(XC)."""
    k = {a: b * EH_TO_KCAL for a, b in raw_eh.items()}
    ch = {"elst": k["elst"], "pauli_dft": k["pauli"] + k["xc"], "oi": k["orb"],
          "disp": k["disp"], "cpcm": k["cpcm"], "cds": k["smd_cds"]}
    ch["sum6"] = sum(ch.values())
    ch["bond"] = k["bond"]
    return ch


def nuclear_repulsion(path) -> float | None:
    m = _ENUC.search(read(path))
    return float(m.group(1)) if m else None


def uniformity(path) -> dict:
    """출력 하나의 균일성 정보: 버전, 정상 종료, SMD 모듈, 유전율, CDS 줄."""
    t = read(path)
    if not t:
        return {"exists": False}
    v = _VERSION.search(t)
    eps = _EPS.findall(t)
    return {
        "exists": True,
        "version": v.group(1) if v else None,
        "normal_termination": NORMAL_MARK in t[-4000:] or NORMAL_MARK in t,
        "smd_module": SMD_MARK in t,
        "cds_line": CDS_MARK in t,
        "epsilon": float(eps[0]) if eps else None,
        "epsilon_all": sorted({float(x) for x in eps}),
    }


def check_uniform_orca611_smd_water(job_dir) -> tuple[bool, list[str]]:
    """스펙 §7.2 g_uniform_orca611_smd_water. 출력 7개 전부를 본다."""
    d = Path(job_dir)
    problems: list[str] = []
    for name in ALL_OUTS:
        u = uniformity(d / f"{name}.out")
        if not u["exists"]:
            problems.append(f"{name}.out 없음"); continue
        if u["version"] != ORCA_VERSION:
            problems.append(f"{name}: ORCA 버전 {u['version']} (요구 {ORCA_VERSION})")
        if not u["normal_termination"]:
            problems.append(f"{name}: 정상 종료 아님")
        if not u["smd_module"]:
            problems.append(f"{name}: SMD 모듈 줄 없음 "
                            + ("← FRAG 문자열에 SMD(water) 누락 의심" if name.startswith("eda_frag") else ""))
        if not u["cds_line"]:
            problems.append(f"{name}: SMD CDS 줄 없음")
        if u["epsilon"] is None:
            problems.append(f"{name}: 유전율 줄 없음")
        elif abs(u["epsilon"] - EPS_SMD_WATER) > EPS_TOL:
            extra = ""
            if abs(u["epsilon"] - EPS_CPCM_WATER) <= EPS_TOL:
                extra = " ← CPCM(water) 값. SMD 가 안 걸렸다"
            problems.append(f"{name}: 유전율 {u['epsilon']} (요구 {EPS_SMD_WATER}){extra}")
    return (not problems), problems


def energies(job_dir) -> dict:
    """라벨 조립에 필요한 에너지 전부 (Eh). 교차 확인용."""
    d = Path(job_dir)
    e = {s: final_energy(d / f"{s}.out") for s in SPES}
    e["eda_frag1"] = final_energy(d / "eda_frag1.out")
    e["eda_frag2"] = final_energy(d / "eda_frag2.out")
    return e


def asm(e: dict[str, float], raw_eh: dict[str, float]) -> dict:
    """§1.3 의 식. basis 를 섞지 않는다: d1,d2 는 단독 계산에서만 온다."""
    d1 = (e["frag1_dist"] - e["frag1_rel"]) * EH_TO_KCAL
    d2 = (e["frag2_dist"] - e["frag2_rel"]) * EH_TO_KCAL
    eint_spe = (e["eda"] - e["frag1_dist"] - e["frag2_dist"]) * EH_TO_KCAL
    barrier = (e["eda"] - e["frag1_rel"] - e["frag2_rel"]) * EH_TO_KCAL
    ch = channels(raw_eh)
    return {"d1": d1, "d2": d2, "eint_spe": eint_spe, "barrier": barrier,
            "bsse_shift_kcal": eint_spe - ch["bond"], **ch}


def _infra_cli(argv) -> int:
    ev = infra_evidence(argv[0])
    print("\n".join(ev) if ev else "(근거 없음)")
    return 0 if ev else 1


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "--infra":
    raise SystemExit(_infra_cli(sys.argv[2:]))
if __name__ == "__main__":
    import json, sys
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    for j in sys.argv[1:]:
        ok, probs = check_uniform_orca611_smd_water(j)
        print(f"{j}: uniform={'OK' if ok else 'FAIL'}")
        for p in probs:
            print("   -", p)
        try:
            print("   ", json.dumps(asm(energies(sp_dir(j)), eda_table(sp_dir(j) / "eda.out")), indent=None, default=float))
        except Exception as ex:  # noqa: BLE001
            print("    에너지 읽기 실패:", ex)
