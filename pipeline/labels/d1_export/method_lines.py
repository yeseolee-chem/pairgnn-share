#!/usr/bin/env python3
"""SPEC_D1_RUN §6.4 check_method_lines — 용매 설정이 입력 다섯 개에 올바로 박혔는지 검사.

왜 따로 검사하나
---------------
`%eda` 의 FRAG1/FRAG2 문자열은 바깥의 용매 설정을 **물려받지 않는다**. 그래서
머리줄에만 SMD 를 적으면 복합체는 SMD 로, 조각 SCF 두 개는 SMD 없이 돈다.
그러면 `elst` 가 약 −11 kcal/mol 틀어지고 `cpcm` 의 부호가 뒤집히는데,
G1~G3 항등식은 그대로 성립하기 때문에 숫자만 봐서는 잡히지 않는다.
→ 입력 문자열과 출력 머리부를 직접 읽어서 막는다.

규칙 (스펙 §1.3, §6.4)
---------------------
eda.inp          : 'SMD(water)' 가 머리줄 + FRAG1 + FRAG2 = 정확히 3회, '%cpcm' 블록 없음
frag{1,2}_{dist,rel}.inp : 'CPCM(water)' + '%cpcm' 안에 'smd true' 와 'smdsolvent "water"'
공통             : '%maxcore 3500'

출력 쪽 교차 확인 (parse 쪽은 orca_parse.py)
-------------------------------------------
SMD 가 실제로 걸리면 ORCA 는 유전율을 **78.3550** 으로 쓴다 (SMD water).
`CPCM(water)` 만 걸리면 **80.1510** 이다. 조각 출력에서 80.1510 이 보이면
FRAG 문자열에 SMD 가 빠진 것이다 — 이 한 줄이 가장 빠른 진단이다.

stdlib 만 쓴다. 입력 생성은 저장소 빌더(build_inputs_graph / smd_relabel_build_inputs)를
쓰고, 이 파일은 그 결과를 **검증**한다. REFERENCE_* 는 대조용 본문이다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SPES = ("eda", "frag1_dist", "frag1_rel", "frag2_dist", "frag2_rel")
MAXCORE = 3500

REFERENCE_EDA_HEAD = """! B3LYP D3BJ def2-TZVP SMD(water) NoSym EDA TightSCF
%maxcore 3500

%pal nprocs 1 end

%eda
  FRAG1 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"
  FRAG2 "B3LYP D3BJ def2-TZVP SMD(water) NoSym TightSCF"
  FRAG1_C {q1}
  FRAG1_M 1
  FRAG2_C {q2}
  FRAG2_M 1
end

* xyz {qtot} 1
"""

REFERENCE_FRAG_HEAD = """! B3LYP D3BJ def2-TZVP CPCM(water) NoSym TightSCF
%maxcore 3500

%cpcm
  smd true
  smdsolvent "water"
end

* xyz {q} 1
"""

_FRAG_LINE = re.compile(r'^\s*FRAG([12])\s+"([^"]*)"\s*$', re.M)
_HEAD_LINE = re.compile(r"^\s*!.*$", re.M)
_CHARGE_LINE = re.compile(r"^\s*\*\s*xyz\s+(-?\d+)\s+(\d+)\s*$", re.M)
_FRAG_C = re.compile(r"^\s*FRAG([12])_C\s+(-?\d+)\s*$", re.M)
_FRAG_M = re.compile(r"^\s*FRAG([12])_M\s+(\d+)\s*$", re.M)


def check_eda_inp(text: str) -> list[str]:
    """eda.inp 한 개를 검사해 문제 목록을 돌려준다 (빈 목록 = 통과)."""
    p: list[str] = []
    head = _HEAD_LINE.search(text)
    if not head:
        return ["머리줄('!'로 시작)이 없다"]
    head_s = head.group(0)
    if "SMD(water)" not in head_s:
        p.append(f"머리줄에 SMD(water) 없음: {head_s.strip()}")
    if "CPCM(water)" in head_s:
        p.append("머리줄에 CPCM(water) 가 있다 (SMD(water) 로 적어야 한다)")
    if "EDA" not in head_s:
        p.append("머리줄에 EDA 키워드 없음")

    frags = _FRAG_LINE.findall(text)
    if len(frags) != 2 or {n for n, _ in frags} != {"1", "2"}:
        p.append(f"FRAG1/FRAG2 줄이 올바르지 않다: {[n for n, _ in frags]}")
    for n, s in frags:
        if "SMD(water)" not in s:
            p.append(f'FRAG{n} 문자열에 SMD(water) 없음: "{s}"')
        if "CPCM(water)" in s:
            p.append(f'FRAG{n} 문자열에 CPCM(water) 가 있다: "{s}"')

    n_smd = text.count("SMD(water)")
    if n_smd != 3:
        p.append(f"SMD(water) 가 {n_smd}회 (머리줄 + FRAG1 + FRAG2 = 3회여야 한다)")
    if "%cpcm" in text.lower():
        p.append("eda.inp 에 %cpcm 블록이 있다 (SMD(water) 키워드로만 적는다)")
    if f"%maxcore {MAXCORE}" not in text:
        p.append(f"%maxcore {MAXCORE} 아님")

    # 전하·다중도 일관성: FRAG1_C + FRAG2_C == 좌표줄의 총 전하
    cs = {n: int(v) for n, v in _FRAG_C.findall(text)}
    ms = {n: int(v) for n, v in _FRAG_M.findall(text)}
    cl = _CHARGE_LINE.search(text)
    if len(cs) != 2 or len(ms) != 2:
        p.append("FRAG*_C / FRAG*_M 줄이 모자란다")
    elif cl:
        qtot, mult = int(cl.group(1)), int(cl.group(2))
        if cs["1"] + cs["2"] != qtot:
            p.append(f"전하 불일치: FRAG1_C {cs['1']} + FRAG2_C {cs['2']} != 총 {qtot}")
        if mult != 1 or set(ms.values()) != {1}:
            p.append(f"다중도가 1 이 아니다: 총 {mult}, 조각 {ms}")
    else:
        p.append("'* xyz <전하> <다중도>' 줄이 없다")
    return p


def check_frag_inp(text: str, name: str = "frag") -> list[str]:
    """단독 계산 입력(frag*_dist / frag*_rel) 한 개를 검사."""
    p: list[str] = []
    head = _HEAD_LINE.search(text)
    if not head:
        return [f"{name}: 머리줄이 없다"]
    head_s = head.group(0)
    if "CPCM(water)" not in head_s:
        p.append(f"{name}: 머리줄에 CPCM(water) 없음")
    if "EDA" in head_s:
        p.append(f"{name}: 단독 계산에 EDA 키워드가 있다")
    low = text.lower()
    if "%cpcm" not in low:
        p.append(f"{name}: %cpcm 블록 없음")
    if "smd true" not in low:
        p.append(f"{name}: 'smd true' 없음")
    if 'smdsolvent "water"' not in low:
        p.append(f'{name}: \'smdsolvent "water"\' 없음')
    if f"%maxcore {MAXCORE}" not in text:
        p.append(f"{name}: %maxcore {MAXCORE} 아님")
    if not _CHARGE_LINE.search(text):
        p.append(f"{name}: '* xyz <전하> <다중도>' 줄이 없다")
    return p


def check_job(job_dir: str | Path) -> dict:
    """반응 폴더 하나(입력 5개)를 검사. {'ok': bool, 'problems': [...]}"""
    d = Path(job_dir)
    if (d / "sp" / "eda.inp").is_file():          # 저장소 파이프라인은 <job>/sp/ 에 둔다
        d = d / "sp"
    problems: list[str] = []
    missing = [s for s in SPES if not (d / f"{s}.inp").is_file()]
    if missing:
        return {"ok": False, "problems": [f"입력 없음: {missing}"], "job": str(d)}
    problems += [f"eda.inp: {m}" for m in check_eda_inp((d / "eda.inp").read_text())]
    for s in SPES[1:]:
        problems += check_frag_inp((d / f"{s}.inp").read_text(), s)
    # 조각 입력의 전하 합 == eda 총 전하
    try:
        qs = []
        for s in ("frag1_dist", "frag2_dist"):
            m = _CHARGE_LINE.search((d / f"{s}.inp").read_text())
            qs.append(int(m.group(1)) if m else None)
        me = _CHARGE_LINE.search((d / "eda.inp").read_text())
        if None not in qs and me and sum(qs) != int(me.group(1)):
            problems.append(f"조각 입력 전하 합 {sum(qs)} != eda 총 전하 {me.group(1)}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"전하 교차 확인 실패: {e}")
    return {"ok": not problems, "problems": problems, "job": str(d)}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        print("사용법: python method_lines.py <job_dir> [<job_dir> ...]")
        return 2
    bad = 0
    for j in argv[1:]:
        r = check_job(j)
        if r["ok"]:
            print(f"[OK]   {j}")
        else:
            bad += 1
            print(f"[FAIL] {j}")
            for m in r["problems"]:
                print(f"        - {m}")
    print(f"\n{len(argv)-1 - bad} / {len(argv)-1} 통과")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
