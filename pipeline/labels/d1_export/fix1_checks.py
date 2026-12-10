#!/usr/bin/env python3
"""SPEC_D1_FIX1 의 검사들 (QM 없음, 읽기만 한다).

  python fix1_checks.py <job 폴더> [...]         # 폴더마다 코어 수 · 기록 · 비용을 출력

  pal_check(jd)       §6 · §8 코어 수: ORCA 입력 중 %pal 이 없는 것은 sp/frag*.inp 뿐이어야 한다
  records_check(jd)   §8 기록: 끝난 단계(.done_*)마다 timing.tsv 행이 있고, attempts.tsv 의 첫 줄이
                      폴더의 가장 이른 파일보다 앞선다 (같은 초는 앞선 것으로 본다)
  cost(jd, n_atoms)   §8 비용: timing.tsv 의 점유 코어시간 합과 0.18 × (원자 수)^1.8 의 비율, sp 단계 따로
  unfinished_attempts(jd)  §3: attempts.tsv 에 시작만 있고 timing.tsv 에 끝이 없는 시도 수

노드 로컬 트리를 쓰는 행은 ts/ · sp/ 가 $JD/ts.tar · $JD/sp.tar 에만 있거나, 정리(pack) 뒤에는 archive.tgz 안
(그 안에 ts.tar 가 또 들어 있다)에 있다. 이 파일은 그 세 곳을 모두 본다. 묶음 안 파일의 시각은 tar 가 지킨 원래 시각이다.
"""
from __future__ import annotations

import io
import re
import sys
import tarfile
from pathlib import Path

STAGES = ("ts", "stereo", "ref", "inputs", "sp", "label")
PAL = re.compile(r"^\s*%pal\b", re.I | re.M)
NPROCS = re.compile(r"nprocs\s+(\d+)", re.I)
FRAG_INP = re.compile(r"(^|/)sp/frag[^/]*\.inp$")
EDA_SUB = re.compile(r"(^|/)sp/eda_frag[^/]*\.inp$")     # ORCA 가 EDA 안에서 스스로 쓰는 조각 입력 (우리가 쓴 입력이 아니다)
ORCA_KW = re.compile(rb"^\s*!", re.M)                    # ORCA 입력에는 '!' 키워드 줄이 있다 (xtb 의 scan.inp 등에는 없다)


def _walk_tar(tf: tarfile.TarFile, prefix: str = ""):
    """(이름, mtime, 내용 bytes 또는 None) — 안에 든 ts.tar · sp.tar 도 연다."""
    for m in tf.getmembers():
        if not m.isfile():
            continue
        name = prefix + m.name.lstrip("./")
        if name.endswith((".tar", ".tgz")) and Path(name).name in ("ts.tar", "sp.tar"):
            f = tf.extractfile(m)
            if f is None:
                continue
            try:
                with tarfile.open(fileobj=io.BytesIO(f.read())) as inner:
                    yield from _walk_tar(inner, "")
            except tarfile.TarError:
                continue
            continue
        want = name.endswith(".inp")
        data = None
        if want:
            f = tf.extractfile(m)
            data = f.read() if f is not None else None
        yield name, float(m.mtime), data


def files(jd: Path):
    """폴더의 모든 파일: (상대 이름, mtime, .inp 이면 내용 bytes). ts.tar · sp.tar · archive*.tgz 안까지."""
    jd = Path(jd)
    for p in sorted(jd.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(jd).as_posix()
        if p.name in ("ts.tar", "sp.tar") or (p.name.startswith("archive") and p.name.endswith(".tgz")):
            try:
                with tarfile.open(p) as tf:
                    yield from _walk_tar(tf)
            except tarfile.TarError:
                yield rel, p.stat().st_mtime, None
            continue
        yield rel, p.stat().st_mtime, (p.read_bytes() if rel.endswith(".inp") else None)


def orca_inputs(jd: Path) -> dict[str, bytes]:
    """ORCA 입력 (xtb 입력 · 생성 스크립트 등 .inp 가 아닌 것은 빼고). 같은 이름은 마지막 것."""
    out: dict[str, bytes] = {}
    for name, _, data in files(jd):
        if name.endswith(".inp") and data is not None and ORCA_KW.search(data):
            out[name] = data
    return out


def pal_check(jd: Path) -> dict:
    allin = orca_inputs(jd)
    sub = sorted(n for n in allin if EDA_SUB.search(n))
    inps = {n: d for n, d in allin.items() if n not in sub}
    no_pal = sorted(n for n, d in inps.items() if not PAL.search(d.decode("utf-8", "replace")))
    bad = [n for n in no_pal if not FRAG_INP.search(n)]
    nprocs = sorted({int(x) for d in inps.values() for x in NPROCS.findall(d.decode("utf-8", "replace"))})
    sub_pal = {n: bool(PAL.search(allin[n].decode("utf-8", "replace"))) for n in sub}
    return {"n_inputs": len(inps), "no_pal": no_pal, "bad": bad, "nprocs": nprocs, "eda_sub_has_pal": sub_pal,
            "pass": bool(inps) and not bad}


def _tsv(p: Path) -> list[list[str]]:
    return [l.split("\t") for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []


def records_check(jd: Path) -> dict:
    jd = Path(jd)
    done = sorted(st for st in STAGES if (jd / f".done_{st}").is_file())
    timing = _tsv(jd / "timing.tsv")
    have = {r[0] for r in timing if r}
    missing = [st for st in done if st not in have]
    att = _tsv(jd / "attempts.tsv")
    first_att = float(att[0][1]) if att and len(att[0]) > 1 and att[0][1].isdigit() else None
    times = [(t, n) for n, t, _ in files(jd) if Path(n).name != "attempts.tsv"]
    earliest = min(times) if times else None
    order_ok = first_att is not None and earliest is not None and first_att <= int(earliest[0])
    return {"done": done, "timing_missing": missing, "first_attempt": first_att,
            "earliest_file": (earliest[1], earliest[0]) if earliest else None,
            "pass": not missing and order_ok}


def cost(jd: Path, n_atoms: int | None) -> dict:
    t = _tsv(Path(jd) / "timing.tsv")
    ch = {}
    for r in t:
        if len(r) >= 5 and r[1].isdigit() and r[2].isdigit():
            try:
                ch[r[0]] = ch.get(r[0], 0.0) + (int(r[2]) - int(r[1])) * int(r[4]) / 3600.0
            except ValueError:
                continue
    total = sum(ch.values())
    pred = 0.18 * n_atoms ** 1.8 if n_atoms else None
    return {"core_h": total, "sp_core_h": ch.get("sp", 0.0), "by_stage": ch, "n_atoms": n_atoms,
            "pred_core_h": pred, "ratio": (total / pred) if pred else None}


def unfinished_attempts(jd: Path) -> int:
    """attempts.tsv 의 (단계, 시작) 중 timing.tsv 에 같은 (단계, 시작) 이 없는 것 = 끝나지 않은(죽은) 시도."""
    jd = Path(jd)
    ends = {(r[0], r[1]) for r in _tsv(jd / "timing.tsv") if len(r) > 1}
    return sum(1 for r in _tsv(jd / "attempts.tsv") if len(r) > 1 and (r[0], r[1]) not in ends)


def n_atoms_of(jd: Path) -> int | None:
    p = Path(jd) / "ts.xyz"
    if p.is_file():
        try:
            return int(p.read_text().split()[0])
        except (ValueError, IndexError):
            return None
    return None


def main(argv: list[str]) -> int:
    rc = 0
    for a in argv:
        jd = Path(a)
        pc, rcd, co = pal_check(jd), records_check(jd), cost(jd, n_atoms_of(jd))
        print(f"{jd.name}: 코어 {'PASS' if pc['pass'] else 'FAIL'} (입력 {pc['n_inputs']}, %pal 없음 {len(pc['no_pal'])}, "
              f"그중 frag 아닌 것 {pc['bad'][:5]}, nprocs {pc['nprocs']}) · 기록 {'PASS' if rcd['pass'] else 'FAIL'} "
              f"(timing 빠짐 {rcd['timing_missing']}, 첫 시도 {rcd['first_attempt']}, 가장 이른 파일 {rcd['earliest_file']}) · "
              f"비용 {co['core_h']:.1f} 코어시간 (sp {co['sp_core_h']:.1f})"
              + (f", 예측 {co['pred_core_h']:.1f} → 비율 {co['ratio']:.2f}" if co["ratio"] else ""))
        rc |= 0 if (pc["pass"] and rcd["pass"]) else 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
