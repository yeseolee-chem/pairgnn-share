#!/usr/bin/env python3
"""Tests of the initial check (aggregate_run.initial_check) and the hold rule (aggregate_run.hold_rule); no QM.
The real queue, task list and results are not touched (everything happens inside a temporary folder).

  python tests/<this file>
"""
from __future__ import annotations

import csv, io, json, os, sys, tarfile, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import aggregate_run as ar  # noqa: E402

PASS = FAIL = 0


def chk(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  [OK]   {name}")
    else:
        FAIL += 1; print(f"  [FAIL] {name}  {detail}")


def tar_with(path: Path, members: dict[str, str], mtime: float):
    with tarfile.open(path, "w") as tf:
        for name, text in members.items():
            b = text.encode(); ti = tarfile.TarInfo(name); ti.size = len(b); ti.mtime = mtime
            tf.addfile(ti, io.BytesIO(b))


def make_row(jobs: Path, q: Path, tid: str, t0: int, kind: str = "good"):
    jd = jobs / tid; jd.mkdir(parents=True)
    (jd / "attempts.tsv").write_text(f"ts\t{t0}\tnodeX\t8\t1.pbs\nstereo\t{t0 + 50}\tnodeX\t8\t1.pbs\n")
    rows = [f"ts\t{t0}\t{t0 + 40}\t0\t8\tnodeX"]
    if kind != "no_timing":
        rows.append(f"stereo\t{t0 + 50}\t{t0 + 51}\t0\t8\tnodeX")
    (jd / "timing.tsv").write_text("\n".join(rows) + "\n")
    for st in ("ts", "stereo"):
        (jd / f".done_{st}").write_text("x")
    (jd / ".fail_ref").write_text("ref: test failure")
    (jd / "ts.xyz").write_text("12\nTS\n")
    pal = "! Opt B3LYP\n%pal nprocs 8 end\n* xyz 0 1\n"
    nopal = "! Opt B3LYP\n* xyz 0 1\n"
    mem = {"ts/x/reactants_and_products/r0_opt_orca.inp": nopal if kind == "nopal" else pal,
           "ts/x/transition_states/TS_optts_orca.inp": pal,
           "ts/x/scan.inp": "$constrain\n$end\n"}             # xtb input (not ORCA)
    tar_with(jd / "ts.tar", mem, t0 + 5)
    os.utime(jd / "ts.tar", (t0 + 40, t0 + 40))
    for f in ("timing.tsv", "ts.xyz", ".done_ts", ".done_stereo", ".fail_ref"):
        os.utime(jd / f, (t0 + 60, t0 + 60))
    os.utime(jd / "attempts.tsv", (t0 + 60, t0 + 60))
    if kind == "late_attempt":                     # a file older than the attempt record
        (jd / "old.out").write_text("x"); os.utime(jd / "old.out", (t0 - 100, t0 - 100))
    m = q / "done" / tid; m.write_text("x"); os.utime(m, (t0 + 70, t0 + 70))


def main() -> int:
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        T = Path(td); jobs = T / "scratch" / "jobs"; q = T / "scratch" / "queue"
        for d in ("done", "failed", "claims"):
            (q / d).mkdir(parents=True)
        cfg = {"scratch": str(T / "scratch"), "run": {"interim_stop_kills": False, "tasks_file": "tasks_m1.csv"}}
        base = int(time.time()) - 100000
        kinds = {3: "nopal", 6: "no_timing", 8: "late_attempt"}
        for i in range(1, 13):
            make_row(jobs, q, f"T9{i:04d}", base + i * 1000, kinds.get(i, "good"))
        (q / "pilot_v1.list").write_text("T90001\nT90002\n")       # rows adopted from the trial run are not counted
        out = T / "results"

        print("=== §8 초기 점검")
        rc = ar.initial_check(cfg, {}, q, 11, out)
        chk("새 작업 10건뿐이면 11건 점검은 '아직' (rc 3)", rc == 3 and not (q / "STOP").exists(), f"rc={rc}")
        rc = ar.initial_check(cfg, {}, q, 10, out)
        md = (out / "INITIAL_10.md").read_text() if (out / "INITIAL_10.md").is_file() else ""
        chk("10건 점검 rc 0 · INITIAL_10.md", rc == 0 and "INITIAL_10" in md, f"rc={rc}")
        chk("파일럿 채택분(T90001·T90002)은 표에 없다", "T90001" not in md and "T90002" not in md and "T90012" in md)
        stop = (q / "STOP").read_text() if (q / "STOP").exists() else ""
        chk("어긋난 3건 → $Q/STOP", "T90003" in stop and "T90006" in stop and "T90008" in stop, stop[:300])
        chk("  T90003: %pal 없는 반응물 최적화를 잡는다 (xtb scan.inp 는 ORCA 아님)",
            "r0_opt_orca.inp" in stop and "scan.inp" not in stop)
        chk("  T90006: timing.tsv 에 없는 끝난 단계 stereo", "['stereo']" in stop)
        chk("  T90008: attempts 첫 줄이 가장 이른 파일보다 늦다", "old.out" in stop)
        chk("좋은 행은 STOP 사유에 없다", not any(f"T9{i:04d}:" in stop for i in (4, 5, 7, 9, 10, 11, 12)))
        chk("STOP_NOW 는 쓰지 않는다 (interim_stop_kills false)", not (q / "STOP_NOW").exists())

        print("=== §9 보류 판정")
        tf = T / "tasks_m1.csv"; hf = T / "tasks_held.csv"
        cols = ["task_id", "exp", "priority", "type", "job_id", "stages", "arg"]
        def write_tasks():
            with open(tf, "w", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(cols)
                for tid, p in (("T02373", 0), ("T02565", 0), ("T02741", 0), ("T00001", 1), ("T00002", 1),
                               ("T00003", 2), ("T00004", 2), ("T00005", 3)):
                    w.writerow([tid, "D1", p, "chain", tid, "ts;stereo;ref;inputs;sp;label", ""])
            hf.unlink(missing_ok=True)
            for f in ("hold_decision.json", "max_priority"):
                (q / f).unlink(missing_ok=True)
        ids = lambda p: [r["task_id"] for r in csv.DictReader(open(p))] if p.is_file() else []

        mp = lambda: (q / "max_priority").read_text().strip() if (q / "max_priority").is_file() else None
        write_tasks()
        msg = ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "pending", "T02741": "ok", "T02935": "pending"}, tf, hf)
        chk("A: 탐침이 안 끝났으면 대기 (아무것도 바꾸지 않음)", "대기" in msg and not hf.exists() and mp() is None, msg)

        msg = ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "no_ts", "T02741": "no_ts", "T02935": "pending"}, tf, hf)
        chk("A: 탐침 ok 1/3 → T02935 를 기다리지 않고 우선순위 2·3 보류", ids(hf) == ["T00003", "T00004", "T00005"] and ids(tf)[-1] == "T00002" and mp() == "3", msg)
        msg2 = ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "ok", "T02741": "ok", "T02935": "ok"}, tf, hf)
        chk("  한 번만 적용 (두 번째는 '이미 적용됨', 목록 그대로)", "이미 적용됨" in msg2 and len(ids(hf)) == 3, msg2)

        write_tasks()
        msg = ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "ok", "T02741": "gate_ts", "T02935": "pending"}, tf, hf)
        chk("A: 탐침 ok 2/3 → 우선순위 2 를 바로 풂 (max_priority=2), 3 은 T02935 대기", mp() == "2" and not ids(hf) and "B (T02935): 대기" in msg, msg)
        msg = ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "ok", "T02741": "gate_ts", "T02935": "no_ts"}, tf, hf)
        chk("B: T02935 no_ts → 우선순위 3 만 보류 (max_priority=3)", ids(hf) == ["T00005"] and "T00004" in ids(tf) and mp() == "3", msg)

        write_tasks()
        ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "ok", "T02741": "ok", "T02935": "pending"}, tf, hf)
        msg = ar.hold_rule(cfg, q, {"T02373": "ok", "T02565": "ok", "T02741": "ok", "T02935": "stereo_mismatch"}, tf, hf)
        chk("A+B: 탐침 ok 3/3 · T02935 no_ts 아님 → 보류 없음, 모두 풀림", ids(hf) == [] and len(ids(tf)) == 8 and mp() == "3", msg)
    print(f"\n=== 결과: 통과 {PASS} · 실패 {FAIL} ===")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
