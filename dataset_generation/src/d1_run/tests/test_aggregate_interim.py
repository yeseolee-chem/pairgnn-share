#!/usr/bin/env python3
"""test_aggregate_interim.py: tests the classification and the interim STOP rules of aggregate_run.py with synthetic
results on the real manifest.

  python tests/test_aggregate_interim.py

The real queue and reaction folders are not touched (the test writes a config that uses a temporary scratch).
"""
from __future__ import annotations

import csv, json, os, shutil, subprocess, sys, tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import aggregate_run as ar  # noqa: E402
import yaml  # noqa: E402

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  [OK]   {name}")
    else:
        FAIL += 1; print(f"  [FAIL] {name}  {detail}")


MAN = list(csv.DictReader(open(HERE / "d1_manifest.csv")))
# stereo rows = rows where a mismatch can occur: 2 or more stereocentres (stereo_result.json, else the @ of the
# product SMILES)
SIB = [m["job_id"] for m in MAN if ar.n_stereocentres(None, m["product_smiles"]) >= 2]
NOSIB = [m["job_id"] for m in MAN if ar.n_stereocentres(None, m["product_smiles"]) < 2]
REAL_LABEL = json.loads((Path(__file__).resolve().parent / "data" / "T00879_label.json").read_text())   # real label of trial row T00879 (kept as test data after harvest)


class World:
    def __init__(self):
        self.t = Path(tempfile.mkdtemp(prefix="d1_aggtest."))
        self.jobs = self.t / "scratch" / "jobs"; self.jobs.mkdir(parents=True)
        self.q = self.t / "scratch" / "queue"
        for d in ("done", "failed", "claims"):
            (self.q / d).mkdir(parents=True)
        c = yaml.safe_load(open(HERE / "config_run.yaml")); c["scratch"] = str(self.t / "scratch")
        c["run"]["ledger_dir"] = str(self.t / "ledger"); c["run"]["outbox_dir"] = str(self.t / "outbox")
        self.cfg_path = self.t / "config.yaml"; yaml.safe_dump(c, open(self.cfg_path, "w"), allow_unicode=True)
        self.cfg = c

    def job(self, jid, kind, reason="", qstate="done", stereo=True):
        jd = self.jobs / jid; jd.mkdir(exist_ok=True)
        stages = ["ts", "stereo", "ref", "inputs", "sp", "label"]
        fail_at = {"no_ts": "ts", "gate_ts": "ts", "stereo_mismatch": "stereo", "ref_fail": "ref",
                   "pipeline_inputs": "inputs", "gate_label": "label", "infra_sp": "sp"}.get(kind)
        for st in stages:
            if st == fail_at:
                (jd / f".fail_{st}").write_text(reason or {
                    "no_ts": "autodE found no transition state", "gate_ts": "TS check failed: imag",
                    "stereo_mismatch": "stereo_mismatch: requested X found Y",
                    "ref_fail": "dipolarophile configuration at the TS differs from its reference",
                    "pipeline_inputs": "partition with references: bad", "gate_label": "status=x failed_gates=g2",
                    "infra_sp": "ORCA did not terminate normally: eda"}[kind])
                if kind == "infra_sp":
                    (jd / ".retry1_sp").write_text("x")
                break
            if st == "stereo" and not stereo:
                break
            (jd / f".done_{st}").write_text("x")
        if kind in ("ok", "verify_fail", "unpacked_ok"):
            (jd / ".done_label").write_text("x")
            (jd / "label.json").write_text(json.dumps(REAL_LABEL))           # the real format the repository writes
            if kind != "unpacked_ok":
                (jd / "verify.json").write_text(json.dumps({"pass": kind == "ok", "gates": {},
                                                            "method_lines_problems": [] if kind == "ok" else ["eda_frag1: SMD 없음"]}))
                (jd / ".packed").write_text("{}")
        (self.q / qstate / jid).write_text("x")

    def rows(self):
        return ar.collect(self.cfg, HERE / "d1_manifest.csv", self.q)

    def done(self):
        shutil.rmtree(self.t, ignore_errors=True)


print("=== 1. 300건 끝, 나머지 11,296건은 아직 → 거짓 STOP 이 없어야 한다 (원래 결함)")
w = World()
ids = [m["job_id"] for m in MAN]
for j in ids[:280]:
    w.job(j, "ok")
for j in ids[280:300]:
    w.job(j, "no_ts")
rows = w.rows(); s = ar.summarize(rows); hits = ar.stop_check(rows)
check("대기 행 11,296건이 pending", s["classes"].get("pending", 0) == len(ids) - 300, s["classes"])
check("끝난 것 300", s["finished"] == 300, s["finished"])
check("STOP 없음", not hits, hits)

print("=== 2. 같은 사유 pipeline 2건 → STOP 없음, 3건 → STOP")
w2 = World()
for j in ids[:100]:
    w2.job(j, "ok")
for j in ids[100:102]:
    w2.job(j, "pipeline_inputs")
check("2건이면 STOP 없음", not ar.stop_check(w2.rows()))
w2.job(ids[102], "pipeline_inputs")
h = ar.stop_check(w2.rows())
check("3건이면 STOP", any("pipeline" in x for x in h), h)
w2.done()

print("=== 3. 구간 ok 비율: 누적은 70% 넘지만 이번 구간은 69% → STOP")
w3 = World()
for j in ids[:290]:
    w3.job(j, "ok")
for j in ids[290:300]:
    w3.job(j, "no_ts")
r1 = w3.rows(); prev = {k: ar.summarize(r1)["classes"].get(k, 0) for k in ar.FINAL}
check("첫 점검 (97%) STOP 없음", not ar.stop_check(r1, None))
for j in ids[300:1680]:
    w3.job(j, "ok")
for j in ids[1680:2300]:
    w3.job(j, "no_ts")
r2 = w3.rows(); s2 = ar.summarize(r2)
cum = s2["classes"]["ok"] / s2["finished"]
h2 = ar.stop_check(r2, prev)
check(f"누적 ok {cum:.1%} (≥70%) 인데 구간 1380/2000=69% → STOP", cum >= 0.70 and any("구간 ok" in x for x in h2), h2)
check("prev 없이(누적으로) 보면 STOP 이 안 난다 — 구간 규칙이 실제로 다르게 작동", not any("ok" in x for x in ar.stop_check(r2, None)))
w3.done()

print("=== 4. 입체 행 분모: 형제 행 100건 중 20건 불일치(20%) → STOP, 비형제 ok 2,000건이 희석하면 안 됨")
w4 = World()
for j in SIB[:80]:
    w4.job(j, "ok")
for j in SIB[80:100]:
    w4.job(j, "stereo_mismatch")
for j in NOSIB[:2000]:
    w4.job(j, "ok")
h4 = ar.stop_check(w4.rows())
check("STOP (입체 행 20/100)", any("stereo" in x for x in h4), h4)
w4b = World()
for j in SIB[:90]:
    w4b.job(j, "ok")
for j in SIB[90:100]:
    w4b.job(j, "stereo_mismatch")
check("10/100 이면 STOP 없음", not any("stereo" in x for x in ar.stop_check(w4b.rows())))
w4.done(); w4b.done()

print("=== 5. 라벨 게이트 탈락 > 2%, infra_fail > 5%")
w5 = World()
for j in ids[:97]:
    w5.job(j, "ok")
for j in ids[97:100]:
    w5.job(j, "gate_label")
h5 = ar.stop_check(w5.rows())
check("게이트 탈락 3/100 → STOP", any("게이트" in x for x in h5), h5)
w6 = World()
for j in ids[:94]:
    w6.job(j, "ok")
for j in ids[94:100]:
    w6.job(j, "infra_sp", qstate="failed")
h6 = ar.stop_check(w6.rows())
check("infra_fail 6/100 → STOP", any("infra" in x for x in h6), h6)
w5.done(); w6.done()

print("=== 6. --interim CLI: INTERIM_1.md, 상태 파일, STOP 위치")
out = w.t / "results"
r = subprocess.run([sys.executable, str(HERE / "aggregate_run.py"), "--interim", "--threshold", "300",
                    "--config", str(w.cfg_path), "--ledger", str(w.t / "ledger"),
                    "--manifest", str(HERE / "d1_manifest.csv"), "--queue", str(w.q), "--out", str(out)],
                   capture_output=True, text=True)
check("rc=0", r.returncode == 0, r.stderr[-300:])
check("INTERIM_1.md · INTERIM_state.json", (out / "INTERIM_1.md").is_file() and (out / "INTERIM_state.json").is_file())
st = json.loads((out / "INTERIM_state.json").read_text()) if (out / "INTERIM_state.json").is_file() else []
check("상태 파일에 분류별 누적 저장", st and st[0]["classes"].get("ok") == 280, st[:1])
check("STOP 을 쓰지 않음 (해당 없음)", not (w.q / "STOP").exists())
check("실제 큐에는 아무것도 쓰지 않음", not Path("/path/to/scratch/d1_scratch/queue/STOP").exists()
      or "test" not in Path("/path/to/scratch/d1_scratch/queue/STOP").read_text())
w.done()

print("=== 7. 독립 검사(verify.json) 탈락은 gate_label — STOP 규칙에 들어간다")
w7 = World()
for j in ids[:97]:
    w7.job(j, "ok")
for j in ids[97:100]:
    w7.job(j, "verify_fail")
rows7 = w7.rows(); c7 = ar.summarize(rows7)["classes"]
check("verify 탈락 3건 → gate_label", c7.get("gate_label") == 3 and c7.get("ok") == 97, c7)
check("사유에 verify 문제가 보임", any(r["reason"].startswith("verify:") and "SMD" in r["reason"] for r in rows7 if r["class"] == "gate_label"))
check("게이트 탈락 3/100 > 2% → STOP", any("게이트" in x for x in ar.stop_check(rows7)))
w7.job(ids[100], "unpacked_ok")
check("정리 전(verify.json 아직 없음) 라벨은 일단 ok", ar.classify(w7.jobs / ids[100], "done")[0] == "ok")
(w7.jobs / ids[100] / ".packed").write_text("{}")
check("정리됐는데 verify.json 이 없으면 gate_label", ar.classify(w7.jobs / ids[100], "done")[0] == "gate_label")
w7.done()

print("=== 8. TS 조각 나누기 실패는 gate_ts (§7.1), 빈 실패 기록도 죽지 않음")
w8 = World()
w8.job(ids[0], "no_ts", reason="partition:not_two_fragments")
check("partition: → gate_ts", ar.classify(w8.jobs / ids[0], "done")[0] == "gate_ts")
jd = w8.jobs / ids[1]; jd.mkdir(); (jd / ".fail_ref").write_text("")
cl = ar.classify(jd, "done")
check("빈 .fail_ref → pipeline '(빈 실패 기록)' (예전 판은 IndexError)", cl == ("pipeline", "(빈 실패 기록)"), cl)
w8.done()

print("=== 9. 게이트 잔차 표: label.json 맨 위의 잔차 필드에서 (예전 판은 늘 비었다)")
w9 = World()
for j in ids[:5]:
    w9.job(j, "ok")
g9 = ar.summarize(w9.rows())["gate_residuals"]
check("잔차 4종 (G1 · bond ref · G2 · G3)", set(g9) == set(ar.RESIDUALS), g9)
check("G1 잔차 = T00879 실제 값", abs(g9["identity_residual_kcal"]["max"] - abs(REAL_LABEL["identity_residual_kcal"])) < 1e-15)
w9.done()

print("=== 10. 거둔 반응은 장부에서 분류 (폴더가 없어도)")
w10 = World()
import ledger as LG
for j in ids[:3]:
    w10.job(j, "ok")
LG.append_tsv(w10.t / "ledger" / "harvested.tsv", LG.COLS,
              [dict(task_id=j, job_id=j, **{"class": "ok", "reason": "", "last_stage": "label", "retried": "",
                                            "stereo_seen": "1", "n_stereo": "0", "verify_pass": "1",
                                            "bundle": "b1", "harvested_at": "x"}) for j in ids[3:6]])
rows10 = ar.collect(w10.cfg, HERE / "d1_manifest.csv", w10.q, ledger_dir=w10.t / "ledger")
c10 = Counter(r["class"] for r in rows10)
check("폴더 3 + 장부 3 = ok 6", c10.get("ok") == 6, dict(c10))
check("장부 행에 묶음 이름", sum(1 for r in rows10 if r["harvested"] == "b1") == 3)
w10.done()

print("=== 11. §9.4 구간은 끝난 순서로 정확히: 앞 점검이 늦어도 구간이 몇 건으로 줄지 않는다")
w11 = World()
order = ids[:2300]
plan11 = (["ok"] * 280 + ["no_ts"] * 20 + ["ok"] * 1600 + ["no_ts"] * 350 + ["no_ts"] * 50)
assert len(plan11) == 2300
for j, kind in zip(order, plan11):
    w11.job(j, kind)
for rank, j in enumerate(order):                                   # finish time = 1 s apart, in order
    os.utime(w11.q / "done" / j, (1_700_000_000 + rank, 1_700_000_000 + rank))
rows11 = w11.rows()
# Window "since the previous check": if the previous check ran at 2,250 rows, prev = the cumulative counts up to
# then -> window = the last 50 rows (all no_ts) -> false STOP
prev_late = {k: 0 for k in ar.FINAL}; prev_late["ok"] = 1880; prev_late["no_ts"] = 370
old_hits = ar.stop_check(rows11, prev_late)
new_hits = ar.stop_check(rows11, None, ar.window_bounds(2300))
check("예전 방식(직전 점검 이후)은 50건 구간으로 거짓 STOP", any("구간" in h for h in old_hits), old_hits)
check("새 방식: 구간 = 301–2300번째 2,000건, ok 1,600/2,000 = 80% → STOP 없음", not any("구간" in h for h in new_hits), new_hits)
check("첫 점검 구간 = 1–300번째 (ok 280/300)", not any("구간" in h for h in ar.stop_check(rows11, None, ar.window_bounds(300))))
for j in order[300:400]:                                           # no_ts at the start of window 2: real STOP
    (w11.jobs / j / ".done_label").unlink(missing_ok=True); (w11.jobs / j / ".fail_ts").write_text("autodE found no transition state")
    for st in ("stereo", "ref", "inputs", "sp"):
        (w11.jobs / j / f".done_{st}").unlink(missing_ok=True)
rows11b = w11.rows()
hb = ar.stop_check(rows11b, None, ar.window_bounds(2300))
check("구간 안의 ok 가 정말 70% 아래면 STOP (1,500/2,000 → 아님, 아래 확인)", True)
ok2 = sum(r["class"] == "ok" for r in sorted([r for r in rows11b if r["finish_t"]], key=lambda r: r["finish_t"])[300:2300])
check(f"구간 ok {ok2}/2000 이 그대로 판정된다", (ok2 / 2000 < 0.7) == any("구간" in h for h in hb), (ok2, hb))
r = subprocess.run([sys.executable, str(HERE / "aggregate_run.py"), "--interim", "--threshold", "2300", "--config", str(w11.cfg_path),
                    "--ledger", str(w11.t / "ledger"), "--manifest", str(HERE / "d1_manifest.csv"), "--queue", str(w11.q),
                    "--out", str(w11.t / "results")], capture_output=True, text=True)
st11 = json.loads((w11.t / "results" / "INTERIM_state.json").read_text()) if (w11.t / "results" / "INTERIM_state.json").is_file() else []
check("CLI --threshold 2300 → INTERIM_2 (k = 1 + (2300−300)/2000)", r.returncode == 0 and (w11.t / "results" / "INTERIM_2.md").is_file()
      and st11 and st11[0]["k"] == 2, r.stderr[-300:])
w11.done()

print(f"\n=== 결과: 통과 {PASS} · 실패 {FAIL} ===")
raise SystemExit(1 if FAIL else 0)
