#!/usr/bin/env python3
"""canary_report.py — verdict on the canary run (generation 0) and extrapolation to the full run. Read-only.

  python canary_report.py                       # uses canary_tasks.csv
  python canary_report.py --tasks FILE

Canary acceptance criteria (all must hold before the full run starts)
  C1 every finished row has a normal classification (pipeline 0, infra_fail 0); "No space left" appears 0 times
     in the reaction logs
  C2 every row with a label passes both the repository gates and the independent check
     (verify.json: SMD in 3 places, dielectric constant, label numbers cross-checked)
  C3 every finished row is cleaned up (.packed, 0 .gbw files); 0 cleanup failures
  C4 no trace of duplicate execution: 0 tasks present in both done and failed, and 0 attempt records of two jobs
     running the same reaction at the same time
     (a reaction cut at the 48 h wall time with its claim left behind is not a duplicate: it is shown separately
     as "cut", and the next generation resumes it)
  C5 at least one row completes in every size band (if a band has only cut rows: "waiting")
  C6 cost extrapolation: node hours and schedule for all 11,596 rows (including SP stage time); reported as numbers
     only, without a pass/fail verdict
  C7 memory: per-reaction ORCA peak (e.g. SCFRESP of the Hessian) x number of ranks x slots of that band
     -> worst case per node <= 82 GB, and the real minimum 'available' memory in the worker logs >= 8 GB.
     Node-local storage (TMPDIR) is tmpfs, so ORCA scratch files and the node-local working trees (TS tree,
     SP working folder) share the memory. If exceeded, reduce the number of slots of that band.
"""
from __future__ import annotations

import argparse, csv, json, re, statistics as stx, sys, time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aggregate_run as ar  # noqa: E402
import cycle_tools as ct  # noqa: E402

NODE_MEM_GB = 82.0
MIN_AVAIL_GB = 8.0          # memory that must really stay free on the node (minimum 'available' in the worker logs)
MAXMEM = re.compile(r"Maximum memory used throughout the entire (\S+?)-calculation:\s+([0-9.]+) MB")


def band_of(n: int, bands: list[dict]) -> str:
    for b in bands:
        if b["min"] <= n <= b["max"]:
            return f"{b['min']}-{b['max']}"
    return "?"


def stage_hours(jd: Path):
    """timing.tsv → {stage: [sum of wall_h, sum of core_h]}. Repeated runs of a stage are added (restarts included).
    If timing.tsv has no sp line, the sp wall time is taken from the mtime difference of .done_inputs and .done_sp."""
    out = defaultdict(lambda: [0.0, 0.0])
    f = jd / "timing.tsv"
    if f.is_file():
        for line in f.read_text().splitlines():
            p = line.split("\t")
            if len(p) >= 5 and p[1].isdigit() and p[2].isdigit():
                h = (int(p[2]) - int(p[1])) / 3600
                out[p[0]][0] += h
                out[p[0]][1] += h * int(p[4] if p[4].isdigit() else 1)
    if "sp" not in out and (jd / ".done_sp").is_file() and (jd / ".done_inputs").is_file():
        out["sp"][0] = max(0.0, ((jd / ".done_sp").stat().st_mtime - (jd / ".done_inputs").stat().st_mtime) / 3600)
    return out


def orca_peak_mb(jd: Path) -> tuple[float, str]:
    """Peak memory per process (MB, module) from the ORCA outputs of a reaction folder. Outputs of stages run
    node-locally are inside ts.tar / sp.tar, and those of packed reactions inside archive.tgz; these are read too."""
    import tarfile
    best, mod = 0.0, ""

    def scan(text: str):
        nonlocal best, mod
        for m in MAXMEM.finditer(text):
            v = float(m.group(2))
            if v > best:
                best, mod = v, m.group(1)

    if not jd.is_dir():
        return best, mod
    for p in jd.rglob("*.out"):
        try:
            scan(p.read_text(errors="replace"))
        except OSError:
            pass
    for tname in ("ts.tar", "sp.tar", "archive.tgz"):
        tp = jd / tname
        if not tp.is_file():
            continue
        try:
            with tarfile.open(tp) as tf:
                for m in tf:
                    if m.isreg() and m.name.endswith(".out"):
                        f = tf.extractfile(m)
                        if f is not None:
                            scan(f.read().decode("utf-8", "replace"))
                    elif m.isreg() and m.name.endswith(".tar"):          # ts.tar inside archive.tgz
                        f = tf.extractfile(m)
                        if f is not None:
                            import io
                            with tarfile.open(fileobj=io.BytesIO(f.read())) as inner:
                                for n in inner:
                                    if n.isreg() and n.name.endswith(".out"):
                                        g = inner.extractfile(n)
                                        if g is not None:
                                            scan(g.read().decode("utf-8", "replace"))
        except (OSError, tarfile.TarError):
            pass
    return best, mod


def claim_cut(qdir: Path, tid: str) -> bool:
    """A reaction is cut when its claim remains but the heartbeat of the owning worker (workers/<job>.alive) is
    missing or has not been updated for more than 15 min."""
    c = qdir / "claims" / tid
    if not c.is_dir():
        return False
    try:
        own = (c / "owner").read_text().split()[0].split(".")[0]
    except (OSError, IndexError):
        return True
    alive = qdir / "workers" / f"{own}.alive"
    return not alive.is_file() or time.time() - alive.stat().st_mtime > 900


def worker_mem_peaks(qdir: Path) -> dict[str, dict]:
    """Status lines written every 2 min to the worker logs (memory used X G, available Y G, TMPDIR used Z G)
    → {size band: {used, avail_min, tmp}}. Node-local storage (TMPDIR) is tmpfs and shares the memory, so the
    minimum of 'available' is the real headroom."""
    out: dict[str, dict] = {}
    pat = re.compile(r"메모리 사용 ([0-9.]+)G 가용 ([0-9.]+)G · TMPDIR 사용 ([0-9.]+)G")
    for p in (qdir / "log").glob("worker.*.log") if (qdir / "log").is_dir() else []:
        t = p.read_text(errors="replace")
        m = re.search(r"SIZE=\[(\d+),(\d+)\]", t)
        if not m:
            continue
        key = f"{m.group(1)}-{m.group(2)}"
        d = out.setdefault(key, {"used": 0.0, "avail_min": float("inf"), "tmp": 0.0})
        for u, av, tmp in pat.findall(t):
            d["used"] = max(d["used"], float(u)); d["avail_min"] = min(d["avail_min"], float(av))
            d["tmp"] = max(d["tmp"], float(tmp))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(HERE / "canary_tasks.csv"))
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(HERE / "config_run.yaml"))
    run = cfg.get("run") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 16}]
    nc = int(run.get("nc", 4))
    jobs = Path(cfg["scratch"]) / "jobs"; q = Path(cfg["scratch"]) / "queue"
    man = {r["job_id"]: r for r in csv.DictReader(open(HERE / "d1_manifest.csv"))}
    T = list(csv.DictReader(open(a.tasks)))
    qs = ar.queue_states(q)

    rows = []
    for t in T:
        j = t["job_id"]; jd = jobs / j; m = man[j]
        st = qs.get(t["task_id"])
        cls, reason = ar.classify(jd, st)
        if st is None and cls == "running":
            cls = "pending"
        sh = stage_hours(jd)
        lab = ar.load_label(jd)
        sp_core = (lab or {}).get("sp_coreh", {}).get("total")
        wall = sum(v[0] for v in sh.values())
        core = sum(v[1] for k, v in sh.items() if k != "sp") + (sp_core if sp_core is not None else sh.get("sp", [0, 0])[0] * 5)
        ver = ar.verify_result(jd)
        peak, mod = orca_peak_mb(jd)
        att = ct.parse_attempts(q / "attempts" / t["task_id"])
        log = q / "log" / f"{t['task_id']}.log"
        nospace = log.is_file() and "No space left" in log.read_text(errors="replace")
        rows.append(dict(task=t["task_id"], job=j, n=int(m["n_heavy"]), band=band_of(int(m["n_heavy"]), bands),
                         dipole=m["dipole"], cls=cls, reason=reason[:70], wall=wall, core=core,
                         ts_wall=sh.get("ts", [0, 0])[0], sp_wall=sh.get("sp", [0, 0])[0],
                         packed=(jd / ".packed").is_file(),
                         gbw=len(list(jd.rglob("*.gbw"))) if (jd.is_dir() and (jd / ".packed").is_file()) else 0,
                         verify=None if ver is None else bool(ver.get("pass")),
                         repo_gates=None if not lab else all((lab.get("gates") or {}).values()),
                         pack_failed=(q / "pack_failed" / t["task_id"]).exists(),
                         cut=claim_cut(q, t["task_id"]), n_att=len(att), att=att,
                         run_h=((time.time() - att[-1]["start"]) / 3600 if att and att[-1]["end"] is None else None),
                         peak_mb=peak, peak_mod=mod, nospace=nospace))

    print(f"=== 카나리아 {len(rows)}건 ===")
    print(f"  {'task':7s} {'n':>3s} {'분류':16s} {'벽시계h':>7s} {'TS h':>5s} {'SP h':>5s} {'코어h':>6s} {'ORCA최대':>8s} 검사 정리  쌍극자")
    for r in rows:
        v = {None: "-", True: "통과", False: "탈락"}[r["verify"]]
        c = r["cls"] + (" (잘림)" if r["cut"] else (f" {r['run_h']:.1f}h째" if r.get("run_h") is not None and r["cls"] in ar.OPEN else ""))
        print(f"  {r['task']:7s} {r['n']:3d} {c:16s} {r['wall']:7.1f} {r['ts_wall']:5.1f} {r['sp_wall']:5.1f} {r['core']:6.1f} "
              f"{r['peak_mb']:6.0f}MB {v:4s} {'예' if r['packed'] else '-':3s}  {r['dipole']}")

    fin = [r for r in rows if r["cls"] in ar.FINAL]
    labeled = [r for r in rows if r["cls"] == "ok"]
    res = {}
    res["C1"] = all(r["cls"] not in ("pipeline", "infra_fail") for r in fin) and not any(r["nospace"] for r in rows)
    res["C2"] = all(r["verify"] is True and r["repo_gates"] for r in labeled) and bool(labeled)
    res["C3"] = all(r["packed"] and r["gbw"] == 0 for r in fin) and not any(r["pack_failed"] for r in rows)
    both = set(x.name for x in (q / "done").iterdir()) & set(x.name for x in (q / "failed").iterdir()) \
        if (q / "done").is_dir() and (q / "failed").is_dir() else set()
    overlap = []                         # two attempts on the same reaction overlap in time = concurrent execution
    for r in rows:
        iv = sorted((x["start"], x["end"] or 10 ** 12) for x in r["att"])
        overlap += [r["task"] for (s1, e1), (s2, e2) in zip(iv, iv[1:]) if s2 < e1]
    res["C4"] = (not both) and not overlap
    by_band = defaultdict(list)
    for r in rows:
        by_band[r["band"]].append(r)
    c5 = {}
    for b in bands:
        k = f"{b['min']}-{b['max']}"
        c5[k] = "PASS" if any(r["cls"] == "ok" for r in by_band[k]) else (
            "대기" if any(r["cut"] or r["cls"] in ar.OPEN for r in by_band[k]) else "FAIL")
    res["C5"] = all(v == "PASS" for v in c5.values())

    print(f"\n=== 판정 (끝남 {len(fin)}/{len(rows)}, 라벨 {len(labeled)}, 잘림 {sum(r['cut'] for r in rows)}) ===")
    names = {"C1": "끝난 행 정상 분류 (pipeline·infra 0, 디스크 꽉 참 0)", "C2": "라벨 = 저장소 게이트 + 독립 검사 통과",
             "C3": "정리 완료 (gbw 0, 정리 실패 0)", "C4": "중복 실행 흔적 없음", "C5": "크기 구간마다 1건 이상 완주"}
    for k, v in res.items():
        st = "대기" if not fin else ("PASS" if v else "FAIL")
        if k == "C5" and fin and not v and all(x in ("PASS", "대기") for x in c5.values()):
            st = "대기"
        print(f"  {k} {names[k]:44s} {st}" + (f"   {c5}" if k == "C5" else ""))
    if overlap:
        print(f"  ⚠ 동시 실행된 반응: {' '.join(sorted(set(overlap)))}")
    eng = [r["task"] for r in rows if r["cls"] == "engine_abnormal"]
    if eng:
        print(f"  ⚠ engine_abnormal {len(eng)}건 ({' '.join(eng)}) — ORCA 비정상 종료 뒤 TS 없음. 노드 디스크·메모리 문제인지 로그를 볼 것")
    cut = [r for r in rows if r["cut"]]
    if cut:
        print(f"  잘림(48시간) {len(cut)}건: " + " ".join(f"{r['task']}(n={r['n']})" for r in cut)
              + " — 다음 세대(cycle)가 이어 받는다. 같은 반응이 진전 없이 두 번 잘리면 parked 로 빠진다")

    # ---- C6 extrapolation (per-band mean of completed ok rows x full-run rows per band; node hours via band slots)
    print("\n=== C6 비용 외삽 (완주한 행의 구간별 평균 × 본실험 구간별 건수) ===")
    counts = defaultdict(int)
    for m in man.values():
        counts[band_of(int(m["n_heavy"]), bands)] += 1
    tot_core = node_h = 0.0; missing = []; longest = 0.0
    print(f"  {'구간':7s} {'본실험':>6s} {'칸':>3s} {'완주':>4s} {'평균 벽시계h':>11s} {'최대':>6s} {'평균 코어h':>9s} {'노드시간':>8s}")
    for b in bands:
        k = f"{b['min']}-{b['max']}"; done_b = [r for r in by_band[k] if r["cls"] == "ok"]
        if not done_b:
            missing.append(k); print(f"  {k:7s} {counts[k]:6d} {b['slots']:3d} {0:4d}  (완주 없음 — 외삽 불가)"); continue
        mw = stx.mean(r["wall"] for r in done_b); mc = stx.mean(r["core"] for r in done_b)
        nh = mw * counts[k] / b["slots"]
        longest = max(longest, max(r["wall"] for r in done_b))
        tot_core += mc * counts[k]; node_h += nh
        print(f"  {k:7s} {counts[k]:6d} {b['slots']:3d} {len(done_b):4d} {mw:11.1f} {max(r['wall'] for r in done_b):6.1f} {mc:9.1f} {nh:8,.0f}")
    if missing:
        print(f"  ⚠ 완주가 없는 구간 {missing} 은 외삽에서 빠졌다 — 그 구간의 잘린 반응이 끝날 때까지 기다릴 것")
    print(f"\n  11,596건 합계(빠진 구간 제외): 코어시간 ≈ {tot_core:,.0f} · 노드시간 ≈ {node_h:,.0f} (칸이 쉬는 시간 제외)")
    nodes_all = sum(-(-counts["%d-%d" % (b["min"], b["max"])] // b["slots"]) for b in bands)
    gens = max(1, -(-int(longest) // 46)) if longest else "?"
    print(f"  모두 한꺼번에 띄우면: 한 세대(48h)에 {nodes_all} 노드 · "
          f"가장 긴 완주 {longest:.0f} h → 세대 수 ≈ {gens} (잘린 반응은 다음 세대가 이어 감)")
    long_ = [r for r in rows if r["wall"] > 40]
    if long_:
        print(f"  ⚠ 벽시계 40 h 를 넘긴 행 {len(long_)}건: " + " ".join(f"{r['task']}({r['wall']:.0f}h)" for r in long_))
    big = [r for r in rows if r["n"] >= 25]
    if big:
        slow = [r for r in big if r["wall"] > 40 or r["cut"]]
        print(f"  long 큐(120 h) 판단: 무거운 원자 25–30 행 {len(big)}건 중 40 h 넘게 걸렸거나 48 h 에 잘린 것 {len(slow)}건 → "
              + ("long 풀을 켜는 것을 권한다 (config run.long_pool.enabled: true)" if slow else
                 "아직 근거 없음 (모두 40 h 안에 끝났거나 아직 도는 중 — 끝날 때까지 볼 것)"))

    # ---- C7 memory (the ORCA processes and the node-local tmpfs share the same 94 GB)
    print(f"\n=== C7 메모리 (노드 약 {NODE_MEM_GB:.0f} GB 사용 가능 · TMPDIR 은 tmpfs 라 메모리를 같이 쓴다) ===")
    wm = worker_mem_peaks(q)
    c7 = True; c7_seen = 0
    for b in bands:
        k = f"{b['min']}-{b['max']}"; rs = [r for r in by_band[k] if r["peak_mb"] > 0]
        w = wm.get(k)
        real = (f"실제: 사용 최대 {w['used']:.0f} GB · 가용 최소 {w['avail_min']:.0f} GB · TMPDIR 최대 {w['tmp']:.1f} GB"
                if w and w["avail_min"] != float("inf") else "실제: worker 로그 없음")
        if not rs:
            print(f"  {k:7s} ORCA 출력 없음 · {real}"); continue
        top = max(rs, key=lambda r: r["peak_mb"]); c7_seen += 1
        worst = top["peak_mb"] / 1024 * nc * b["slots"]
        bad = worst > NODE_MEM_GB or (w is not None and w["avail_min"] < MIN_AVAIL_GB)
        c7 &= not bad
        print(f"  {k:7s} 프로세스 최대 {top['peak_mb']:.0f} MB ({top['peak_mod']}, {top['task']} n={top['n']}) × {nc}랭크 × 칸 {b['slots']}"
              f" = 최악 {worst:.0f} GB · {real} · {'⚠ 칸 수를 줄일 것' if bad else 'ok'}")
    if c7_seen < len(bands):
        st7, c7 = f"대기 (ORCA 출력이 있는 구간 {c7_seen}/{len(bands)})", False      # judged only once every band is measured
    else:
        st7 = "PASS" if c7 else "FAIL (config run.bands 의 slots 를 줄인 뒤 cycle)"
    print(f"  C7 {st7}  "
          f"(기준: 최악 추정 ≤ {NODE_MEM_GB:.0f} GB, 실제 가용 최소 ≥ {MIN_AVAIL_GB:.0f} GB)")
    return 0 if fin and all(res.values()) and c7 else 1


if __name__ == "__main__":
    raise SystemExit(main())
