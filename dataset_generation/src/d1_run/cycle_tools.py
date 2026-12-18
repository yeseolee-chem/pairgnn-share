#!/usr/bin/env python3
"""cycle_tools.py — close a generation and plan the next one. Called by main_submit.sh cycle (login node).

  python cycle_tools.py close --gen K --alive FILE      # close generation K (FILE = my live job ids, one per line)
  python cycle_tools.py plan  --gen K                   # plan of generation K → $Q/gen/K/plan.tsv, $Q/max_inflight
  python cycle_tools.py attempts T00001                 # interpret the attempt record of one reaction
  python cycle_tools.py stale --gen K --alive FILE      # leftover rule (if config, scripts or environment changed)
  `python cycle_tools.py adopt-pilot`                   # adopt finished trial rows as is (done + cleanup pending)

Closing a generation (only when no d1w/d1c job is running — the shell checks qstat, this script re-checks heartbeats)
  A reaction whose claim remains was cut at the wall time (48 h) or its node died. For each such reaction:
    - append an end line to its attempt record (attempts/<T>): time of the last heartbeat, and whether new
      calculation outputs appeared during that attempt
    - remove the claim (the next generation resumes the reaction at once). Claims of live jobs (long queue etc.)
      are not touched
    - remove a leftover cleanup lock (.packlock) (all jobs have ended, so no cleanup process is left)
    - after PARK_AFTER consecutive attempts without progress (each at least PARK_MIN_H hours): parked/<T> — a single
      calculation takes longer than 48 h. The reaction is left out of the next generation and reported as a
      long-queue (120 h) candidate.
  The worker registry (workers/) is summarised into one file, gen/K/workers.tsv, and removed (saves file count).

Planning the next generation
  remaining reactions = tasks.csv − done − failed − parked − harvested. Per size band (config run.bands):
  nodes = ⌈remaining reactions / slots⌉. If the scratch file quota cannot take all of them at once, a concurrency
  cap M is set and the nodes are split across bands by their share of remaining reactions (a freed slot takes the
  next reaction of the same band).
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, re, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger as LG  # noqa: E402

STALE_AGE_S = int(os.environ.get("STALE_AGE_S", 900))   # same value as the worker (reduced in tests)
ALIVE_AGE_S = int(os.environ.get("ALIVE_AGE_S", 300))   # the worker touches workers/<job>.alive every 2 min
PARK_AFTER = 2          # park after this many consecutive attempts without progress
PARK_MIN_H = float(os.environ.get("D1_PARK_MIN_H", 24))   # min. hours per such attempt (attempts cut early don't count)
NO_PROGRESS_SLACK_S = 60
MAX_RUN = 800           # per-user limits of the normal queue (qstat -Qf normal: max_run u:800, max_queued u:1000)
MAX_QUEUED = 1000


def kv(line: str) -> dict:
    return dict(p.split("=", 1) for p in line.split()[1:] if "=" in p) | {"_ev": line.split()[0] if line.split() else ""}


def parse_attempts(path: Path) -> list[dict]:
    """List of attempts: [{start, deadline, job, end, reason, rc, progress}] (in time order)."""
    out: list[dict] = []
    if not path.is_file():
        return out
    cur = None
    for line in path.read_text().splitlines():
        d = kv(line)
        if d["_ev"] == "start":
            cur = {"start": int(d.get("t", 0)), "deadline": int(d.get("deadline", 0) or 0), "job": d.get("job", ""),
                   "gen": d.get("gen", ""), "end": None, "reason": None, "rc": None, "progress": None}
            out.append(cur)
        elif d["_ev"] == "end":
            # an end line closes the most recent open attempt (the one of the same job, if there is one)
            tgt = None
            for a in reversed(out):
                if a["end"] is None and (not d.get("job") or a["job"] == d.get("job")):
                    tgt = a; break
            if tgt is None:
                tgt = next((a for a in reversed(out) if a["end"] is None), None)
            if tgt is None:
                continue
            tgt["end"] = int(d.get("t", 0))
            tgt["reason"] = d.get("reason") or ("rc=" + d["rc"] if "rc" in d else "")
            tgt["rc"] = d.get("rc")
    return out


def progress_log(jd: Path) -> list[tuple[int, int]]:
    """Progress log appended by the worker heartbeat ($JD/.progress: one "time n_finished_calculations" line each)."""
    out = []
    p = jd / ".progress"
    if p.is_file():
        for line in p.read_text(errors="replace").splitlines():
            q = line.split()
            if len(q) == 2 and q[0].isdigit() and q[1].isdigit():
                out.append((int(q[0]), int(q[1])))
    return out


def attempt_progress(a: dict, log: list[tuple[int, int]]) -> int | None:
    """Increase in finished calculations during the attempt. None (unknown) if the attempt has < 2 records."""
    if a["end"] is None:
        return None
    pts = [v for t, v in log if a["start"] <= t <= a["end"] + 120]
    if len(pts) < 2:
        return None
    return pts[-1] - pts[0]


def no_progress(a: dict) -> bool:
    return a.get("progress") == 0


def park_decision(attempts: list[dict], log: list[tuple[int, int]] | None = None) -> str | None:
    """A reason string if the last PARK_AFTER attempts were all cut, without progress (0 finished calculations)
    and at least PARK_MIN_H long; otherwise None."""
    for a in attempts:
        if log is not None:
            a["progress"] = attempt_progress(a, log)
    done = [a for a in attempts if a["end"] is not None]
    if len(done) < PARK_AFTER:
        return None
    last = done[-PARK_AFTER:]
    if all(a["reason"] in ("killed", "dead_owner") and no_progress(a) and (a["end"] - a["start"]) >= PARK_MIN_H * 3600
           for a in last):
        hrs = ", ".join(f"{(a['end'] - a['start']) / 3600:.0f}h" for a in last)
        return f"진전 없이 {PARK_AFTER}번 잘림 ({hrs}) — 계산 하나가 벽시계보다 길다"
    return None


def cmd_close(a, cfg, qdir: Path) -> int:
    alive = set()
    if a.alive and Path(a.alive).is_file():
        alive = {x.strip().split(".")[0] for x in Path(a.alive).read_text().split() if x.strip()}
    now = time.time()
    # Heartbeats (every 2 min) are checked too, so a live worker's claims are not removed even if qstat misses its job.
    fresh = [(p.name[:-6], int(now - p.stat().st_mtime)) for p in (qdir / "workers").glob("*.alive")
             if now - p.stat().st_mtime < ALIVE_AGE_S and p.name[:-6] not in alive] if (qdir / "workers").is_dir() else []
    if fresh and not a.force:
        wait = max(ALIVE_AGE_S - age for _, age in fresh)
        print(f"qstat 에는 없지만 하트비트가 {ALIVE_AGE_S // 60}분 안에 갱신된 worker 가 있다 "
              f"({' '.join(f'{j}({age}s 전)' for j, age in fresh[:5])}) — 아무것도 바꾸지 않았다. 약 {wait // 60 + 1}분 뒤 다시 칠 것"); return 2
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    jobs = scratch / "jobs"
    tasks = {t["task_id"]: t for t in csv.DictReader(open(a.tasks))}
    cl = qdir / "claims"
    killed, kept, parked = [], [], []
    for c in sorted(cl.iterdir()) if cl.is_dir() else []:
        if ".takeover." in c.name:
            continue
        tid = c.name
        own_line = (c / "owner").read_text().split() if (c / "owner").is_file() else []
        own = own_line[0].split(".")[0] if own_line else ""
        if own and own in alive:
            kept.append(tid); continue
        t_end = int((c / "owner").stat().st_mtime) if (c / "owner").is_file() else int(c.stat().st_mtime)
        job = tasks.get(tid, {}).get("job_id", tid)
        jd = jobs / job
        att = qdir / "attempts" / tid
        att.parent.mkdir(parents=True, exist_ok=True)
        with open(att, "a") as f:
            f.write(f"end gen={a.gen} job={own} t={t_end} reason=killed closed_by=cycle\n")
        if (jd / ".packlock").exists():
            shutil.rmtree(jd / ".packlock", ignore_errors=True)
        shutil.rmtree(c, ignore_errors=True)
        killed.append(tid)
        why = park_decision(parse_attempts(att), progress_log(jd))
        if why and not (qdir / "done" / tid).exists():
            (qdir / "parked").mkdir(exist_ok=True)
            (qdir / "parked" / tid).write_text(f"{why} (세대 {a.gen}, {time.strftime('%F %T')})\n")
            with open(att, "a") as f:
                f.write(f"parked gen={a.gen} t={int(now)} why={why.replace(' ', '_')}\n")
            parked.append(tid)
    for m in cl.glob("*.takeover.*") if cl.is_dir() else []:
        tid = m.name.split(".")[0]
        if tid not in kept:
            shutil.rmtree(m, ignore_errors=True)
    # summarise the worker registry into gen/K/workers.tsv (one file)
    wd = qdir / "workers"; gd = qdir / "gen" / str(a.gen); gd.mkdir(parents=True, exist_ok=True)
    rows = []
    if wd.is_dir():
        for p in sorted(wd.iterdir()):
            if p.suffix or "." in p.name:
                continue
            if p.name in alive:
                continue
            info = dict(x.split("=", 1) for x in p.read_text().split() if "=" in x)
            end = wd / f"{p.name}.end"
            info |= dict(x.split("=", 1) for x in end.read_text().split() if "=" in x) if end.is_file() else {"reason": "잘림(하트비트 끊김)"}
            cl_f = wd / f"{p.name}.claims"
            info["n_claims"] = str(len(cl_f.read_text().split())) if cl_f.is_file() else "0"
            info["job"] = p.name
            rows.append(info)
        with open(gd / "workers.tsv", "a") as f:
            for r in rows:
                f.write("\t".join(f"{k}={v}" for k, v in sorted(r.items())) + "\n")
        gone = {r["job"] for r in rows}
        for p in list(wd.iterdir()):
            base = p.name.split(".")[0]
            if base in gone and (p.name == base or p.name.startswith(base + ".")):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
    reasons = Counter(r.get("reason", "?") for r in rows)
    print(f"세대 {a.gen} 닫기: 잘린 반응 {len(killed)}건 (claim 지움) · 살아 있는 잡의 claim {len(kept)}건은 남김 · "
          f"새로 parked {len(parked)}건 · worker {len(rows)}개 ({', '.join(f'{k} {v}' for k, v in reasons.items())})")
    if parked:
        print("  parked: " + " ".join(parked[:20]) + (" …" if len(parked) > 20 else ""))
    (gd / "closed").write_text(time.strftime("%F %T") + f" killed={len(killed)} parked={len(parked)}\n")
    return 0


def read_list(p: Path) -> set[str]:
    return {x.strip() for x in p.read_text().split()} if p.is_file() else set()


def max_priority(qdir: Path) -> int | None:
    """$Q/max_priority: priorities above this value are not run yet. No limit if the file is absent."""
    try:
        return int((qdir / "max_priority").read_text().strip())
    except (OSError, ValueError):
        return None


def long_priority(qdir: Path) -> int | None:
    """$Q/long_prio (config run.long_priority, written by cycle): only the long pool takes rows of this priority."""
    try:
        return int((qdir / "long_prio").read_text().strip())
    except (OSError, ValueError):
        return None


def remaining(cfg, qdir: Path, tasks_path: Path, ld: Path, include_long: bool = False) -> list[dict]:
    """Unfinished reactions (done, failed, parked and harvested excluded). With include_long=False the long list is
    excluded too (for the normal pool). If $Q/max_priority exists, higher priorities are excluded as well (carbonyl
    ylides held back until the hold check)."""
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    skip = set()
    for d in ("done", "failed", "parked"):
        if (qdir / d).is_dir():
            skip |= set(os.listdir(qdir / d))
    skip |= set(harvested)
    if not include_long:
        skip |= read_list(qdir / "long.list")
        skip |= read_list(qdir / "skl.list")                      # largest rows, taken by the SKL pool
    mp = max_priority(qdir)
    lpr = None if include_long else long_priority(qdir)
    return [t for t in csv.DictReader(open(tasks_path)) if t["task_id"] not in skip
            and (mp is None or int(t.get("priority") or 0) <= mp)
            and (lpr is None or int(t.get("priority") or 0) != lpr)]


def claimed(qdir: Path) -> set[str]:
    return {x for x in os.listdir(qdir / "claims") if ".takeover." not in x} if (qdir / "claims").is_dir() else set()


# ---------------------------------------------------------------- claims whose owner job has ended (top-up)
# Used to top up after the first normal jobs end. Same as the worker's takeover rule (worker_pool.sh claim_is_stale):
# the owner's job is not in qstat, and the owner file (touched by the heartbeat every 2 min) has been unchanged for more
# than STALE_AGE_S. Claims without an owner file are not counted (the worker waits EMPTY_OWNER_AGE_S = 6 h for those).
# Used only with the environment variable D1_TOPUP_ORPHANS=1: topplan counts such rows as not yet claimed by anyone, and
# sklreclaim releases them from the SKL list.
# New workers take these rows over via the takeover in worker_pool.sh and resume from the checkpoints (ts.tar, sp.tar).
def alive_job_ids() -> set[str] | None:
    """Job ids from qstat -u $USER (parsed as in the worker's alive_jobs). None if qstat fails.
    Tests replace the command via QSTAT."""
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    try:
        out = subprocess.run([os.environ.get("QSTAT", "qstat"), "-u", user], capture_output=True, text=True, timeout=180)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    ids = set()
    for line in out.stdout.splitlines():
        tok = line.split()
        if tok and re.match(r"^[0-9]+", tok[0]):
            ids.add(re.sub(r"[.\[].*$", "", tok[0]))
    return ids


def submitted_jobs(qdir: Path) -> dict[str, str]:
    """Job ids submitted by this campaign → their line in submissions.log (last field '<id>.pbs')."""
    out = {}
    p = qdir / "submissions.log"
    if p.is_file():
        for line in p.read_text(errors="replace").splitlines():
            m = re.search(r"\s(\d+)\.pbs\s*$", line)
            if m:
                out[m.group(1)] = line
    return out


def orphan_claims(qdir: Path) -> tuple[set[str], str, dict]:
    """(set of tasks whose claim's owner job has ended, one-line note, detailed counts). ValueError if qstat cannot be
    trusted — nothing is counted then. Only claims a worker can take over are counted: the owner's job is not in qstat,
    the owner file and that job's .alive have been unchanged for more than STALE_AGE_S, and the row is listed in the
    owner's workers/<job>.claims (the conditions of worker_pool.sh dead_workers / next_task)."""
    alive = alive_job_ids()
    if alive is None:
        raise ValueError("qstat 을 읽지 못했다")
    sub = submitted_jobs(qdir)
    if not (alive & set(sub)):
        raise ValueError(f"qstat 에 이 캠페인의 잡이 하나도 없다 (qstat {len(alive)}개) — qstat 결과를 믿지 않는다")
    now = time.time(); out = set(); young = 0; untakeable = 0
    wd = qdir / "workers"; claims_of: dict[str, set[str]] = {}
    for x in sorted(claimed(qdir)):
        o = qdir / "claims" / x / "owner"
        try:
            own = o.read_text().split()[0].split(".")[0]; mt = o.stat().st_mtime
        except Exception:
            continue
        if own in alive:
            continue
        al = wd / f"{own}.alive"
        try:
            al_age = now - al.stat().st_mtime
        except OSError:
            untakeable += 1; continue                     # without .alive the job never enters the worker's dead list
        if now - mt < STALE_AGE_S or al_age < STALE_AGE_S:
            young += 1; continue
        if own not in claims_of:
            try:
                claims_of[own] = set((wd / f"{own}.claims").read_text().split())
            except OSError:
                claims_of[own] = set()
        if x not in claims_of[own]:
            untakeable += 1; continue
        out.add(x)
    # jobs past their wall time but still in qstat (ending): their rows are not counted yet
    ending = 0
    for j in alive & set(sub):
        try:
            reg = (wd / j).read_text()
            dl = int(re.search(r"deadline=(\d+)", reg).group(1))
        except Exception:
            continue
        if dl < now:
            ending += 1
    info = dict(alive=len(alive), orphans=len(out), young=young, untakeable=untakeable, ending=ending)
    note = (f"qstat 잡 {len(alive)}개 · 주인 잡이 끝난 claim {len(out)}개"
            + (f" · 주인이 끝난 지 {STALE_AGE_S // 60}분이 안 된 {young}개는 아직 세지 않음" if young else "")
            + (f" · 넘겨받을 수 없는 claim {untakeable}개 (.alive 또는 .claims 기록 없음)" if untakeable else "")
            + (f" · ⚠ 벽시계가 지났는데 qstat 에 남은 잡 {ending}개 (끝나는 중)" if ending else ""))
    return out, note, info


def orphan_mode_ready(qdir: Path, what: str) -> tuple[set[str], bool]:
    """Common check for D1_TOPUP_ORPHANS=1: (owner-less claims, whether to proceed). If a claim has only just died or
    a job is still ending, only part of the rows would be counted, so it does not proceed — rerun the same command
    about 15 min later."""
    try:
        orphans, note, info = orphan_claims(qdir)
    except ValueError as e:
        print(f"{what}: 하지 않는다 — {e}"); return set(), False
    print("  " + note)
    if info["young"] or info["ending"]:
        print(f"{what}: 아직 하지 않는다 — 끝난 지 {STALE_AGE_S // 60}분이 안 된 잡이 있다. 15분쯤 뒤 같은 명령을 다시 칠 것"); return orphans, False
    return orphans, True


def cmd_topplan(a, cfg, qdir: Path) -> int:
    """Top-up during a generation (main_submit.sh topup): released rows nobody has claimed yet → gen/<gen>/topup.tsv
    (same columns as plan.tsv). The long list, SKL list, long-only priority and parked rows are excluded (remaining),
    and so are rows already claimed. Per band, nodes = ⌈rows / slots⌉. With the environment variable D1_TOPUP_MAX=N
    the total is reduced to N (only up to the concurrency limit): a band's share is proportional to the predicted
    sum of its waiting rows ÷ slots (node hours), and no band gets more than ⌈rows / slots⌉.
    One job per line, bands interleaved in that ratio (submit_topup reads the file backwards), so the band ratio
    holds even if qsub stops partway."""
    run = cfg.get("run") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 16}]
    nc = int(run.get("nc", 8))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    held = claimed(qdir)
    orphans: set[str] = set()
    orphan_mode = os.environ.get("D1_TOPUP_ORPHANS") == "1"
    if orphan_mode:                                       # also count claims of ended owner jobs (taken over)
        orphans, ok = orphan_mode_ready(qdir, "보충 계획")
        if not ok:
            return 1
        held = held - orphans
    rem = [t for t in remaining(cfg, qdir, Path(a.tasks), ld) if t["task_id"] not in held]
    gd = qdir / "gen" / str(a.gen); gd.mkdir(parents=True, exist_ok=True)
    per = []
    for b in bands:
        g = [t for t in rem if b["min"] <= int(man[t["job_id"]]["n_heavy"]) <= b["max"]]
        n = len(g)
        need = (sum(float(t.get("pred_h") or 0) for t in g) or n) / b["slots"]
        per.append({**b, "n": n, "cap": math.ceil(n / b["slots"]) if n else 0, "need": need, "want": 0})
    lim = os.environ.get("D1_TOPUP_MAX", "").strip()
    if lim and not lim.isdigit():
        print(f"보충 계획을 만들지 않는다: D1_TOPUP_MAX={lim!r} 는 0 이상의 정수가 아니다"); return 1
    limit = int(lim) if lim else None
    total = sum(p["cap"] for p in per)
    if limit is not None:
        total = min(total, limit)
    W = sum(p["need"] for p in per if p["cap"]) or 1.0
    seq = []
    for k in range(1, total + 1):                       # band with max (share × k − given); tie: larger molecules
        i = max((j for j, p in enumerate(per) if p["want"] < p["cap"]), key=lambda j: (per[j]["need"] / W * k - per[j]["want"], j))
        per[i]["want"] += 1; seq.append(i)
    # Top-up jobs for owner-less claims spell the size-band upper bound differently (014, 019, 024, 099). The worker
    # compares this value as an awk number, so the band it serves is the same; only the "nothing to take over from this
    # dead job" marker (workers/<job>.cleared.<min>-<max>) is kept separately, so that a marker written by an older job
    # with little time left does not block takeovers by a new 48 h job (reproduced in a review).
    hi = (lambda v: f"0{v}") if orphan_mode else str
    rows = [f"{per[i]['min']}\t{hi(per[i]['max'])}\t{per[i]['slots']}\t{nc}\t{per[i]['n']}\t1" for i in reversed(seq)]
    (gd / "topup.tsv.tmp").write_text("size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n" + "".join(r + "\n" for r in rows))
    os.replace(gd / "topup.tsv.tmp", gd / "topup.tsv")
    n_orph = sum(1 for t in rem if t["task_id"] in orphans)
    print(f"보충 계획 (세대 {a.gen}): 아직 아무도 잡지 않은 풀린 행 {len(rem):,}건"
          + (f" (그중 주인 잡이 끝난 claim {n_orph:,}건)" if orphans else "") + f" → 노드 {total}개"
          + (f" (D1_TOPUP_MAX={limit})" if limit is not None else ""))
    for p in per:
        if p["n"]:
            print(f"  무거운 원자 {p['min']:>2}–{p['max']:<3} {p['n']:>6,}건 · 노드 {p['want']:>4} × 칸 {p['slots']}"
                  + (f"  (행마다 한 칸이면 {p['cap']})" if p["want"] != p["cap"] else ""))
    return 0


def cmd_orphanrelease(a, cfg, qdir: Path) -> int:
    """Release claims whose owner job has ended, returning those rows to the unclaimed state.
    The worker takeover can be blocked by the "nothing to take over" marker (workers/<job>.cleared.<band>): in one case
    all 288 jobs that ended within the same five minutes were marked under the new band name as well, and 391 rows were
    left. A released row is taken by any slot with a new claim (mkdir), and run_task.sh resumes it from the checkpoints
    (ts.tar, sp.tar).
    For these rows only, it does what cycle close does: an end line in the attempt record (closed_by=release), removal
    of .packlock, and moving the claim folder to $Q/released/.
    It first creates the marker folder a worker uses for a takeover (claims/<T>.takeover.<owner>.<claim time>), so it
    does not collide with a worker taking over at the same time."""
    orphans, ok = orphan_mode_ready(qdir, "claim 풀기")
    if not ok:
        return 1
    rel = qdir / "released"; rel.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jobs = qdir.parent / "jobs"
    n_rel = n_skip = 0
    for t in sorted(orphans):
        c = qdir / "claims" / t
        try:
            own_full = (c / "owner").read_text().split()[0]; mt = int(c.stat().st_mtime); omt = int((c / "owner").stat().st_mtime)
        except Exception:
            n_skip += 1; continue
        m = qdir / "claims" / f"{t}.takeover.{own_full}.{mt}"
        try:
            m.mkdir()
        except OSError:
            n_skip += 1; continue                         # another worker is taking it over right now
        try:
            own2 = (c / "owner").read_text().split()[0]
            if own2 != own_full or int(c.stat().st_mtime) != mt or time.time() - (c / "owner").stat().st_mtime < STALE_AGE_S:
                n_skip += 1; continue                     # changed in the meantime
            with open(qdir / "attempts" / t, "a") as f:
                f.write(f"end gen={a.gen} job={own_full.split('.')[0]} t={omt} reason=killed closed_by=release\n")
            if (jobs / t / ".packlock").exists():
                shutil.rmtree(jobs / t / ".packlock", ignore_errors=True)
            os.rename(c, rel / f"{t}.{stamp}")
            n_rel += 1
        except Exception as e:
            print(f"  {t}: 풀지 못했다 ({e})"); n_skip += 1
        finally:
            try:
                m.rmdir()
            except OSError:
                pass
    print(f"claim 풀기: {n_rel}행을 아무도 잡지 않은 행으로 돌렸다 (건너뜀 {n_skip}) · 옮긴 claim 폴더 {rel}/<행>.{stamp}")
    return 0


def cmd_longrelease(a, cfg, qdir: Path) -> int:
    """Remove rows nobody has claimed yet from the long list so that the normal and SKL pools can take them too (all
    waiting rows go to the remaining jobs). Normal and SKL workers skip rows on the long list, so while all long slots
    are busy those rows only wait.
    long/tasks.csv is left unchanged — long jobs keep claiming when a slot frees up (a row has only one claim, so it
    never runs twice). Finished, claimed and parked rows stay on the list. The list before the change is kept as
    log/long.list.bak_release_<time>."""
    ll = qdir / "long.list"
    if not ll.is_file():
        print("long 목록이 없다"); return 0
    lst = [x.strip() for x in ll.read_text().split() if x.strip()]
    fin = set()
    for d in ("done", "failed", "parked"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    held = claimed(qdir)
    keep = [t for t in lst if t in fin or t in held]
    back = [t for t in lst if t not in set(keep)]
    if not back:
        print(f"long 목록: 풀 행이 없다 (목록 {len(lst)}행 — 모두 끝났거나 잡혔거나 parked)"); return 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (qdir / "log").mkdir(exist_ok=True)
    shutil.copy2(ll, qdir / "log" / f"long.list.bak_release_{stamp}")
    (qdir / "long.list.tmp").write_text("".join(t + "\n" for t in keep)); os.replace(qdir / "long.list.tmp", ll)
    print(f"long 목록: {len(back)}행을 normal · SKL 도 잡을 수 있게 풀었다 (목록에 남긴 것 {len(keep)} — 끝났거나 잡혔거나 parked)"
          f" · 바꾸기 전 목록 log/long.list.bak_release_{stamp}")
    return 0


def cmd_sklreclaim(a, cfg, qdir: Path) -> int:
    """When SKL jobs cannot start: rows nobody has claimed yet are removed from the SKL list and returned to normal
    (finished and claimed rows stay).
    D1_TOPUP_ORPHANS=1: after SKL jobs ended at their wall time, claims whose owner job has ended are released as well
    (normal workers take them over).
    Parked rows stay parked even when removed from the list (the normal pool skips parked rows)."""
    sl = qdir / "skl.list"
    if not sl.is_file():
        print("SKL 목록이 없다"); return 0
    lst = [x.strip() for x in sl.read_text().split() if x.strip()]
    fin = set()
    for d in ("done", "failed"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    held = claimed(qdir)
    if os.environ.get("D1_TOPUP_ORPHANS") == "1":
        orphans, ok = orphan_mode_ready(qdir, "SKL 회수")
        if not ok:
            return 1
        held = held - orphans
    keep = [t for t in lst if t in fin or t in held]
    back = [t for t in lst if t not in set(keep)]
    (qdir / "skl.list.tmp").write_text("".join(t + "\n" for t in keep)); os.replace(qdir / "skl.list.tmp", sl)
    tf = qdir / "skl" / "tasks.csv"
    if tf.is_file():
        rd = list(csv.DictReader(open(tf)))
        cols = list(rd[0].keys()) if rd else ["task_id", "exp", "priority", "type", "job_id", "stages", "arg"]
        with open(tf.with_suffix(".tmp"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows([r for r in rd if r["task_id"] in set(keep)])
        os.replace(tf.with_suffix(".tmp"), tf)
    print(f"SKL 회수: {len(back)}행을 normal 로 돌렸다 (SKL 에 남긴 것 {len(keep)} — 끝났거나 잡힌 것)")
    return 0


# ---------------------------------------------------------------- leftover rule
# Leftover rule: if any of the environment, config_run.yaml or the run scripts changed, job folders started before
# the change but not finished (neither .done_label nor .fail_*) are moved to $SCRATCH/jobs_stale/<job_id>_<date>/
# and restarted from an empty folder (not deleted). Resuming under the same settings (generation change,
# infrastructure retry) continues from the autodE checkpoint as is.
# "Changed" = the fingerprint of the files below, the repository commit and the venv package list differs from the
# previous generation (a missing fingerprint of the previous generation also counts as changed).
FP_FILES = ("config_run.yaml", "run_task.sh", "run_env.sh", "worker_pool.sh", "pack_job.sh", "stereo_check.py",
            "nurion/env.sh", "nurion/worker.pbs", "nurion/mpi_btl.txt", "nurion/mpi_status.txt")
STALE_EXEMPT = {"T02935": "FIX1 §2: 파일럿에서 도는 중 — 끝까지 두고 원 spec 대로 분류"}


def _repo_commit(cfg) -> str:
    g = Path(cfg["repo_root"]) / ".git"
    try:
        h = (g / "HEAD").read_text().strip()
        if h.startswith("ref:"):
            ref = h.split(None, 1)[1]
            f = g / ref
            if f.is_file():
                return f.read_text().strip()
            pk = g / "packed-refs"
            return next((l.split()[0] for l in pk.read_text().splitlines() if l.endswith(ref)), "?") if pk.is_file() else "?"
        return h
    except OSError:
        return "?"


def fingerprint(cfg) -> dict:
    parts = {}
    for f in FP_FILES:
        p = HERE / f
        parts[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else "없음"
    parts["repo_commit"] = _repo_commit(cfg)
    try:
        fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300).stdout
        parts["venv_pip_freeze"] = hashlib.sha256(fr.encode()).hexdigest()[:16]
    except Exception as e:
        parts["venv_pip_freeze"] = f"읽지 못함 ({type(e).__name__})"
    parts["python"] = sys.version.split()[0]
    sha = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
    return {"sha": sha, "parts": parts, "time": time.strftime("%F %T")}


def row_finished(jd: Path) -> bool:
    return (jd / ".done_label").is_file() or any(jd.glob(".fail_*"))


def cmd_stale(a, cfg, qdir: Path) -> int:
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    jobs, gd = scratch / "jobs", qdir / "gen" / str(a.gen)
    gd.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg)
    prev = None
    for g in sorted((int(p.name) for p in (qdir / "gen").iterdir() if p.name.isdigit() and int(p.name) < a.gen), reverse=True):
        f = qdir / "gen" / str(g) / "fingerprint.json"
        if f.is_file():
            prev = json.loads(f.read_text()); break
    if prev is not None and prev["sha"] == fp["sha"]:
        print(f"잔재 규칙: 설정·스크립트·환경이 지난 세대와 같다 (지문 {fp['sha']}) — 옮길 것 없음, 이어 간다")
        (gd / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False))
        return 0
    changed = [k for k in fp["parts"] if prev is None or prev["parts"].get(k) != fp["parts"][k]]
    alive = set(read_list(Path(a.alive))) if a.alive else set()
    held = {}
    cdir = qdir / "claims"
    if cdir.is_dir():
        for c in cdir.iterdir():
            if ".takeover." in c.name:
                continue
            own = (c / "owner").read_text().split()[0].split(".")[0] if (c / "owner").is_file() else ""
            if own in alive:
                held[c.name] = own
    tid_of = {}
    for tf in (HERE / "tasks.csv", HERE / "pilot_tasks.csv"):
        if tf.is_file():
            for t in csv.DictReader(open(tf)):
                tid_of.setdefault(t["job_id"], t["task_id"])
    moved, kept = [], []
    day = time.strftime("%Y%m%d")
    dest_root = scratch / "jobs_stale"
    if jobs.is_dir():
        for jd in sorted(p for p in jobs.iterdir() if p.is_dir()):
            job = jd.name; tid = tid_of.get(job, job)
            if row_finished(jd):
                continue
            if job in STALE_EXEMPT:
                kept.append(f"{job} ({STALE_EXEMPT[job]})"); continue
            if tid in held:
                kept.append(f"{job} (살아 있는 잡 {held[tid]} 이 쥐고 있다)"); continue
            dest_root.mkdir(parents=True, exist_ok=True)
            d = dest_root / f"{job}_{day}"
            if d.exists():
                d = dest_root / f"{job}_{day}T{time.strftime('%H%M%S')}"
            shutil.move(str(jd), str(d))
            for sub in ("parked", "pack_failed"):
                (qdir / sub / tid).unlink(missing_ok=True)
            att = qdir / "attempts" / tid
            if att.is_file():
                (qdir / "attempts_stale").mkdir(exist_ok=True)
                shutil.move(str(att), str(qdir / "attempts_stale" / f"{tid}_{day}"))
            moved.append((job, d.name))
    (qdir / "log").mkdir(exist_ok=True)
    with open(qdir / "log" / "stale.log", "a") as f:
        f.write(f"{time.strftime('%F %T')} gen={a.gen} 지문 {prev['sha'] if prev else '없음'} → {fp['sha']} "
                f"바뀐 것 {','.join(changed)} · 옮김 {len(moved)} · 남김 {len(kept)}\n")
        for job, d in moved:
            f.write(f"  {job} → jobs_stale/{d}\n")
    (gd / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False))
    print(f"잔재 규칙 (FIX1 §2): 지문 {prev['sha'] if prev else '(지난 세대 기록 없음)'} → {fp['sha']} · 바뀐 것: {', '.join(changed)}")
    print(f"  끝나지 않은 폴더 {len(moved)}개를 {dest_root}/ 로 옮겼다 (빈 폴더에서 다시 시작)"
          + (": " + " ".join(j for j, _ in moved[:20]) + (" …" if len(moved) > 20 else "") if moved else ""))
    for k in kept:
        print(f"  옮기지 않음: {k}")
    return 0


def cmd_adopt_pilot(a, cfg, qdir: Path) -> int:
    """Adopt finished trial rows (.done_label or .fail_*) as they are, without recomputing them.
    Writes done/<T> (workers do not claim it); if the row is not cleaned up yet, writes pack_failed/<T> so that cycle
    cleans it up and harvests it. The list is $Q/pilot_v1.list (pilot_v1 column of d1_status.csv; the basis for
    excluding these rows from the 10-row initial check)."""
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    pl = qdir / "pilot_v1.list"
    have = read_list(pl)
    for d in ("done", "pack_failed"):
        (qdir / d).mkdir(parents=True, exist_ok=True)
    new, waiting = [], []
    for t in csv.DictReader(open(HERE / "pilot_tasks.csv")):
        tid, job = t["task_id"], t["job_id"]
        if not job.startswith("T"):
            continue                                   # C… control rows are not rows of this dataset (see d0_recheck.py)
        jd = scratch / "jobs" / job
        if tid in have and ((qdir / "done" / tid).exists() or tid in harvested):
            continue
        if not row_finished(jd):
            waiting.append(job); continue
        if not (qdir / "done" / tid).exists() and tid not in harvested:
            (qdir / "done" / tid).write_text(f"pilot_v1 adopted {time.strftime('%F %T')} (FIX1 §2)\n")
            if not (jd / ".packed").is_file():
                (qdir / "pack_failed" / tid).write_text("pilot_v1: 정리 전 — cycle 이 정리한다\n")
        if tid not in have:
            with open(pl, "a") as f:
                f.write(tid + "\n")
        new.append(job)
    print(f"파일럿 채택 (FIX1 §2): 새로 {len(new)}건" + (f" ({' '.join(new)})" if new else "")
          + (f" · 아직 안 끝남 {' '.join(waiting)}" if waiting else ""))
    return 0


def lfs_quota(user: str) -> tuple[int, int, int, int] | None:
    try:
        out = subprocess.run(["lfs", "quota", "-u", user, "/scratch"], capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return None
    for l in out.splitlines():
        p = l.replace("*", "").replace("[", "").replace("]", "").split()
        if p and p[0] == "/scratch" and len(p) >= 8 and all(x.isdigit() for x in (p[1], p[3], p[5], p[7])):
            return int(p[5]), int(p[7]), int(p[1]), int(p[3])      # files, files_limit, kb, kb_limit
    return None


def cmd_plan(a, cfg, qdir: Path) -> int:
    run = cfg.get("run") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 16}]
    nc = int(run.get("nc", 4))
    growth = int(run.get("row_growth_files", 1300))
    frac = float(run.get("quota_files_frac", 0.85))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    rem = remaining(cfg, qdir, Path(a.tasks), ld)
    fill_h = float(run.get("fill_h") or 0)          # each job gets slots × fill_h h of predicted work (tasks pred_h)
    per = []
    for b in bands:
        ids = [t for t in rem if b["min"] <= int(man[t["job_id"]]["n_heavy"]) <= b["max"]]
        work = sum(float(t.get("pred_h") or 0) for t in ids)
        per.append({**b, "n": len(ids), "work": work})
    n_rem = sum(p["n"] for p in per)
    lost = len(rem) - n_rem
    if lost:
        print(f"⚠ 어느 크기 구간에도 들지 않는 반응 {lost}건 — config run.bands 를 확인할 것"); return 1
    q = None if a.files_used is None else (a.files_used, a.files_limit, 0, 1)
    q = q or lfs_quota(os.environ.get("USER", ""))
    if q is None:
        print("lfs quota 를 읽지 못했다 — 계획하지 않는다"); return 1
    f_used, f_lim = q[0], q[1]
    budget = int((f_lim * frac - f_used) // growth)       # reactions that can run at once within the file limit
    if budget >= n_rem:
        mode, M = "all", 10 ** 6                             # the cap does not bind (workers also skip the turn check)
        for p in per:
            p["workers"] = math.ceil(p["n"] / p["slots"]) if p["n"] else 0
            if fill_h > 0 and p["work"] > 0:                 # fill_h hours per slot (largest rows first)
                p["workers"] = min(p["workers"], max(1, math.ceil(p["work"] / (p["slots"] * fill_h))))
    else:
        mode, M = "limited", max(budget, 0)
        # split nodes across bands by their share of remaining reactions: each band's slot total = its share of M.
        for p in per:
            share = M * p["n"] / n_rem if n_rem else 0
            p["workers"] = min(math.ceil(p["n"] / p["slots"]), max(1 if p["n"] else 0, math.ceil(share / p["slots"])))
    total = sum(p["workers"] for p in per)
    room = MAX_QUEUED - a.other_jobs                         # my other jobs also count against the normal queue limit
    if total > room:
        print(f"⚠ 노드 {total}개 > normal 큐 한도 {MAX_QUEUED} − 내 다른 잡 {a.other_jobs} — 줄인다")
        scale = room / total
        for p in per:
            p["workers"] = max(1 if p["n"] else 0, int(p["workers"] * scale))
        total = sum(p["workers"] for p in per)
    gd = qdir / "gen" / str(a.gen); gd.mkdir(parents=True, exist_ok=True)
    with open(gd / "plan.tsv.tmp", "w") as f:
        f.write("size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n")
        for p in per:
            f.write(f"{p['min']}\t{p['max']}\t{p['slots']}\t{nc}\t{p['n']}\t{p['workers']}\n")
    os.replace(gd / "plan.tsv.tmp", gd / "plan.tsv")
    (qdir / "max_inflight").write_text(f"{M}\n")
    print(f"세대 {a.gen} 계획: 남은 반응 {n_rem:,}건 · 방식 {mode} "
          f"({'모두 한꺼번에' if mode == 'all' else f'파일 한도로 동시 {M:,}건'}) · 노드 {total}개"
          f"{f' (동시 실행 한도 {MAX_RUN} 넘는 {total - MAX_RUN}개는 큐에서 기다렸다 시작)' if total > MAX_RUN else ''}")
    print(f"  /scratch 파일 {f_used:,} / {f_lim:,} · 반응당 최대 증가 {growth:,}개로 셈"
          + (f" · 칸마다 예상 {fill_h:g}시간을 채움 (pred_h)" if fill_h > 0 else ""))
    for p in per:
        per_slot = p["work"] / (p["workers"] * p["slots"]) if p["workers"] else 0
        print(f"  무거운 원자 {p['min']:>2}–{p['max']:<3} 남은 {p['n']:>6,}건 · 노드 {p['workers']:>4} × 칸 {p['slots']} × {nc}코어"
              + (f" · 예상 {p['work']:>8,.0f} 칸시간 (칸당 {per_slot:.1f} h)" if p["work"] else ""))
    return 0


def cmd_sklplan(a, cfg, qdir: Path) -> int:
    """SKL pool plan (norm_skl): run.skl_pool.rows of the remaining reactions, most heavy atoms first → $Q/skl.list,
    $Q/skl/tasks.csv. Unfinished rows already on skl.list stay. The normal plan (remaining) excludes this list."""
    sp = (cfg.get("run") or {}).get("skl_pool") or {}
    fill_h = float((cfg.get("run") or {}).get("fill_h") or 0)
    speed = float(sp.get("speed", 5.5))
    want = int(a.rows or sp.get("rows", 150))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    rem = remaining(cfg, qdir, Path(a.tasks), ld, include_long=True)
    long_l = read_list(qdir / "long.list")
    rem = [t for t in rem if t["task_id"] not in long_l]
    keep = read_list(qdir / "skl.list") & {t["task_id"] for t in rem}
    nh = lambda t: int(man[t["job_id"]]["n_heavy"])
    pr = lambda t: float(t.get("pred_h") or 0)
    if fill_h > 0 and any(pr(t) for t in rem):         # capacity: jobs × slots × fill_h × speed (in KNL slot hours)
        cap = int(sp.get("jobs", 5)) * int(sp.get("slots", 5)) * fill_h * speed
        rest = sorted((t for t in rem if t["task_id"] not in keep), key=lambda t: -pr(t))
        chosen = [t for t in rem if t["task_id"] in keep]; acc = sum(pr(t) for t in chosen)
        for t in rest:
            if acc + pr(t) > cap:
                break
            chosen.append(t); acc += pr(t)
        chosen.sort(key=lambda t: -pr(t))
    else:
        rest = sorted((t for t in rem if t["task_id"] not in keep), key=lambda t: -nh(t))
        chosen = [t for t in rem if t["task_id"] in keep] + rest[:max(0, want - len(keep))]
        chosen.sort(key=lambda t: -nh(t))
    cset = {t["task_id"] for t in chosen}
    help_rows = sorted((t for t in rem if t["task_id"] not in cset), key=lambda t: -pr(t))   # SKL helps after own rows
    sdir = qdir / "skl"; sdir.mkdir(parents=True, exist_ok=True)
    fields = list(chosen[0].keys()) if chosen else ["task_id", "exp", "priority", "type", "job_id", "stages", "arg"]
    with open(sdir / "tasks.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(chosen + help_rows)
    os.replace(sdir / "tasks.csv.tmp", sdir / "tasks.csv")
    (qdir / "skl.list.tmp").write_text("".join(t["task_id"] + "\n" for t in chosen))
    os.replace(qdir / "skl.list.tmp", qdir / "skl.list")
    slots, jobs = int(sp.get("slots", 5)), int(sp.get("jobs", 5))
    need = min(jobs, math.ceil(len(chosen) / slots)) if chosen else 0
    (sdir / "plan.tsv").write_text(f"rows\tslots\tjobs\n{len(chosen)}\t{slots}\t{need}\n")
    hv = [nh(t) for t in chosen]
    print(f"SKL 풀 계획: 예약 {len(chosen)}행 (이어 받는 것 {len(keep)}) · 무거운 원자 {min(hv) if hv else '-'}–{max(hv) if hv else '-'} · "
          f"예상 {sum(pr(t) for t in chosen):,.0f} KNL 칸시간 (SKL 로 ÷{speed:g}) · 잡 {need}개 × {slots}칸 (norm_skl) · 끝내면 남은 행 {len(help_rows):,}건을 돕는다")
    return 0


CY_D = {"D", "Dp", "DppC", "DppT"}


def longplan_cyd(a, cfg, qdir: Path) -> int:
    """Long pool: carbonyl ylide D skeletons (highest risk of running longest) + parked + unfinished rows of the
    previous long list, as long jobs per size band (slots as in run.bands, for memory). Jobs per band =
    ⌈band prediction × risk / (slots × fill_h)⌉, total within the jobs limit.
    long/tasks.csv = reserved rows (largest first) followed by the remaining rows (SKL list excluded, largest first),
    so a long job that has finished its reserved rows harvests the rest."""
    run = cfg.get("run") or {}; lp = run.get("long_pool") or {}
    bands = run.get("bands") or [{"min": 0, "max": 999, "slots": 8}]
    nc = int(run.get("nc", 8)); jmax = int(lp.get("jobs", 30)) - int(a.alive_long or 0)
    fill = float(lp.get("fill_h", 100)); risk = float(lp.get("risk", 2.0))
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    allt = {t["task_id"]: t for t in csv.DictReader(open(a.tasks))}
    rem = remaining(cfg, qdir, Path(a.tasks), ld, include_long=True)
    skl = read_list(qdir / "skl.list")
    fin = set(LG.load_harvested(ld)) if ld.is_dir() else set()
    for d in ("done", "failed"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    parked = [t for t in (sorted(os.listdir(qdir / "parked")) if (qdir / "parked").is_dir() else []) if t in allt and t not in fin]
    keep = [t for t in sorted(read_list(qdir / "long.list")) if t in allt and t not in fin]
    cyd = [t["task_id"] for t in rem if man[t["job_id"]].get("dipole") == "carbonyl ylide" and man[t["job_id"]].get("skeleton") in CY_D]
    sel = [t for t in dict.fromkeys(keep + parked + cyd) if t not in skl]
    pr = lambda tid: float(allt[tid].get("pred_h") or 0)
    sel.sort(key=lambda tid: -pr(tid))
    sset = set(sel)
    fallback = sorted((t["task_id"] for t in rem if t["task_id"] not in sset and t["task_id"] not in skl), key=lambda tid: -pr(tid))
    per = []
    for bd in bands:
        ids = [tid for tid in sel if bd["min"] <= int(man[allt[tid]["job_id"]]["n_heavy"]) <= bd["max"]]
        work = sum(pr(t) for t in ids) * risk
        per.append({**bd, "n": len(ids), "work": work, "workers": (max(1, math.ceil(work / (bd["slots"] * fill))) if ids else 0)})
    tot = sum(p["workers"] for p in per)
    if tot > jmax > 0:                                   # scale down to the limit (at least 1 for a band with rows)
        sc = jmax / tot
        for p in per:
            p["workers"] = max(1 if p["n"] else 0, int(p["workers"] * sc))
        while sum(p["workers"] for p in per) > jmax:
            max(per, key=lambda p: p["workers"])["workers"] -= 1
    if jmax <= 0:
        for p in per:
            p["workers"] = 0
    ldir = qdir / "long"; ldir.mkdir(parents=True, exist_ok=True)
    fields = list(next(iter(allt.values())).keys())
    with open(ldir / "tasks.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); w.writeheader()
        for tid in sel + fallback:
            w.writerow(allt[tid])
    os.replace(ldir / "tasks.csv.tmp", ldir / "tasks.csv")
    (qdir / "long.list.tmp").write_text("".join(f"{t}\n" for t in sel)); os.replace(qdir / "long.list.tmp", qdir / "long.list")
    (ldir / "plan.tsv").write_text("size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n" + "".join(
        f"{p['min']}\t{p['max']}\t{p['slots']}\t{nc}\t{p['n']}\t{p['workers']}\n" for p in per))
    print(f"long 풀 계획 (카르보닐 일라이드 D 골격 {len(cyd)} · parked {len(parked)} · 예전 목록 {len(keep)}): 예약 {len(sel)}행 · "
          f"long 잡 {sum(p['workers'] for p in per)}개 (한도 {jmax}) · 예약분을 끝내면 남은 행 {len(fallback):,}건을 거둔다")
    for p in per:
        if p["n"]:
            print(f"  무거운 원자 {p['min']:>2}–{p['max']:<3} {p['n']:>5}행 · 예상 ×{risk:g} {p['work']:>7,.0f} 칸시간 · long 잡 {p['workers']:>2} × 칸 {p['slots']}")
    return 0


def cmd_longplan(a, cfg, qdir: Path) -> int:
    """Long pool plan: long list = (unfinished rows of the previous long list) + all parked + the largest molecules
    for the remaining slots. Writes $Q/long/tasks.csv, $Q/long.list (atomically) and $Q/long/plan.tsv (jobs to
    submit). Reactions held by live long jobs stay on the list."""
    lp = (cfg.get("run") or {}).get("long_pool") or {}
    if lp.get("select") == "cy_d" and a.prio is None:
        return longplan_cyd(a, cfg, qdir)
    jobs, slots = int(a.jobs or lp.get("jobs", 30)), int(a.slots or lp.get("slots", 8))
    alive_long = int(a.alive_long or 0)
    ld = LG.ledger_dir(cfg) if not a.ledger else Path(a.ledger)
    man = {r["job_id"]: r for r in csv.DictReader(open(a.manifest))}
    mp = max_priority(qdir)                      # held priorities 2-3: the long pool skips them too
    allt = [t for t in csv.DictReader(open(a.tasks)) if mp is None or int(t.get("priority") or 0) <= mp]
    by_id = {t["task_id"]: t for t in allt}
    harvested = LG.load_harvested(ld) if ld.is_dir() else {}
    fin = set(harvested)
    for d in ("done", "failed"):
        if (qdir / d).is_dir():
            fin |= set(os.listdir(qdir / d))
    keep = [t for t in sorted(read_list(qdir / "long.list")) if t in by_id and t not in fin]
    parked = sorted(set(os.listdir(qdir / "parked")) - fin) if (qdir / "parked").is_dir() else []
    cap = jobs * slots
    chosen = list(dict.fromkeys(keep + parked))
    if len(chosen) < cap and not a.parked_only:
        rest = [t for t in allt if t["task_id"] not in fin and t["task_id"] not in set(chosen)]
        if a.prio is not None:                   # fill only with the long-only priority (3) (topup)
            rest = [t for t in rest if int(t.get("priority") or 0) == a.prio]
        rest.sort(key=lambda t: (-int(man[t["job_id"]]["n_heavy"]), int(t["priority"]), t["task_id"]))
        chosen += [t["task_id"] for t in rest[:cap - len(chosen)]]
    ldir = qdir / "long"; ldir.mkdir(parents=True, exist_ok=True)
    fields = list(allt[0].keys())
    order = sorted(chosen, key=lambda t: (-int(man[by_id[t]["job_id"]]["n_heavy"]), int(by_id[t]["priority"]), t))
    with open(ldir / "tasks.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for t in order:
            w.writerow(by_id[t])
    os.replace(ldir / "tasks.csv.tmp", ldir / "tasks.csv")
    (qdir / "long.list.tmp").write_text("".join(f"{t}\n" for t in order))
    os.replace(qdir / "long.list.tmp", qdir / "long.list")
    held = set(x for x in os.listdir(qdir / "claims") if ".takeover." not in x) if (qdir / "claims").is_dir() else set()
    free = [t for t in order if t not in held]                  # rows already held by live long jobs are not counted
    want = min(jobs - alive_long, math.ceil(len(free) / slots)) if free else 0
    want = max(want, 0)
    (ldir / "plan.tsv").write_text(f"size_min\tsize_max\tslots\tnc\tn_tasks\tworkers\n0\t999\t{slots}\t"
                                   f"{int((cfg.get('run') or {}).get('nc', 8))}\t{len(free)}\t{want}\n")
    nh = [int(man[by_id[t]["job_id"]]["n_heavy"]) for t in order]
    print(f"long 풀: 목록 {len(order)}건 (parked {len(parked)} · 예전 목록 {len(keep)}) · 무거운 원자 "
          f"{min(nh) if nh else '-'}–{max(nh) if nh else '-'} · 아직 안 잡힌 {len(free)}건 → long 잡 {want}개 "
          f"(살아 있는 long 잡 {alive_long} · 한도 {jobs} · 칸 {slots})")
    return 0


def cmd_attempts(a, cfg, qdir: Path) -> int:
    for tid in a.task:
        att = parse_attempts(qdir / "attempts" / tid)
        job = tid
        tf = Path(a.tasks)
        if tf.is_file():
            job = next((t["job_id"] for t in csv.DictReader(open(tf)) if t["task_id"] == tid), tid)
        scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
        why = park_decision(att, progress_log(scratch / "jobs" / job))
        print(f"{tid}: 시도 {len(att)}번 · park 판정: {why or '아님'}")
        for x in att:
            dur = (x["end"] - x["start"]) / 3600 if x["end"] else None
            print(f"  gen {x['gen']} job {x['job']} 시작 {time.strftime('%m-%d %H:%M', time.localtime(x['start']))} "
                  f"{'끝 ' + time.strftime('%m-%d %H:%M', time.localtime(x['end'])) if x['end'] else '(열림)'} "
                  f"{f'{dur:.1f}h' if dur is not None else ''} {x['reason'] or ''} "
                  f"{'진전 없음' if x['end'] and no_progress(x) else ('끝난 계산 +' + str(x.get('progress')) if x.get('progress') else '')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("close", "plan", "longplan", "sklplan", "topplan", "sklreclaim", "longrelease", "orphanrelease", "attempts", "stale", "adopt-pilot"))
    ap.add_argument("task", nargs="*")
    ap.add_argument("--config", default=os.environ.get("D1P_CONFIG", str(HERE / "config_run.yaml")))
    ap.add_argument("--tasks", default=None, help="기본: config run.tasks_file (FIX1: tasks_m1.csv)")
    ap.add_argument("--manifest", default=str(HERE / "d1_manifest.csv"))
    ap.add_argument("--queue", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--alive", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--other-jobs", type=int, default=0, help="normal 큐에 있는 내 다른 잡 수 (max_queued 몫)")
    ap.add_argument("--jobs", type=int, default=None, help="longplan: long 잡 한도 (기본 config run.long_pool.jobs)")
    ap.add_argument("--slots", type=int, default=None, help="longplan: long 잡당 칸")
    ap.add_argument("--alive-long", type=int, default=0, help="longplan: 지금 살아 있는 long 잡 수")
    ap.add_argument("--parked-only", action="store_true", help="longplan: 큰 분자로 채우지 않고 parked 만")
    ap.add_argument("--rows", type=int, default=None, help="sklplan: SKL 풀에 예약할 행 수 (기본 config run.skl_pool.rows)")
    ap.add_argument("--prio", type=int, default=None, help="longplan: 이 우선순위만으로 채운다 (topup 의 우선순위 3)")
    ap.add_argument("--files-used", type=int, default=None, help="시험용: lfs 대신 이 값")
    ap.add_argument("--files-limit", type=int, default=None)
    a = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    qdir = Path(a.queue) if a.queue else scratch / "queue"
    if a.tasks is None:
        a.tasks = str(HERE / ((cfg.get("run") or {}).get("tasks_file") or "tasks.csv"))
    return {"close": cmd_close, "plan": cmd_plan, "longplan": cmd_longplan, "attempts": cmd_attempts,
            "stale": cmd_stale, "adopt-pilot": cmd_adopt_pilot, "sklplan": cmd_sklplan, "topplan": cmd_topplan,
            "sklreclaim": cmd_sklreclaim, "longrelease": cmd_longrelease, "orphanrelease": cmd_orphanrelease}[a.cmd](a, cfg, qdir)


if __name__ == "__main__":
    raise SystemExit(main())
