#!/usr/bin/env python3
"""preflight.py: checks before submitting the main run (or a canary). If any check FAILs, rc=1 and nothing is submitted.

  python preflight.py                     # main run
  python preflight.py --canary FILE       # canary (FILE = a subset of rows in the same format as tasks.csv)
  python preflight.py --d0check FILE      # recomputation of the earlier-dataset comparison (FILE = C0020 and C0105 of pilot_tasks.csv)

Run-configuration checks
  - the frozen blocks may differ from the original bundle only by sp_stage.eda_nprocs 8 (the one allowed line)
  - cores per reaction run.nc = cpus_per_task (worker and run_task do not run if they differ); run_env.sh exists
  - main run: task list = run.tasks_file (tasks_m1.csv, identical to make_tasks_m1.py --check), S0_REPORT.md is PASS,
    results/D0_RECHECK.json is pass (both must pass before the main run)
  - trial run: if the running trial row (T02935) is not in the task list, the trial job may keep running (no two jobs
    write the same folder)

Checks
  1. bundle checksums (sha256sums.txt): manifest, tasks and stereo_check exactly as received
  2. frozen blocks of config_run.yaml (ts_stage, sp_stage, gates, report, seed) equal to the original bundle
  3. executables and environment: env.sh, MPI_OK=1, mpi_btl.txt, worker.pbs, ORCA, xtb, venv Python packages
  4. repository: the pinned commit (REPO_COMMIT), Si in the 3 element tables, the 5 files the chain calls,
     the d1_autode_pilot link
  5. tasks: 11,596 rows, in priority order, every job_id in the manifest (for a canary, a subset)
  6. trial run: all 10 trial rows finished, or no trial job in qstat (otherwise two jobs write the same folder;
     no main run)
  7. scratch quota headroom (< 75%), no STOP or STOP_NOW file
  (other) worker.pbs -r n, the size bands cover every row, the ledger folder is writable
"""
from __future__ import annotations

import argparse, csv, hashlib, io, json, os, re, shutil, subprocess, sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "d1_run_bundle.tar.gz"     # Slurm cluster: $B/d1_run_bundle.tar.gz (PBS cluster: /path/to/scratch/d1_run_bundle.tar.gz)
REPO_COMMIT = "3d5284f"
FROZEN = ("ts_stage", "sp_stage", "gates", "report", "seed")
PILOT_D1 = ("T00019", "T00836", "T00879", "T01165", "T01206", "T01914", "T01916", "T02894", "T02935", "T10385")

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    results.append((name, bool(ok), detail))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pilot_jobs() -> list[str] | None:
    """Own qstat jobs submitted with pilot.pbs (qstat -f Submit_arguments/Output_Path/Job_Name); None if unreadable."""
    try:
        r = subprocess.run(["qstat", "-u", os.environ.get("USER", "")], capture_output=True, text=True, timeout=120)
    except Exception:
        return None
    ids = [l.split()[0] for l in r.stdout.splitlines() if l[:1].isdigit()]
    if r.returncode != 0 and not ids:
        b = subprocess.run(["qstat", "-B"], capture_output=True, text=True, timeout=120)
        if b.returncode != 0:
            return None
    out = []
    for i in ids:
        f = subprocess.run(["qstat", "-f", i], capture_output=True, text=True, timeout=120).stdout
        attrs, key = {}, None
        for line in f.replace("\n\t", "").splitlines():       # qstat -f wraps long values with "\n\t"
            if " = " in line and line.startswith("    ") and not line.startswith("\t"):
                key, val = line.strip().split(" = ", 1); attrs[key] = val
        job = " ".join(attrs.get(k, "") for k in ("Submit_arguments", "Job_Name", "Output_Path"))
        if "pilot.pbs" in job or "d1pilot" in job or "/nurion/pilot" in job:
            out.append(i.split(".")[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary", default=None)
    ap.add_argument("--d0check", default=None)
    ap.add_argument("--allow-pilot-running", action="store_true",
                    help="카나리아 전용: 카나리아 작업에 파일럿 행이 없을 때만 허용")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(HERE / "config_run.yaml"))

    # 1 ---------------------------------------------------------------- checksums
    bad = []
    for line in open(HERE / "sha256sums.txt"):
        want, name = line.split()
        if sha256(HERE / name) != want:
            bad.append(name)
    check("번들 체크섬 6개", not bad, ", ".join(bad) or "모두 일치")

    # 2 ---------------------------------------------------------------- frozen blocks
    try:
        with tarfile.open(BUNDLE) as t:
            orig = yaml.safe_load(t.extractfile("d1_run/config_run.yaml").read())
        orig = dict(orig, sp_stage=dict(orig["sp_stage"], eda_nprocs=8))     # the only line allowed to differ
        diff = [k for k in FROZEN if orig.get(k) != cfg.get(k)]
        check("config 고정 블록이 원본과 같음 (FIX1 §4 의 eda_nprocs 8 만 다름)", not diff,
              "다름: " + ", ".join(diff) if diff else ", ".join(FROZEN) + f" · eda_nprocs {cfg['sp_stage']['eda_nprocs']}")
    except Exception as e:
        check("config 고정 블록이 원본과 같음", False, f"원본을 못 읽음: {e}")
    nc = (cfg.get("run") or {}).get("nc")
    check("반응당 코어 run.nc = cpus_per_task (FIX1 §2)", nc == cfg.get("cpus_per_task"), f"nc={nc} cpus_per_task={cfg.get('cpus_per_task')}")
    check("run_env.sh (FIX1 §3: run_stage · run_sp 재정의)", (HERE / "run_env.sh").is_file()
          and all(f in (HERE / "run_env.sh").read_text() for f in ("run_stage()", "run_sp()", "attempts.tsv")))

    # 3 ---------------------------------------------------------------- executables, environment
    nur = HERE / "nurion"
    for f in ("worker_pool.sh", "pack_job.sh", "run_task.sh", "aggregate_run.py", "gates.py",
              "method_lines.py", "orca_parse.py", "stereo_check.py", "verify_job.py", "ledger.py",
              "harvest.py", "cycle_tools.py", "nurion/worker.pbs", "nurion/env.sh", "nurion/main_submit.sh"):
        check(f"파일 {f}", (HERE / f).is_file())
    for f in ("worker_pool.sh", "pack_job.sh", "run_task.sh", "nurion/worker.pbs", "nurion/main_submit.sh"):
        r = subprocess.run(["bash", "-n", str(HERE / f)], capture_output=True, text=True)
        check(f"bash 문법 {f}", r.returncode == 0, r.stderr.strip()[:120])
    wp = (HERE / "nurion" / "worker.pbs").read_text()
    check("worker.pbs: --no-requeue (노드 고장 때 같은 번호로 다시 돌지 않음; 누리온 #PBS -r n)", re.search(r"^#SBATCH --no-requeue\s*$", wp, re.M) is not None)
    run = cfg.get("run") or {}
    bands = run.get("bands") or []
    man_rows = list(csv.DictReader(open(HERE / "d1_manifest.csv")))
    hv = sorted({int(r["n_heavy"]) for r in man_rows})
    uncovered = [h for h in hv if not any(b["min"] <= h <= b["max"] for b in bands)]
    overlap = [h for h in hv if sum(b["min"] <= h <= b["max"] for b in bands) > 1]
    check("크기 구간(run.bands)이 모든 n_heavy 를 한 번씩 덮음", bands and not uncovered and not overlap,
          f"{[(b['min'], b['max'], b['slots']) for b in bands]} · 빠짐 {uncovered} · 겹침 {overlap}")
    ldir = Path(run.get("ledger_dir") or "/path/to/home/d1_ledger")
    try:
        ldir.mkdir(parents=True, exist_ok=True)
        t = ldir / f".write_test.{os.getpid()}"; t.write_text("x"); t.unlink()
        check("장부 폴더 쓰기 (UBAI $B/home01 — 누리온 /home01, 15일 삭제 대상 아님)", str(ldir).startswith(str(HERE.parent / "home01") + "/"), str(ldir))
    except Exception as e:
        check("장부 폴더 쓰기 (/home01, 15일 삭제 대상 아님)", False, f"{ldir}: {e}")
    st = (nur / "mpi_status.txt").read_text() if (nur / "mpi_status.txt").is_file() else ""
    check("MPI_OK=1", "MPI_OK=1" in st, st.strip())
    bt = (nur / "mpi_btl.txt").read_text() if (nur / "mpi_btl.txt").is_file() else ""
    check("mpi_btl.txt", "OMPI_MCA_btl=" in bt, bt.strip().replace("\n", " "))
    env = (nur / "env.sh").read_text()
    m = re.search(r"MPI_ROOT=(\S+)", env)
    check("env.sh 의 MPI_ROOT 가 config mpi_root 와 같음", bool(m) and m.group(1) == cfg.get("mpi_root"),
          f"env {m.group(1) if m else None} / config {cfg.get('mpi_root')}")
    check("mpirun 존재", bool(m) and Path(m.group(1), "bin", "mpirun").is_file())
    check("ORCA", Path(cfg["orca_bin"]).is_file(), cfg["orca_bin"])
    check("xtb", Path(cfg["xtb_bin"]).is_file(), cfg["xtb_bin"])
    try:
        import autode, rdkit, networkx, numpy, scipy  # noqa: F401
        check("파이썬 패키지", autode.__version__ == "1.4.5", f"autodE {autode.__version__}")
    except Exception as e:
        check("파이썬 패키지", False, str(e))
    try:
        import matplotlib, PIL, loky  # noqa: F401
        check("autodE 의존 패키지 (matplotlib · pillow · loky)", True)
    except Exception as e:
        check("autodE 의존 패키지 (matplotlib · pillow · loky)", False, str(e))

    # 4 ---------------------------------------------------------------- repository
    repo = Path(cfg["repo_root"])
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0:
        check(f"저장소 commit {REPO_COMMIT}", head.stdout.strip().startswith(REPO_COMMIT), head.stdout.strip())
    else:
        # compute or login nodes may have no git -> read .git/HEAD and packed refs directly
        h = (repo / ".git" / "HEAD").read_text().strip()
        ref = h[5:] if h.startswith("ref: ") else None
        sha = (repo / ".git" / ref).read_text().strip() if ref and (repo / ".git" / ref).is_file() else h
        if ref and not re.fullmatch(r"[0-9a-f]{40}", sha):
            pk = (repo / ".git" / "packed-refs")
            sha = next((l.split()[0] for l in pk.read_text().splitlines() if l.endswith(ref)), "") if pk.is_file() else ""
        check(f"저장소 commit {REPO_COMMIT}", sha.startswith(REPO_COMMIT), sha[:12] or h)
    for f in ("analysis/espley_xtb_repro/fragmenter.py", "analysis/b3lyp_full/build_strategy/graph/fragmenter.py",
              "label_true/scripts/_common.py"):
        p = repo / f
        check(f"Si 표 {f.split('/')[-1]} ({f.split('/')[1]})", p.is_file() and '"Si"' in p.read_text())
    pilot = repo / "D1_build" / "d1_autode_pilot"
    for f in ("pilot_env.sh", "run_ts.py", "make_reference.py", "build_sp_inputs.py", "assemble.py"):
        check(f"저장소 {f}", (pilot / f).is_file())
    link = HERE.parent / "d1_autode_pilot"
    check("d1_autode_pilot 링크 (stereo_check 용)", link.resolve() == pilot.resolve(), str(link))

    # 5 ---------------------------------------------------------------- tasks
    man = {r["job_id"]: r for r in csv.DictReader(open(HERE / "d1_manifest.csv"))}
    main_tasks = HERE / ((cfg.get("run") or {}).get("tasks_file") or "tasks.csv")
    tasks_f = Path(a.canary) if a.canary else Path(a.d0check) if a.d0check else main_tasks
    T = list(csv.DictReader(open(tasks_f)))
    allT = {t["task_id"]: t for t in csv.DictReader(open(HERE / "tasks.csv"))}
    if a.canary:
        check("카나리아 작업이 tasks.csv 의 부분집합", all(t["task_id"] in allT and t == allT[t["task_id"]] for t in T),
              f"{len(T)} 건")
    elif a.d0check:
        pt = {t["task_id"]: t for t in csv.DictReader(open(HERE / "pilot_tasks.csv"))}
        check("D0 대조 작업 = 파일럿의 C0020 · C0105", sorted(t["task_id"] for t in T) == ["C0020", "C0105"]
              and all(t == pt.get(t["task_id"]) for t in T), f"{[t['task_id'] for t in T]}")
        man = {r["job_id"]: r for r in csv.DictReader(open(HERE / "pilot_manifest.csv"))}
        scr = Path(cfg["scratch"])
        check("D0 대조: 1코어 결과가 jobs_pilot_v1/ 에 있고 jobs/ 는 비어 있음 (FIX1 §4.2)",
              all((scr / "jobs_pilot_v1" / j / "label.json").is_file() for j in ("C0020", "C0105"))
              and not any((scr / "jobs" / j / ".done_label").is_file() for j in ("C0020", "C0105")))
    else:
        pr = [int(t["priority"]) for t in T]
        if main_tasks.name == "tasks.csv":
            check("tasks 11,596행 · 우선순위 순", len(T) == 11596 and pr == sorted(pr), f"{len(T)} 행")
        elif main_tasks.name == "tasks_all.csv":   # all 11,596 rows in one go
            r = subprocess.run([sys.executable, str(HERE / "make_tasks_all.py"), "--check", "--out", str(main_tasks)],
                               capture_output=True, text=True)
            check("tasks_all.csv: tasks.csv − T02935 · pred_h 큰 것부터 (make_tasks_all.py --check)", r.returncode == 0,
                  r.stdout.strip())
            check("보류 규칙 꺼짐 (tasks.csv 의 우선순위 = 부착 단계)", (cfg.get("run") or {}).get("hold_rule") is False)
        else:   # tasks_m1.csv
            r = subprocess.run([sys.executable, str(HERE / "make_tasks_m1.py"), "--check", "--out", str(main_tasks)],
                               capture_output=True, text=True)
            check(f"{main_tasks.name}: 1단계 · 우선순위 0–3 (make_tasks_m1.py --check)", r.returncode == 0 and pr == sorted(pr),
                  r.stdout.strip().replace("\n", " · "))
        s0 = HERE / "S0_REPORT.md"
        s0_last = s0.read_text().strip().splitlines()[-1] if s0.is_file() and s0.read_text().strip() else ""
        check("S0 PASS (FIX1 §6, S0_REPORT.md)", s0_last.startswith("## S0 PASS"), s0_last or "S0_REPORT.md 없음 — qsub nurion/s0.pbs")
        d0r = HERE / "results" / "D0_RECHECK.json"
        try:
            d0ok = json.loads(d0r.read_text()).get("pass") is True
        except Exception:
            d0ok = False
        check("D0 대조 재계산 PASS (FIX1 §4.2, results/D0_RECHECK.json)", d0ok,
              "pass" if d0ok else ("FAIL" if d0r.is_file() else "없음 — main_submit.sh d0check → d0_recheck.py"))
    check("tasks 의 job_id 가 매니페스트에 있음", all(t["job_id"] in man for t in T))
    check("tasks 사슬 단계", all(t["stages"] == "ts;stereo;ref;inputs;sp;label" for t in T))

    # 6 ---------------------------------------------------------------- trial run
    jobs = Path(cfg["scratch"]) / "jobs"
    sys.path.insert(0, str(HERE))
    import ledger as LG
    try:
        harvested = {r["job_id"] for r in LG.load_harvested(LG.ledger_dir(cfg)).values()}
    except Exception as e:
        harvested = set(); check("장부 읽기", False, f"{LG.ledger_dir(cfg)}: {e}")
    def finished(j):
        # a harvested row (in the ledger) has its folder moved to the outbox; count it as finished
        if j in harvested:
            return True
        d = jobs / j
        return (d / ".done_label").is_file() or any(d.glob(".fail_*"))
    open_p = [j for j in PILOT_D1 if not finished(j)]
    touch = {t["job_id"] for t in T} & set(open_p)
    if (a.canary or a.d0check) and a.allow_pilot_running:
        check("작업 목록에 진행 중인 파일럿 행이 없음", not touch, ", ".join(sorted(touch)) or f"(파일럿 진행 중 {len(open_p)}건은 건드리지 않음)")
    elif not a.canary and not a.d0check and open_p and not touch:
        # the running trial row (T02935) is not in tasks_m1.csv -> even with the trial job running, no folder is shared
        check("작업 목록에 진행 중인 파일럿 행이 없음 (FIX1: 파일럿 잡이 끝까지 돈다)", True,
              f"진행 중 {', '.join(open_p)} 는 {tasks_f.name} 에 없다")
    elif not open_p:
        check("파일럿 D1 10행이 모두 끝남", True, "모두 끝남")
    else:
        # Unfinished trial rows exist. The only thing to prevent is 'the trial job still writing those folders':
        # if no trial job (submitted with pilot.pbs) is in qstat, the main run takes those rows over (autodE skips
        # finished calculations).
        pj = pilot_jobs()
        if pj is None:
            check("파일럿 잡이 돌고 있지 않음 (안 끝난 파일럿 행은 본실험이 이어 받음)", False,
                  "qstat 을 읽지 못했다 — 파일럿 잡이 도는지 알 수 없다")
        else:
            check("파일럿 잡이 돌고 있지 않음 (안 끝난 파일럿 행은 본실험이 이어 받음)", not pj,
                  (f"파일럿 잡 {' '.join(pj)} 가 아직 {', '.join(open_p)} 를 쓰고 있다 — 끝나거나 qdel 한 뒤에 cycle"
                   if pj else f"안 끝난 {', '.join(open_p)} 는 본실험이 이어 받는다"))

    # 7 ---------------------------------------------------------------- quota, STOP
    q = Path(cfg["scratch"]) / "queue"
    check("STOP 파일 없음", not (q / "STOP").exists(), (q / "STOP").read_text()[:100] if (q / "STOP").exists() else "")
    check("STOP_NOW 파일 없음", not (q / "STOP_NOW").exists())
    try:
        out = subprocess.run(["lfs", "quota", "-u", os.environ.get("USER", ""), "/scratch"],
                             capture_output=True, text=True, timeout=120).stdout
        nums = [l for l in out.splitlines() if l.strip().startswith("/scratch")]
        f = nums[0].replace("*", "").split()
        files, flim = int(f[5]), int(f[7])
        # Trees of cut reactions remain between generations. The cycle plan sets the number of concurrent
        # reactions from the remaining headroom.
        check("/scratch 파일 수 여유 (< 75%)", files < 0.75 * flim, f"{files:,} / {flim:,}")
    except Exception as e:
        check("/scratch 파일 수 여유 (< 75%)", False, f"lfs quota 실패: {e}")

    # ---------------------------------------------------------------- results
    w = max(len(n) for n, _, _ in results)
    nfail = 0
    for n, ok, d in results:
        nfail += not ok
        print(f"  [{'OK' if ok else 'FAIL'}] {n:<{w}}  {d}")
    print(f"\n점검 {len(results)}항목, 실패 {nfail}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
