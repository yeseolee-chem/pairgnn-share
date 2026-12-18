#!/usr/bin/env python3
"""harvest.py -- bundle finished reactions into the outbox, record them in the ledger (home storage), and only
then delete the originals.

Called by the main_submit.sh cycle. Use it only when no worker is running (the cycle checks with qstat, and this
script also stops if any live worker heartbeat is found).

  python harvest.py --dry-run            # only show what would be harvested
  python harvest.py [--gen K] [--bundle-size 500]

Reactions harvested (all must hold)
  - $Q/done/<T> exists -- run_task rc=0: a label was produced, or the run ended with a scientific verdict (no TS etc.)
  - not yet in the ledger
  - the reaction folder exists and has been packed (.packed); no pack lock (.packlock), claim or pack_failed
Left in place: failed/ (infra or pipeline failures -- reviewed by hand), unfinished rows (cut off or not yet
started), parked, pack_failed

Order for one bundle (if interrupted anywhere, calling the script again resumes)
  1. write <outbox>/<bundle>.tar.partial, measuring size and md5 of every file
  2. re-read it and check that names, sizes and md5 all match with nothing missing -> <bundle>.tar (atomic rename)
  3. <bundle>.sha256 (sha256sum -c format), <bundle>.manifest.tsv, and the ledger's summary/<bundle>.small.tar
     (also re-read and checked)
  4. ledger: one line in bundles.tsv -> one line per reaction in harvested.tsv (fsync)
  5. only then delete the original reaction folder, reaction log and attempt record. Finally rewrite
     $Q/harvested.list
Recovery after an interruption: delete *.partial; delete bundles that are not in the ledger (the originals still
           exist); for reactions in the ledger whose originals remain, delete only the originals (the bundle was
           already verified)
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger as L  # noqa: E402

STALE_AGE_S = int(os.environ.get("STALE_AGE_S", 900))   # same value as the worker (reduced in tests)


class HashReader:
    """Compute the md5 while tarfile.addfile reads (the file is not read twice)."""

    def __init__(self, f):
        self.f = f; self.h = hashlib.md5(); self.n = 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.h.update(b); self.n += len(b)
        return b


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def row_items(jd: Path, job: str, task: str, qdir: Path, small: bool) -> list[tuple[Path, str]]:
    """(source path, name inside the bundle) pairs to bundle. small=True drops archive*.tgz, ts.tar and sp.tar
    (for the summary kept on home storage)."""
    items = [(jd, f"jobs/{job}")]
    for root, dirs, files in os.walk(jd):
        dirs.sort(); files.sort()
        r = Path(root)
        for d in dirs:
            items.append((r / d, f"jobs/{job}/{(r / d).relative_to(jd)}"))
        for fn in files:
            if small and (r != jd or (fn.startswith("archive") and fn.endswith(".tgz")) or fn in ("ts.tar", "sp.tar")):
                continue
            items.append((r / fn, f"jobs/{job}/{(r / fn).relative_to(jd)}"))
    for src, arc in ((qdir / "log" / f"{task}.log", f"logs/{task}.log"), (qdir / "attempts" / task, f"attempts/{task}")):
        if src.is_file():
            items.append((src, arc))
    if small:
        items = [(s, a) for s, a in items if not s.is_dir()]
    return items


def write_tar(path: Path, items: list[tuple[Path, str]]) -> dict[str, tuple]:
    """Write the bundle and return {name: (kind, size, md5 or link target)}."""
    rec: dict[str, tuple] = {}
    with open(path, "wb") as raw:
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for src, arc in items:
                ti = tf.gettarinfo(str(src), arcname=arc)
                if ti.isreg():
                    with open(src, "rb") as f:
                        hr = HashReader(f)
                        tf.addfile(ti, hr)
                    if hr.n != ti.size:
                        raise IOError(f"{src}: 읽는 동안 크기가 바뀌었다 ({ti.size} → {hr.n})")
                    rec[arc] = ("f", ti.size, hr.h.hexdigest())
                elif ti.issym():
                    tf.addfile(ti); rec[arc] = ("l", 0, ti.linkname)
                elif ti.isdir():
                    tf.addfile(ti); rec[arc] = ("d", 0, "")
                else:
                    raise IOError(f"{src}: 묶을 수 없는 종류")
        raw.flush(); os.fsync(raw.fileno())
    return rec


def verify_tar(path: Path, rec: dict[str, tuple]) -> list[str]:
    """Re-read the bundle from the start and compare every entry with rec. Returns a list of problems (empty =
    pass)."""
    seen: dict[str, tuple] = {}
    with tarfile.open(path) as tf:
        for m in tf:
            if m.isreg():
                h = hashlib.md5(); n = 0
                f = tf.extractfile(m)
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b); n += len(b)
                seen[m.name] = ("f", n, h.hexdigest())
            elif m.issym():
                seen[m.name] = ("l", 0, m.linkname)
            elif m.isdir():
                seen[m.name] = ("d", 0, "")
            else:
                seen[m.name] = ("?", 0, "")
    probs = []
    for k in sorted(set(rec) | set(seen)):
        if rec.get(k) != seen.get(k):
            probs.append(f"{k}: 기대 {rec.get(k)} · 묶음 {seen.get(k)}")
    return probs


def live_workers(qdir: Path) -> list[str]:
    """Normal-pool workers whose heartbeat (workers/<job>.alive) was updated within STALE_AGE_S. The long pool
    (long queue, 120 h) runs across generations -- its heartbeats do not block (only done rows without a claim are
    harvested, so they never overlap with long jobs)."""
    wd = qdir / "workers"
    if not wd.is_dir():
        return []
    now = time.time()
    out = []
    for p in wd.glob("*.alive"):
        if now - p.stat().st_mtime >= STALE_AGE_S:
            continue
        reg = wd / p.name[:-6]
        if reg.is_file() and "pool=long" in reg.read_text():
            continue
        out.append(p.name)
    return out


def row_summary(jd: Path, qstate: str) -> dict:
    import aggregate_run as ar
    cls, reason = ar.classify(jd, qstate)
    last = [st for st in ar.STAGES if (jd / f".done_{st}").is_file()]
    vp = ""
    if (jd / "verify.json").is_file():
        try:
            vp = "1" if json.loads((jd / "verify.json").read_text()).get("pass") else "0"
        except Exception:
            vp = "?"
    ns = ""
    if (jd / "stereo_result.json").is_file():
        try:
            ns = str(ar.n_stereocentres(json.loads((jd / "stereo_result.json").read_text())))
        except Exception:
            ns = ""
    return {"class": cls, "reason": reason, "last_stage": last[-1] if last else "",
            "retried": ";".join(st for st in ar.STAGES if (jd / f".retry1_{st}").is_file()),
            "stereo_seen": "1" if ((jd / ".done_stereo").is_file() or (jd / ".fail_stereo").is_file()) else "0",
            "n_stereo": ns, "verify_pass": vp}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get("D1P_CONFIG", str(HERE / "config_run.yaml")))
    ap.add_argument("--tasks", default=str(HERE / "tasks.csv"))
    ap.add_argument("--queue", default=None)
    ap.add_argument("--outbox", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--bundle-size", type=int, default=500)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    import csv, yaml
    cfg = yaml.safe_load(open(a.config))
    scratch = Path(os.environ.get("SCRATCH_OVERRIDE") or cfg["scratch"])
    qdir = Path(a.queue) if a.queue else scratch / "queue"
    outbox = Path(a.outbox) if a.outbox else Path((cfg.get("run") or {}).get("outbox_dir") or scratch / "outbox")
    ld = Path(a.ledger) if a.ledger else L.ledger_dir(cfg)
    jobs = scratch / "jobs"

    lw = live_workers(qdir)
    if lw:
        print(f"살아 있는 worker 하트비트가 있다 ({len(lw)}개: {' '.join(lw[:5])}) — 거두지 않는다"); return 2
    outbox.mkdir(parents=True, exist_ok=True); (ld / "summary").mkdir(parents=True, exist_ok=True)

    # ---- recovery after an interruption
    bundles = L.load_bundles(ld)
    for p in outbox.glob("*.partial"):
        print(f"  복구: 끊긴 조각 {p.name} 삭제"); p.unlink() if not a.dry_run else None
    for p in (ld / "summary").glob("*.partial"):
        print(f"  복구: 끊긴 요약 조각 {p.name} 삭제"); p.unlink() if not a.dry_run else None
    for p in outbox.glob("*.tar"):
        name = p.name[:-4]
        if name.endswith("_workerlogs"):
            continue
        if name not in bundles:
            print(f"  복구: 장부에 없는 묶음 {p.name} — 원본이 아직 있으므로 지우고 다시 묶는다")
            if not a.dry_run:
                for q in (p, outbox / f"{name}.sha256", outbox / f"{name}.manifest.tsv", ld / "summary" / f"{name}.small.tar"):
                    q.unlink(missing_ok=True)
    harvested = L.load_harvested(ld)
    left = [r for r in harvested.values() if (jobs / r["job_id"]).exists()]
    for r in left:
        print(f"  복구: {r['task_id']} 는 장부({r['bundle']})에 있는데 원본이 남았다 — 원본만 지운다")
        if not a.dry_run:
            shutil.rmtree(jobs / r["job_id"], ignore_errors=False)
            for q in (qdir / "log" / f"{r['task_id']}.log", qdir / "attempts" / r["task_id"]):
                q.unlink(missing_ok=True)

    # ---- reactions to harvest
    T = list(csv.DictReader(open(a.tasks)))
    done = set(os.listdir(qdir / "done")) if (qdir / "done").is_dir() else set()
    claims = set(x for x in os.listdir(qdir / "claims") if ".takeover." not in x) if (qdir / "claims").is_dir() else set()
    pfail = set(os.listdir(qdir / "pack_failed")) if (qdir / "pack_failed").is_dir() else set()
    take, skipped = [], {}
    for t in T:
        tid, job = t["task_id"], t["job_id"]
        if tid not in done or tid in harvested:
            continue
        jd = jobs / job
        why = None
        if not jd.is_dir():
            why = "done 표시는 있는데 반응 폴더가 없다"
        elif tid in claims:
            why = "claim 이 남아 있다"
        elif tid in pfail:
            why = "정리 실패(pack_failed)"
        elif (jd / ".packlock").exists():
            why = "정리 잠금이 남아 있다"
        elif not (jd / ".packed").is_file():
            why = "정리(.packed)가 안 됐다"
        if why:
            skipped.setdefault(why, []).append(tid); continue
        take.append((tid, job, jd))
    print(f"거둘 반응 {len(take)}건 · 묶음 {(len(take) + a.bundle_size - 1) // a.bundle_size}개 (묶음당 최대 {a.bundle_size})")
    for why, ids in skipped.items():
        print(f"  남김 — {why}: {len(ids)}건 ({' '.join(ids[:8])}{' …' if len(ids) > 8 else ''})")
    if a.dry_run or not take:
        if not a.dry_run:
            L.write_harvested_list(ld, qdir)
        return 0

    seq = len(bundles)
    total_rows = 0
    for i in range(0, len(take), a.bundle_size):
        chunk = take[i:i + a.bundle_size]
        seq += 1
        name = f"d1_{time.strftime('%Y%m%d')}_g{a.gen:02d}_{seq:03d}"
        t0 = time.time()
        summ = {tid: row_summary(jd, "done") for tid, job, jd in chunk}
        items = [it for tid, job, jd in chunk for it in row_items(jd, job, tid, qdir, small=False)]
        part = outbox / f"{name}.tar.partial"
        try:
            rec = write_tar(part, items)
            probs = verify_tar(part, rec)
        except Exception as e:                                # the originals are untouched
            part.unlink(missing_ok=True)
            print(f"  ✗ {name}: 묶는 중 오류 — 원본을 지우지 않고 멈춘다: {type(e).__name__}: {e}"); return 1
        if probs:
            print(f"  ✗ {name}: 다시 읽은 묶음이 원본과 다르다 — 원본을 지우지 않고 멈춘다")
            for p in probs[:10]:
                print("     ", p)
            part.unlink(missing_ok=True); return 1
        final = outbox / f"{name}.tar"
        os.replace(part, final)
        sha = sha256_file(final)
        (outbox / f"{name}.sha256").write_text(f"{sha}  {name}.tar\n")
        with open(outbox / f"{name}.manifest.tsv", "w") as f:
            f.write("task_id\tjob_id\tclass\treason\tn_files\tbytes\tarchive_md5\n")
            for tid, job, jd in chunk:
                mine = {k: v for k, v in rec.items() if k.startswith(f"jobs/{job}/") or k == f"jobs/{job}"}
                arc = rec.get(f"jobs/{job}/archive.tgz")
                f.write("\t".join([tid, job, summ[tid]["class"], L.clean(summ[tid]["reason"]),
                                   str(sum(1 for v in mine.values() if v[0] != "d")),
                                   str(sum(v[1] for v in mine.values())), arc[2] if arc else ""]) + "\n")
        # small result summary -> home storage (for the final aggregation). This is also re-read and checked.
        sitems = [it for tid, job, jd in chunk for it in row_items(jd, job, tid, qdir, small=True)]
        spart = ld / "summary" / f"{name}.small.tar.partial"
        try:
            srec = write_tar(spart, sitems)
            sprobs = verify_tar(spart, srec)
        except Exception as e:
            spart.unlink(missing_ok=True)
            print(f"  ✗ {name}: 요약 묶는 중 오류 — 원본을 지우지 않고 멈춘다: {type(e).__name__}: {e}"); return 1
        if sprobs:
            print(f"  ✗ {name}: 요약 묶음 확인 실패 — 원본을 지우지 않고 멈춘다: {sprobs[:3]}")
            spart.unlink(missing_ok=True); return 1
        sfinal = ld / "summary" / f"{name}.small.tar"
        os.replace(spart, sfinal)
        ssha = sha256_file(sfinal)
        nbytes = final.stat().st_size
        now = time.strftime("%F %T")
        L.append_tsv(ld / "bundles.tsv", L.BCOLS, [{"bundle": name, "n_rows": len(chunk), "bytes": nbytes,
                                                     "sha256": sha, "summary_sha256": ssha, "created_at": now,
                                                     "outbox": str(final)}])
        L.append_tsv(ld / "harvested.tsv", L.COLS, [dict(task_id=tid, job_id=job, bundle=name, harvested_at=now,
                                                         **summ[tid]) for tid, job, jd in chunk])
        # delete the originals only after they are recorded in the ledger
        for tid, job, jd in chunk:
            shutil.rmtree(jd)
            for q in (qdir / "log" / f"{tid}.log", qdir / "attempts" / tid):
                q.unlink(missing_ok=True)
        total_rows += len(chunk)
        cls = {}
        for s in summ.values():
            cls[s["class"]] = cls.get(s["class"], 0) + 1
        print(f"  ✓ {name}.tar  {len(chunk)}건 · {nbytes / 1e9:.2f} GB · 파일 {len(rec)}개 확인 · "
              f"{time.time() - t0:.0f}s · {' '.join(f'{k} {v}' for k, v in sorted(cls.items()))}")
    n = L.write_harvested_list(ld, qdir)
    print(f"거둔 반응 {total_rows}건 → {outbox}  (장부 {ld}, harvested.list {n}줄)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
