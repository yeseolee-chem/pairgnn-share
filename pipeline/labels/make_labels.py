#!/usr/bin/env python3
"""Stage labels: raw DFT data of the dataset -> $PAIRGNN_WORK/labels/labels_d1.json (9,496 rows).

Runs the label export of the DFT run, vendor/aggregate_run.py --final (the vendored code, comments aside as it ran),
once over
  - the ledger of the first (PBS) cluster (bundles.tsv, harvested.tsv, summary/*.small.tar; 10,728 rows, 9,438 ok),
    extracted from $PAIRGNN_RAW/dft_ledger.tar.gz, or --ledger ARCHIVE|DIR (a folder is read in place);
  - the 58 rows that finished on the second (Slurm) cluster afterwards (second_cluster_rows.txt), from the bundle
    $PAIRGNN_RAW/dft_second_cluster_*.tar (+ .sha256, .manifest.tsv), or --restore TAR, or the fallback
    --second-cluster-jobs DIR. Their top-level job files are copied to WORK/labels/scratch/jobs/<T>/, where --final
    reads unharvested rows.

Writes to WORK/labels/: labels_d1.json, d1_status.csv, geometries/, RUN_REPORT.md, RETRIES.md (from aggregate_run.py);
config_labels.yaml, aggregate_run.log, second_cluster_jobs.txt, ledger/, scratch/jobs/; and, last, make_labels.json, the
stage record (inputs, counts, outputs_sha256) that stage references checks.

Gates: vendored files = the pinned files (git blob ids); ledger 23 bundles / 10,728 rows / 9,438 ok; second-cluster
bundle = its .sha256, manifest and copied ids = second_cluster_rows.txt, none in the ledger. After the export: rc 0,
the sibling comparison ran, 9,496 unique rows including the 58. If an output gate fails, labels_d1.json and
d1_status.csv become *.rejected. Unchanged inputs are not extracted again; the export is skipped when make_labels.json
matches inputs and outputs.

  python pipeline/labels/make_labels.py [--ledger ARCHIVE|DIR] [--restore TAR | --second-cluster-jobs DIR] [--force]

Exit code 0 = done or up to date, 1 = an input or output gate failed (message on stderr), 2 = bad arguments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths as P  # noqa: E402  (pipeline/paths.py)

EXPORT = HERE / "vendor"                       # vendored label-export code (comments aside, as it ran)
VENDOR_REPO_ROOT = EXPORT / "repo_root"        # stands in for the EDA-ASM checkout the export ran with
SECOND_CLUSTER_FILE = HERE / "second_cluster_rows.txt"
LEDGER_TAR = "dft_ledger.tar.gz"
LEDGER_TAR_SHA256 = "7aea99439ea5caca0bcb19a0b9187457ec9ff48eff4cbdf109bc01b4ccb98f2b"
LEDGER_FILELIST = "dft_ledger.filelist.tsv"
LEDGER_TSV_SHA256 = {                          # the two ledger tables inside LEDGER_TAR
    "bundles.tsv": "9f578afe656fee5d1c33c50753123a1c5260d5ecbe4dcab7cd4fe2abf3d7e2f6",
    "harvested.tsv": "2b7021c9713d58505f4f02286ce5c7b5126a1d1b58135e764f1727654b7e5456",
}
LEDGER_PREFIX = "home01/d1_ledger/"
RESTORE_GLOB = "dft_second_cluster_*.tar"
BIG = ("ts.tar", "sp.tar")                     # left out with archive*.tgz, as in the ledger summaries
SIBLING_FAIL = "§10.3 형제 비교 실패"          # printed when the sibling comparison fails; the export carries on
SIBLING_RE = re.compile(r"형제 비교 (\d+)쌍 · 같은 TS\(flag_duplicate_sibling\) (\d+)쌍")   # RUN_REPORT.md line
EXPECT = {"bundles": 23, "harvested": 10728, "harvested_ok": 9438, "restored": 58, "labels": 9496}
OUTPUTS = ("labels_d1.json", "d1_status.csv")  # what the later stages read

# git blob ids (`git hash-object`) of the vendored files: the code of the DFT run with its comments in English
VENDORED = {
    "aggregate_run.py": "e8735caf013020b4453b8c4d1b911a1b31f38426",     # from the stage-1 run tree
    "ledger.py": "fe4172e0efc6c757ba1c6012df64f01afb55bff6",
    "fix1_checks.py": "e5f7d6da21b2a343257243dbc67cfa194e4396d9",
    "orca_parse.py": "328db05e6fc983ded1aec1c6351b0d51c83d142d",
    "verify_job.py": "086c28b2960181d76341297fa4b08a3f348370b3",
    "gates.py": "b230a106dc08cc89ffd1bb7eb851a2bc029caad7",
    "method_lines.py": "d6f3717490375e2a30ffc47b0136324f6c181c44",
    "d1_manifest.csv": "23a4c11b9d82ce0c0f7d4b85e9922847a1f7d1db",      # from the source tree
    "RETRIES.md": "257cca8803f7afd3f8ac508b1d18942b89c7c210",           # retry log of the DFT run
    "repo_root/D1_build/validation/analysis/rmsd.py": "0f9363b591c4cef0c4ba9298532fdfd6417bb8b1",       # from the source tree
    "repo_root/analysis/espley_xtb_repro/fragmenter.py": "cd8f1585bad15a1df7c268f8bb4d241273016eb8",   # source tree + Si radius
}

_SAFE = re.compile(r"^[A-Za-z0-9_.@+-]+$")
_JOB = re.compile(r"^T\d{5}$")


# ---------------------------------------------------------------- small helpers
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_id(p: Path) -> str:
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _base(name: str) -> str:
    for suf in (".tar.gz", ".tgz", ".tar"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def sidecar(arch: Path, suffix: str) -> Path:
    """dft_second_cluster_<date>.tar, ".sha256" -> dft_second_cluster_<date>.sha256"""
    return arch.with_name(_base(arch.name) + suffix)


def sidecar_sha(arch: Path) -> str | None:
    """sha256 from <base>.sha256 (sha256sum format), or None if there is none."""
    side = sidecar(arch, ".sha256")
    if not side.is_file():
        return None
    rows = [ln.split() for ln in side.read_text().splitlines() if ln.strip()]
    for r in rows:
        if len(r) >= 2 and Path(r[1].lstrip("*")).name == arch.name:
            return r[0].lower()
    return rows[0][0].lower() if len(rows) == 1 and rows[0] else None


def member_parts(name: str) -> list[str]:
    """Tar member name -> path parts ('./' prefix dropped; an absolute name keeps a leading '' part)."""
    return (name[2:] if name.startswith("./") else name).split("/")


def safe(parts: list[str]) -> bool:
    """No '', '.', '..' and no odd characters: safe to turn into a path under our own folder."""
    return all(p not in ("", ".", "..") and _SAFE.match(p) for p in parts)


def big(fn: str) -> bool:
    return fn in BIG or (fn.startswith("archive") and fn.endswith(".tgz"))


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def warn(msg: str) -> None:
    print(f"WARN  {msg}", flush=True)


def vendored_ledger_module():
    sys.path.insert(0, str(EXPORT))
    import ledger as LG  # noqa: E402  vendor/ledger.py
    return LG


def load_second_cluster_rows() -> list[str]:
    ids = SECOND_CLUSTER_FILE.read_text().split()
    bad = [j for j in ids if not _JOB.match(j)]
    if bad or len(ids) != len(set(ids)) or len(ids) != EXPECT["restored"]:
        raise SystemExit(f"{SECOND_CLUSTER_FILE}: expected {EXPECT['restored']} distinct job ids, got {len(ids)} "
                         f"({len(set(ids))} distinct, malformed {bad[:5]})")
    return sorted(ids)


# ---------------------------------------------------------------- inputs
def check_vendored() -> dict[str, str]:
    got, bad = {}, []
    for rel, want in VENDORED.items():
        p = EXPORT / rel
        if not p.is_file():
            bad.append(f"{rel}: missing (vendored under vendor/)")
            continue
        got[rel] = git_blob_id(p)
        if got[rel] != want:
            bad.append(f"{rel}: git blob {got[rel]} != pinned {want}")
    if bad:
        raise SystemExit("vendored label-export code differs from the pinned files:\n  " + "\n  ".join(bad))
    print(f"vendored code: {len(got)} files = pinned files (git blob ids)")
    return got


def _ledger_from_archive(arch: Path, wdir: Path) -> tuple[Path, str]:
    if not arch.is_file():
        raise SystemExit(f"ledger archive not found: {arch} (pass --ledger ARCHIVE|DIR)")
    sha = sha256_file(arch)
    want = sidecar_sha(arch)
    if want is not None and want != sha:
        raise SystemExit(f"{arch}: sha256 {sha} != its .sha256 {want}")
    if arch.name == LEDGER_TAR and sha != LEDGER_TAR_SHA256:
        raise SystemExit(f"{arch}: sha256 {sha} != the pinned {LEDGER_TAR_SHA256}")
    dest = wdir / "ledger"
    marker = dest / ".from_archive.json"
    if marker.is_file():
        try:
            if json.loads(marker.read_text()).get("sha256") == sha:
                print(f"ledger: already extracted from {arch.name} -> {dest}")
                return dest, sha
        except ValueError:
            pass
    part = wdir / "ledger.partial"
    for d in (part, dest):                       # an earlier extraction of ours
        if d.exists():
            shutil.rmtree(d)
    (part / "summary").mkdir(parents=True)
    n = 0
    with tarfile.open(arch, "r:*") as tf:
        for m in tf:
            if not m.isreg():
                continue
            name = "/".join(member_parts(m.name))
            if not name.startswith(LEDGER_PREFIX):
                continue
            rel = name[len(LEDGER_PREFIX):]
            if safe(rel.split("/")) and (rel in ("bundles.tsv", "harvested.tsv") or (
                    rel.startswith("summary/") and rel.count("/") == 1 and rel.endswith(".small.tar"))):
                src = tf.extractfile(m)
                with open(part / rel, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    if n == 0:
        raise SystemExit(f"{arch}: no {LEDGER_PREFIX}{{bundles.tsv,harvested.tsv,summary/*.small.tar}} members")
    (part / ".from_archive.json").write_text(json.dumps({"archive": str(arch), "sha256": sha, "files": n}) + "\n")
    os.replace(part, dest)
    print(f"ledger: extracted {n} files from {arch} -> {dest}")
    return dest, sha


def _ledger_vs_outbox(tsv_sha: dict[str, str], sums: dict[str, str]) -> list[str]:
    """Differences from the outbox ledger: pinned sha256 of the two tables, and of the summary tars when
    $PAIRGNN_RAW/dft_ledger.filelist.tsv lists them."""
    diffs = [f"{n}: sha256 {tsv_sha.get(n)} != outbox {w}" for n, w in LEDGER_TSV_SHA256.items() if tsv_sha.get(n) != w]
    fl = P.RAW / LEDGER_FILELIST if P.RAW is not None else None
    listed: dict[str, str] = {}
    if fl is not None and fl.is_file():
        pre = LEDGER_PREFIX + "summary/"
        with open(fl, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                p = r.get("path") or ""
                if r.get("type") == "f" and p.startswith(pre) and p.endswith(".small.tar"):
                    listed[p[len(pre):-len(".small.tar")]] = (r.get("sha256") or "").lower()
    if not listed:
        print(f"note: no summary entries in {fl} - the summary tars are checked against bundles.tsv only")
        return diffs
    for b in sorted(set(listed) | set(sums)):
        if listed.get(b) != sums.get(b):
            diffs.append(f"summary/{b}.small.tar: sha256 {sums.get(b)} != outbox file list {listed.get(b)}")
    return diffs


def prepare_ledger(src: str | None, wdir: Path) -> tuple[Path, dict, set[str]]:
    if src and Path(src).is_dir():
        ld, arch_sha = Path(src).resolve(), None
        warn(f"ledger: reading the folder {ld} in place instead of {LEDGER_TAR}")
    else:
        ld, arch_sha = _ledger_from_archive(Path(src) if src else P.raw() / LEDGER_TAR, wdir)
    LG = vendored_ledger_module()
    bundles, harvested = LG.load_bundles(ld), LG.load_harvested(ld)
    if not bundles or not harvested:
        raise SystemExit(f"{ld}: bundles.tsv / harvested.tsv missing or empty")
    problems, sums = [], {}
    for b, r in sorted(bundles.items()):
        p = ld / "summary" / f"{b}.small.tar"
        if not p.is_file():
            problems.append(f"summary/{b}.small.tar missing")
            continue
        sums[b] = sha256_file(p)
        if sums[b] != r["summary_sha256"]:
            problems.append(f"summary/{b}.small.tar sha256 {sums[b]} != bundles.tsv {r['summary_sha256']}")
    extra = sorted(p.name for p in (ld / "summary").glob("*.small.tar") if p.name[: -len(".small.tar")] not in bundles)
    if extra:   # ledger.summary_files() would read them too
        problems.append(f"summary/ has tars that bundles.tsv does not list: {extra}")
    if problems:
        raise SystemExit("ledger is not intact:\n  " + "\n  ".join(problems))
    per_b = Counter(r["bundle"] for r in harvested.values())
    for b, r in bundles.items():
        if str(per_b.get(b, 0)) != str(r["n_rows"]):
            print(f"note: bundle {b}: harvested.tsv has {per_b.get(b, 0)} rows, bundles.tsv n_rows {r['n_rows']}")
    tsv_sha = {n: sha256_file(ld / n) for n in ("bundles.tsv", "harvested.tsv")}
    diffs = _ledger_vs_outbox(tsv_sha, sums)
    for d in diffs:
        warn(f"ledger differs from the outbox ledger: {d}")
    info = {"source": str(src) if src else str(P.raw() / LEDGER_TAR), "kind": "folder" if arch_sha is None else "archive",
            "archive_sha256": arch_sha, "bundles": len(bundles), "harvested": len(harvested),
            "harvested_ok": sum(r["class"] == "ok" for r in harvested.values()),
            "classes": dict(Counter(r["class"] for r in harvested.values())),
            "bundles_tsv_sha256": tsv_sha["bundles.tsv"], "harvested_tsv_sha256": tsv_sha["harvested.tsv"],
            "vs_outbox": diffs or "identical", "summary_sha256": sums}
    print(f"ledger: {info['bundles']} bundles, {info['harvested']} harvested rows, {info['harvested_ok']} ok "
          f"(expected {EXPECT['bundles']} / {EXPECT['harvested']} / {EXPECT['harvested_ok']}); summary tars match "
          f"bundles.tsv; vs the outbox ledger: {'identical' if not diffs else f'{len(diffs)} differences (WARN above)'}")
    bad = [f"{k} {info[k]} != {EXPECT[k]}" for k in ("bundles", "harvested", "harvested_ok") if info[k] != EXPECT[k]]
    if bad:
        raise SystemExit(f"{ld} is not the ledger of the DFT run: " + "; ".join(bad))
    return ld, info, {r["job_id"] for r in harvested.values()}


def _restore_manifest(arch: Path) -> dict[str, dict]:
    """<base>.manifest.tsv (task_id job_id class reason n_files bytes archive_md5) by job_id; required."""
    p = sidecar(arch, ".manifest.tsv")
    if not p.is_file():
        raise SystemExit(f"no {p.name} next to {arch}: the row set of the second-cluster bundle cannot be checked")
    with open(p, newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        rows = list(rd)
        if "job_id" not in (rd.fieldnames or []):
            raise SystemExit(f"{p}: no job_id column")
    man = {r["job_id"]: r for r in rows}
    if len(man) != len(rows):
        raise SystemExit(f"{p}: {len(rows) - len(man)} duplicate job_ids")
    return man


def _extract_tar(arch: Path, part: Path, full: bool) -> tuple[set[str], dict, Counter]:
    """Top-level files of jobs/<T>/ (all files with `full`) -> part/<T>/. Returns ids, per-job (n_files, bytes) over
    every non-folder member of jobs/<T>/ (the manifest's n_files / bytes), and what was left out."""
    ids, skipped, stats = set(), Counter(), defaultdict(lambda: [0, 0])
    with tarfile.open(arch, "r:*") as tf:
        for m in tf:
            parts = member_parts(m.name)
            if len(parts) < 3 or parts[0] != "jobs":
                continue                         # jobs/, jobs/<T> folders, logs/<T>.log
            jid, fn = parts[1], parts[2]
            if not m.isdir():
                stats[jid][0] += 1
                if m.isreg():
                    stats[jid][1] += m.size
            if not m.isreg():
                if len(parts) == 3 and not m.isdir():
                    skipped["top-level non-regular file"] += 1
                continue
            if not safe(parts):
                skipped["odd file name"] += 1
                if len(parts) == 3:
                    print(f"note: {arch.name}: left out the top-level member {m.name!r} (odd name)")
                continue
            if len(parts) == 3:
                if not full and big(fn):
                    skipped[fn if fn in BIG else "archive*.tgz"] += 1
                    continue
                d = part / jid
                d.mkdir(exist_ok=True)
                with open(d / fn, "wb") as dst:
                    shutil.copyfileobj(tf.extractfile(m), dst)
                os.utime(d / fn, (m.mtime, m.mtime))
                ids.add(jid)
            elif full:                           # nested files (ts/, sp/ trees), for inspection only
                dst = part.joinpath(*parts[1:])
                dst.parent.mkdir(parents=True, exist_ok=True)
                with open(dst, "wb") as f:
                    shutil.copyfileobj(tf.extractfile(m), f)
            else:
                skipped["nested file (ts/, sp/, ...)"] += 1
    return ids, {k: tuple(v) for k, v in stats.items()}, skipped


def _scan_dir(src: Path, pinned: list[str]) -> tuple[dict[tuple[str, str], Path], list[str], Counter, str]:
    """Top-level regular files of src/<T>/ for the pinned ids, and a content key (sha256 over name + file sha256)."""
    files, problems, skipped = {}, [], Counter()
    h = hashlib.sha256()
    for jid in pinned:
        d = src / jid
        if not d.is_dir():
            problems.append(f"{jid}: no folder {d}")
            continue
        for e in sorted(os.scandir(d), key=lambda e: e.name):
            if e.is_dir(follow_symlinks=False):
                skipped["nested folder (ts/, sp/, ...)"] += 1
                continue
            if not e.is_file(follow_symlinks=False):
                skipped["not a regular file"] += 1
                continue
            if not _SAFE.match(e.name):
                skipped["odd file name"] += 1
                continue
            if big(e.name):
                skipped[e.name if e.name in BIG else "archive*.tgz"] += 1
                continue
            files[(jid, e.name)] = Path(e.path)
            h.update(f"{jid}/{e.name}\t{sha256_file(Path(e.path))}\n".encode())
    return files, problems, skipped, h.hexdigest()


def prepare_restore(a, wdir: Path, harvested_ids: set[str], pinned: list[str]) -> dict:
    scratch = wdir / "scratch"
    jobs, marker = scratch / "jobs", scratch / ".restore.json"
    if (scratch / "queue").exists():
        raise SystemExit(f"{scratch / 'queue'} must not exist: aggregate_run.py would read it as a live work pool")
    both = sorted(set(pinned) & harvested_ids)
    if both:
        raise SystemExit(f"{len(both)} rows of {SECOND_CLUSTER_FILE.name} are also in the ledger: {both[:10]}")

    info: dict = {"warn": [], "manifest_sha256": None}
    man: dict[str, dict] | None = None
    if a.second_cluster_jobs:
        src = Path(a.second_cluster_jobs).resolve()
        if not src.is_dir():
            raise SystemExit(f"--second-cluster-jobs {src}: not a folder")
        if src == jobs.resolve():
            raise SystemExit("--second-cluster-jobs must not be WORK/labels/scratch/jobs itself")
        files, problems, skipped, key = _scan_dir(src, pinned)
        if problems:
            raise SystemExit(f"--second-cluster-jobs {src}:\n  " + "\n  ".join(problems))
        msg = f"second cluster: the 58 rows are copied from the job folders {src}, not from a checked second-cluster bundle"
        warn(msg)
        info.update(kind="second_cluster_jobs", source=str(src), sha256=None, key=key, warn=[msg])
    else:
        if a.restore:
            arch = Path(a.restore)
        else:
            cands = sorted(P.raw().glob(RESTORE_GLOB))
            if len(cands) != 1:
                raise SystemExit(f"{len(cands)} files {RESTORE_GLOB} in {P.raw()} {[c.name for c in cands]}: pass "
                                 "--restore PATH or --second-cluster-jobs DIR")
            arch = cands[0]
        if not arch.is_file():
            raise SystemExit(f"second-cluster bundle not found: {arch}")
        sha = sha256_file(arch)
        want = sidecar_sha(arch)
        if want is None:
            raise SystemExit(f"no {sidecar(arch, '.sha256').name} next to {arch}: the bundle cannot be checked")
        if want != sha:
            raise SystemExit(f"{arch}: sha256 {sha} != its .sha256 {want}")
        man = _restore_manifest(arch)
        mbad = []
        if set(man) != set(pinned):
            mbad.append(f"manifest rows {len(man)} != the {len(pinned)} of {SECOND_CLUSTER_FILE.name}: missing "
                        f"{sorted(set(pinned) - set(man))[:10]}, not listed {sorted(set(man) - set(pinned))[:10]}")
        not_ok = sorted(j for j, r in man.items() if (r.get("class") or "") != "ok")
        if not_ok:
            mbad.append(f"manifest rows not ok: {not_ok[:10]}")
        if mbad:
            raise SystemExit(f"{sidecar(arch, '.manifest.tsv')}:\n  " + "\n  ".join(mbad))
        info.update(kind="tar", source=str(arch), sha256=sha, key=sha,
                    manifest_sha256=sha256_file(sidecar(arch, ".manifest.tsv")))
        print(f"second-cluster bundle: {arch.name} sha256 = its .sha256; manifest rows = {SECOND_CLUSTER_FILE.name} "
              f"({len(man)}, all ok)")

    if marker.is_file() and jobs.is_dir():
        try:
            m = json.loads(marker.read_text())
            if (m.get("kind"), m.get("key"), m.get("full"), m.get("ids")) == (
                    info["kind"], info["key"], bool(a.full_restore), pinned):
                write_atomic(wdir / "second_cluster_jobs.txt", "".join(f"{i}\n" for i in pinned))
                print(f"second cluster: already copied from {info['source']} ({len(pinned)} rows) -> {jobs}")
                info["ids"] = pinned
                return info
        except (ValueError, KeyError):
            pass
    part = scratch / "jobs.partial"
    for d in (part, jobs):                       # an earlier extraction of ours
        if d.exists():
            shutil.rmtree(d)
    if marker.exists():
        marker.unlink()
    part.mkdir(parents=True)
    problems: list[str] = []
    if info["kind"] == "second_cluster_jobs":
        if a.full_restore:
            print("note: --full-restore is ignored with --second-cluster-jobs (only top-level files are copied)")
        for (jid, fn), p in files.items():
            (part / jid).mkdir(exist_ok=True)
            shutil.copy2(p, part / jid / fn)
        ids = {jid for jid, _ in files}
    else:
        arch = Path(info["source"])
        ids, stats, skipped = _extract_tar(arch, part, a.full_restore)
        size_diff = [f"{j}: tar {stats.get(j)} vs manifest ({r.get('n_files')}, {r.get('bytes')})"
                     for j, r in sorted(man.items())
                     if str(r.get("n_files", "")).isdigit() and str(r.get("bytes", "")).isdigit()
                     and stats.get(j) != (int(r["n_files"]), int(r["bytes"]))]
        for s in size_diff[:10]:
            warn(f"second cluster: n_files/bytes differ from the manifest (the .sha256 still holds) - {s}")
        if size_diff:
            info["warn"].append(f"{len(size_diff)} rows differ from the manifest in n_files/bytes")
    problems += [f"{j}: no {x}" for j in sorted(ids) for x in (".done_label", "label.json") if not (part / j / x).is_file()]
    if ids != set(pinned):
        problems.append(f"second-cluster rows {len(ids)} != the {len(pinned)} of {SECOND_CLUSTER_FILE.name}: "
                        f"missing {sorted(set(pinned) - ids)[:10]}, not listed {sorted(ids - set(pinned))[:10]}")
    if problems:
        raise SystemExit(f"restore source {info['source']}:\n  " + "\n  ".join(problems))
    os.replace(part, jobs)
    marker.write_text(json.dumps({"kind": info["kind"], "source": info["source"], "key": info["key"],
                                  "full": bool(a.full_restore), "ids": pinned}) + "\n")
    write_atomic(wdir / "second_cluster_jobs.txt", "".join(f"{i}\n" for i in pinned))
    print(f"second cluster: {len(pinned)} rows from {info['source']} -> {jobs}; left out {dict(skipped) or 'nothing'}")
    info["ids"] = pinned
    return info


def write_config(wdir: Path, ld: Path) -> Path:
    cfg = wdir / "config_labels.yaml"
    write_atomic(cfg, "\n".join([
        "# written by pipeline/labels/make_labels.py: the keys aggregate_run.py --final reads",
        f"repo_root: {json.dumps(str(VENDOR_REPO_ROOT))}   # for <repo_root>/D1_build/validation/analysis/rmsd.py",
        f"scratch: {json.dumps(str(wdir / 'scratch'))}   # <scratch>/jobs: the 58 rows not in the ledger",
        "run:",
        f"  ledger_dir: {json.dumps(str(ld))}",
        "  same_ts: {rmsd_A: 0.10, dform_A: 0.02}   # the value of the DFT run (= the code default)",
        "  hold_rule: false                        # off in the DFT run: no tasks_held.csv",
        ""]))
    return cfg


def run_aggregate(py: str, cfg: Path, ld: Path, wdir: Path) -> str:
    cmd = [py, str(EXPORT / "aggregate_run.py"), "--final", "--config", str(cfg),
           "--manifest", str(EXPORT / "d1_manifest.csv"), "--ledger", str(ld),
           "--queue", str(wdir / "scratch" / "queue"),          # does not exist: no work pool
           "--out", str(wdir)]
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "D1_LEDGER"):
        env.pop(k, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONNOUSERSITE="1",
               PYTHONUNBUFFERED="1")
    print("run: " + " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(wdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True, encoding="utf-8", errors="replace")
    write_atomic(wdir / "aggregate_run.log", r.stdout)
    print(r.stdout.rstrip())
    print(f"aggregate_run.py rc={r.returncode} ({time.time() - t0:.0f} s)")
    if r.returncode != 0:
        raise SystemExit(f"aggregate_run.py --final failed (rc={r.returncode}); log {wdir / 'aggregate_run.log'}")
    if SIBLING_FAIL in r.stdout:
        raise SystemExit("aggregate_run.py could not run the §10.3 sibling TS comparison, so flag_duplicate_sibling "
                         "would be false everywhere (check numpy/networkx and vendor/repo_root)")
    return r.stdout


def output_gates(wdir: Path, rinfo: dict) -> tuple[list[str], dict]:
    labels = json.loads((wdir / "labels_d1.json").read_text())
    ids = [r.get("job_id") for r in labels]
    rest = set(rinfo["ids"])
    n_rest = sum(1 for j in ids if j in rest)
    problems = []
    if len(ids) != len(set(ids)):
        problems.append(f"{len(ids) - len(set(ids))} duplicate job_ids in labels_d1.json")
    if len(labels) != EXPECT["labels"]:
        problems.append(f"labels_d1.json has {len(labels)} rows, expected {EXPECT['labels']}")
    if n_rest != EXPECT["restored"] or not rest <= set(ids):
        problems.append(f"{n_rest} second-cluster rows in labels_d1.json, expected {EXPECT['restored']}; "
                        f"missing {sorted(rest - set(ids))[:10]}")
    rep = wdir / "RUN_REPORT.md"
    m = SIBLING_RE.search(rep.read_text(encoding="utf-8", errors="replace")) if rep.is_file() else None
    sib = {"pairs": int(m.group(1)), "same": int(m.group(2))} if m else None
    print(f"labels_d1.json: {len(labels)} rows = {len(labels) - n_rest} from the ledger + {n_rest} second-cluster "
          f"(expected {EXPECT['labels']} = {EXPECT['harvested_ok']} + {EXPECT['restored']}); §10.3 sibling comparison "
          + (f"{sib['pairs']} pairs, {sib['same']} same TS" if sib else "line not found in RUN_REPORT.md"))
    return problems, {"labels": len(labels), "labels_restored": n_rest, "sibling": sib}


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="stage labels: raw DFT data -> WORK/labels/labels_d1.json")
    ap.add_argument("--ledger", help="ledger archive or unpacked folder (default: $PAIRGNN_RAW/dft_ledger.tar.gz)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--restore", help="second-cluster bundle (default: the single $PAIRGNN_RAW/dft_second_cluster_*.tar)")
    src.add_argument("--second-cluster-jobs", metavar="DIR", help="fallback: copy the 58 rows from the job folders DIR/<T>/")
    ap.add_argument("--full-restore", action="store_true", help="also extract archives and nested trees (not needed)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for aggregate_run.py (PyYAML, numpy, networkx)")
    ap.add_argument("--force", action="store_true", help="run the export even if make_labels.json is up to date")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")   # aggregate_run.py prints Korean
    except AttributeError:
        pass

    wdir = P.work("labels")
    print(f"stage labels -> {wdir}  (python {sys.version.split()[0]}, export python {a.python})")
    vend = check_vendored()
    pinned = load_second_cluster_rows()
    ld, linfo, harvested_ids = prepare_ledger(a.ledger, wdir)
    rinfo = prepare_restore(a, wdir, harvested_ids, pinned)
    cfg = write_config(wdir, ld)
    fp = {"ledger_bundles_tsv": linfo["bundles_tsv_sha256"], "ledger_harvested_tsv": linfo["harvested_tsv_sha256"],
          "ledger_summary": linfo["summary_sha256"],
          "restore": [rinfo["kind"], rinfo["key"], rinfo["manifest_sha256"], rinfo["ids"]],
          "vendored": vend, "wrapper": git_blob_id(Path(__file__)), "python": a.python, "config": cfg.read_text()}
    done = wdir / "make_labels.json"
    if not a.force and done.is_file() and all((wdir / n).is_file() for n in OUTPUTS):
        try:
            rec = json.loads(done.read_text())
            if rec.get("fingerprint") == fp and rec.get("outputs_sha256") == {n: sha256_file(wdir / n) for n in OUTPUTS}:
                print(f"up to date: {done} matches the inputs and outputs (--force runs the export again)")
                return 0
        except ValueError:
            pass
    # a failed run must not leave an earlier record or earlier outputs behind
    if done.exists():
        done.unlink()
    for n in OUTPUTS:
        for p in (wdir / n, wdir / f"{n}.rejected"):
            if p.exists():
                p.unlink()
    if (wdir / "geometries").exists():
        shutil.rmtree(wdir / "geometries")     # one folder per ok row; no leftovers
    t0 = time.time()
    run_aggregate(a.python, cfg, ld, wdir)
    problems, counts = output_gates(wdir, rinfo)
    if problems:
        for n in OUTPUTS:
            if (wdir / n).exists():
                os.replace(wdir / n, wdir / f"{n}.rejected")
        raise SystemExit("output gates failed (labels_d1.json / d1_status.csv renamed to *.rejected):\n  "
                         + "\n  ".join(problems))
    warns = linfo["vs_outbox"] if isinstance(linfo["vs_outbox"], list) else []
    rec = {"stage": "labels", "rc": 0, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
           "elapsed_s": round(time.time() - t0),
           "fingerprint": fp, "ledger": {k: v for k, v in linfo.items() if k != "summary_sha256"},
           "ledger_dir": str(ld),
           "restore": dict({k: rinfo.get(k) for k in ("kind", "source", "sha256", "manifest_sha256")},
                           n=len(rinfo["ids"])),
           "warnings": ([f"ledger folder read in place: {ld}"] if linfo["kind"] == "folder" else []) + warns
           + rinfo.get("warn", []),
           **counts, "outputs_sha256": {n: sha256_file(wdir / n) for n in OUTPUTS}}
    write_atomic(done, json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    print(f"done: {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
