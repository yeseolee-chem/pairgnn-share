#!/usr/bin/env python3
"""ledger.py -- ledger of harvested reactions. Kept on home storage (not subject to the 15-day file purge).

Written by harvest.py; read by aggregate_run.py and main_submit.sh.

  <ledger>/harvested.tsv              one line per reaction (COLS below)
  <ledger>/bundles.tsv                one line per bundle (BCOLS below)
  <ledger>/summary/<bundle>.small.tar the small top-level result files of each reaction (archive*.tgz excluded)
                                      + reaction log + attempt record
                                      -- the final aggregation (labels_d1.json, geometries/, core hours) reads these

Even after the marker files on scratch (done/ etc.) are deleted or the reaction folders are moved to the outbox,
this ledger alone tells that "this reaction is finished (do not run it again)", together with its class and reason.
"""
from __future__ import annotations

import csv, io, os, tarfile
from pathlib import Path

COLS = ["task_id", "job_id", "class", "reason", "last_stage", "retried", "stereo_seen", "n_stereo",
        "verify_pass", "bundle", "harvested_at"]
BCOLS = ["bundle", "n_rows", "bytes", "sha256", "summary_sha256", "created_at", "outbox"]
DEFAULT_LEDGER = "/path/to/home/d1_ledger"


def clean(v) -> str:
    """One TSV cell: tabs and newlines become spaces, at most 300 characters."""
    return " ".join(str("" if v is None else v).split())[:300]


def ledger_dir(cfg: dict | None = None) -> Path:
    v = ((cfg or {}).get("run") or {}).get("ledger_dir") or os.environ.get("D1_LEDGER") or DEFAULT_LEDGER
    return Path(v)


def read_tsv(path: Path, cols: list[str]) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        r = csv.DictReader(f, delimiter="\t")
        if r.fieldnames != cols:
            raise ValueError(f"{path}: 머리줄이 다르다 {r.fieldnames} != {cols}")
        return list(r)


def append_tsv(path: Path, cols: list[str], rows: list[dict]) -> None:
    """Append the rows and make sure they reach the disk (fsync). The header is written only for a new file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: clean(r.get(k, "")) for k in cols})
        f.flush()
        os.fsync(f.fileno())


def load_harvested(ld: Path) -> dict[str, dict]:
    return {r["task_id"]: r for r in read_tsv(ld / "harvested.tsv", COLS)}


def load_bundles(ld: Path) -> dict[str, dict]:
    return {r["bundle"]: r for r in read_tsv(ld / "bundles.tsv", BCOLS)}


def write_harvested_list(ld: Path, qdir: Path) -> int:
    """Rewrite $Q/harvested.list from the ledger (task_id and job_id, one per line). Read by the worker and
    run_task.sh."""
    ids = set()
    for r in load_harvested(ld).values():
        ids.add(r["task_id"]); ids.add(r["job_id"])
    tmp = qdir / "harvested.list.tmp"
    tmp.write_text("".join(f"{i}\n" for i in sorted(ids)))
    os.replace(tmp, qdir / "harvested.list")
    return len(ids)


def summary_files(ld: Path, job_ids: set[str] | None = None) -> dict[str, dict[str, bytes]]:
    """Read the small per-reaction files from the summary bundles -> {job_id: {file name: content}}.

    Names inside a bundle: jobs/<job_id>/<file>, logs/<task_id>.log, attempts/<task_id>.
    """
    out: dict[str, dict[str, bytes]] = {}
    sd = ld / "summary"
    if not sd.is_dir():
        return out
    for p in sorted(sd.glob("*.small.tar")):
        with tarfile.open(p) as tf:
            for m in tf:
                if not m.isreg():
                    continue
                parts = m.name.split("/")
                if len(parts) == 3 and parts[0] == "jobs":
                    j, name = parts[1], parts[2]
                    if job_ids is not None and j not in job_ids:
                        continue
                    out.setdefault(j, {})[name] = tf.extractfile(m).read()
    return out


class RowView:
    """Read the top-level files of one reaction the same way, whether from a folder on scratch or from a ledger
    summary."""

    def __init__(self, files: dict[str, bytes] | None = None, jd: Path | None = None):
        self.files = files; self.jd = jd

    def exists(self, name: str) -> bool:
        if self.files is not None:
            return name in self.files
        return (self.jd / name).is_file()

    def read_text(self, name: str) -> str:
        if self.files is not None:
            return self.files[name].decode("utf-8", "replace")
        return (self.jd / name).read_text(errors="replace")

    def names(self) -> list[str]:
        if self.files is not None:
            return sorted(self.files)
        return sorted(p.name for p in self.jd.iterdir() if p.is_file()) if self.jd and self.jd.is_dir() else []


def open_tar_bytes(b: bytes) -> tarfile.TarFile:
    return tarfile.open(fileobj=io.BytesIO(b))
