#!/usr/bin/env python3
"""ledger.py — 거두어 간 반응의 장부. /home01 (15일 삭제 대상이 아님) 에 둔다.

harvest.py 가 쓰고, aggregate_run.py · main_submit.sh 가 읽는다.

  <ledger>/harvested.tsv              반응마다 한 줄 (아래 COLS)
  <ledger>/bundles.tsv                묶음마다 한 줄 (아래 BCOLS)
  <ledger>/summary/<묶음>.small.tar   반응마다 맨 위의 작은 결과 파일(archive*.tgz 제외) + 반응 로그 + 시도 기록
                                      — 최종 집계(labels_d1.json, geometries/, 코어시간, §10.3)가 이것을 읽는다

/scratch 의 표시 파일(done/ 등)이 지워지거나 반응 폴더가 outbox 로 옮겨진 뒤에도, 이 장부만으로
"이 반응은 끝났다(다시 돌리지 않는다)"와 분류·사유를 안다.
"""
from __future__ import annotations

import csv, io, os, tarfile
from pathlib import Path

COLS = ["task_id", "job_id", "class", "reason", "last_stage", "retried", "stereo_seen", "n_stereo",
        "verify_pass", "bundle", "harvested_at"]
BCOLS = ["bundle", "n_rows", "bytes", "sha256", "summary_sha256", "created_at", "outbox"]
DEFAULT_LEDGER = "/home01/e1977a01/d1_ledger"


def clean(v) -> str:
    """TSV 한 칸: 탭·줄바꿈을 빈칸으로, 300자까지."""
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
    """줄을 덧붙이고 디스크에 확실히 쓴다 (fsync). 머리줄은 파일이 없을 때만."""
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
    """$Q/harvested.list 를 장부에서 새로 쓴다 (task_id 와 job_id, 한 줄에 하나). worker 와 run_task.sh 가 읽는다."""
    ids = set()
    for r in load_harvested(ld).values():
        ids.add(r["task_id"]); ids.add(r["job_id"])
    tmp = qdir / "harvested.list.tmp"
    tmp.write_text("".join(f"{i}\n" for i in sorted(ids)))
    os.replace(tmp, qdir / "harvested.list")
    return len(ids)


def summary_files(ld: Path, job_ids: set[str] | None = None) -> dict[str, dict[str, bytes]]:
    """요약 묶음들에서 반응별 작은 파일을 읽는다 → {job_id: {파일 이름: 내용}}.

    묶음 안의 이름: jobs/<job_id>/<파일>, logs/<task_id>.log, attempts/<task_id>.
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
    """반응 하나의 맨 위 파일을 같은 방식으로 읽는다 — /scratch 의 폴더든 장부의 요약이든."""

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
