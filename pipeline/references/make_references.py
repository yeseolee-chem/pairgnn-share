#!/usr/bin/env python3
"""make_references.py - pipeline stage references (stage 2, reference energies): reference unification of the labels.

Within each molecule key every reaction gets the lowest label-level reference structure (E_min) of that key, and d1,
d2 and the barrier are re-assembled with the label function of the DFT run. Two steps of the vendored stage-2 code do
this: the reference audit (refs_q.py run; Q_* files) and the conformer-search references (refs_v.py collect; V_*
files). No quantum chemistry runs here. The code is vendored under vendor/ in the layout of its source tree; this
wrapper sets its locations (BYPASSES, also written to MAKE_REFERENCES.json) and prepares and checks its inputs.

inputs   labels_d1.json, d1_status.csv, make_labels.json, geometries/ of stage labels; the ledger of the DFT run
         ($PAIRGNN_RAW/dft_ledger.tar.gz or --ledger DIR); the 58 rows finished on the second cluster
         ($PAIRGNN_RAW/dft_second_cluster_*.tar, --restore-tar or --second-cluster-jobs); upstream_data/references
outputs  <out>/labels_d1_cr2.json, refs_cr2.parquet, the reference-audit files, results/, _inputs/ and
         MAKE_REFERENCES.json. Consumers require MAKE_REFERENCES.json rc 0, running false and the file sha256 in
         'outputs'; until a run passes, the reference-unified results are kept renamed to <name>.stale.
steps    0 input and integrity checks; 1 extract the reference xyz into _inputs/; 2 reference audit; 3 conformer-search
         references + replacement check; 4 check of the conformer-search tables

usage (compute node; RDKit 2026.03.2, pandas 2.3.3):
  python make_references.py [--labels F] [--status F] [--out DIR] [--ledger DIR]
                            [--restore-tar TAR | --second-cluster-jobs DIR] [--stage all|extract|q] [--force-q]
exit codes: 0 passed (or up to date); 2 usage error or missing input; 3 STOP of the vendored code or a failed check;
            4 unexpected error.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True          # keep vendor/ free of __pycache__

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tarfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths as P  # noqa: E402

VENDOR = HERE / "vendor"                 # EDA-ASM repository layout
REF_CODE = VENDOR / "analysis" / "d1_ladder"
UP = P.UPSTREAM / "references"
UPF = dict(
    x_targets=UP / "X_targets.csv",
    v_targets=UP / "V_targets.csv",
    v_trep=UP / "V_targets_report.json",
    v_decide=UP / "V_decide.json",
    v_mols=UP / "V" / "mols",                    # <mid>/summary.json
)

CODE_COMMIT = "825c8017a2fe63f0aa934c39b83cc6f4b5291bef"     # EDA-ASM version of the vendored code
LEDGER_TGZ = "dft_ledger.tar.gz"
LEDGER_SHA_FILE = "dft_ledger.sha256"
LEDGER_PREFIX = "home01/d1_ledger/"
RESTORE_GLOB = "dft_second_cluster_*.tar"
N_SECOND_CLUSTER_ROWS = 58                # label rows finished on the second cluster (d1_status.csv harvested = '')
N_V_MOLECULES = 152
JOB_JSONS = ("ts_result.json", "ref_result.json")
# files whose sha256 go into MAKE_REFERENCES.json 'outputs'
OUTPUTS = ("labels_d1_cr2.json", "refs_cr2.parquet", "labels_d1_cr.json", "Q_keys.parquet", "results/Q_report.json",
           "results/V_report.json", "results/V_summary.md", "results/labels_d1_cr.parquet",
           "results/labels_d1_cr2.parquet", "results/Q_audit.csv", "results/V_molecules.csv",
           "results/V_conformers.csv", "results/V_cyclooctyne_conformers.csv")
# renamed to <name>.stale until a run passes (the reference audit does the same for its own outputs)
REF_OUTPUTS = ("labels_d1_cr2.json", "refs_cr2.parquet", "results/labels_d1_cr2.parquet")

# sha256 of shipped upstream files (input integrity, not label values)
UP_SHA = {
    "X_targets.csv": "52e433439703feac3c2cbfdaa4572c4647bc130259f6f0142912035f51ac15e5",
    "V_targets_report.json": "511ad2d043015ae1865c0557b7fe3eedc9369b34f8c2d4560a9d4c04e0789536",
}
# git blob ids (as analysis/d1_ladder/results/<name> in EDA-ASM) of the other shipped conformer-search inputs
UP_BLOB = {
    "V_targets.csv": "447e010f05e58f539f198e9a7d260a8f36eb1aac",
    "V_decide.json": "4b3950e8c60304066334f6035188d446040b6b7d",
}
# sha256 (EDA-ASM run) of the conformer-search tables that refs_v builds from V_targets.csv + the 152 summaries only,
# never from the labels. The summaries have no recorded sha256, so this is their integrity check (step 4). CSV text of
# pandas 2.3.3 (--allow-other-v-data for another pandas).
V_TABLE_SHA = {
    "results/V_molecules.csv": "90fc8ae1c3560c906cf0d425ad210bff3770e5a64d4f8c27e15399b5c1571f99",
    "results/V_conformers.csv": "4644403a8283a6956736672da1fcc309b955d6b55e9407ab14c17cce1608b08c",
    "results/V_cyclooctyne_conformers.csv": "4df128e661646e898554c046d4891037d01787f82740e7b59d176bbc1285b6c9",
}

# Run-time settings of the vendored code, all made in setup()
BYPASSES = {
    "B1_git": "lad_common.git returns the pairgnn-share HEAD (used only for git_head in Q_report / V_report): the "
              "EDA-ASM history is not available.",
    "B2_locations": "module path constants point at <out>, <out>/_inputs, the labels-stage files, upstream_data/references "
                    "and vendor/ instead of the EDA-ASM scratch and repository.",
    "B3_logical_paths": "lad_common.D1_JOBS = 'jobs' (the job folder layout of the raw bundles) is written into the "
                        "outputs as provenance; fragmenter.read_xyz reads <D1_JOBS>/<T>/<file> from "
                        "<out>/_inputs/d1_jobs/<T>/<file>.",
    "B4_v_done": "refs_v.done(mid) = the shipped summary.json exists (the .done marker is not shipped).",
    "B5_input_sha": "lad_common.D1_LABELS_SHA / D1_STATUS_SHA (pins of the label-export files) = sha256 of the input "
                    "files, which must be those make_labels.json recorded; the row-count, status and D11 gates stay.",
}


# ---------------------------------------------------------------- helpers
def log(msg):
    print(f"[make_references {time.strftime('%F %T')}] {msg}", flush=True)


class Stop(SystemExit):
    """SystemExit that keeps its message for MAKE_REFERENCES.json 'error'."""

    def __init__(self, code, msg):
        super().__init__(code)
        self.msg = msg


def die(msg, code=2):
    print(f"make_references: {msg}", file=sys.stderr, flush=True)
    raise Stop(code, msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_id(path):
    """the id `git hash-object` gives the file."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def write_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, indent=1, default=str) + "\n")


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def sha_file_value(p):
    """the sha256 in a '<sha256>  <name>' file, None if the file is absent."""
    p = Path(p)
    if not p.is_file():
        return None
    t = p.read_text().split()
    return t[0] if t else None


def _norm(name):
    return name[2:] if name.startswith("./") else name


def _expect(found, want):
    if Path(found).resolve() != Path(want).resolve():
        die(f"module {found} is not the vendored {want} (PYTHONPATH?)", 3)


def invalidate(out, names):
    """rename existing outputs to <name>.stale; returns the renamed names."""
    moved = []
    for n in names:
        p = Path(out) / n
        if p.is_file():
            os.replace(p, p.with_name(p.name + ".stale"))
            moved.append(n)
    return moved


def drop_stale(out, names):
    for n in names:
        s = Path(out) / (n + ".stale")
        if s.is_file():
            s.unlink()


# ---------------------------------------------------------------- step 0-1: inputs
def check_upstream():
    """the shipped upstream data is present; returns the conformer-search molecule ids."""
    miss = [str(p) for p in UPF.values() if not p.exists()]
    if miss:
        die(f"upstream data missing (upstream_data/references): {miss}")
    with open(UPF["v_targets"], newline="") as f:
        mids = [r["mid"] for r in csv.DictReader(f)]
    if len(mids) != N_V_MOLECULES:
        die(f"{UPF['v_targets']}: {len(mids)} conformer-search molecules, expected {N_V_MOLECULES}", 3)
    no = [m for m in mids if not (UPF["v_mols"] / m / "summary.json").is_file()]
    if no:
        die(f"{len(no)} of {len(mids)} conformer-search summaries missing under {UPF['v_mols']}: {no[:5]}")
    return mids


def check_integrity():
    """sha256 / git blob ids of the shipped upstream files; exit 3."""
    bad = []
    for rel, want in UP_SHA.items():
        p = UP / rel
        if not p.is_file():
            bad.append(f"upstream_data/references/{rel} missing")
        elif sha256(p) != want:
            bad.append(f"upstream_data/references/{rel} sha256 != {want[:12]}")
    for rel, want in UP_BLOB.items():
        p = UP / rel
        if not p.is_file():
            bad.append(f"upstream_data/references/{rel} missing")
        elif git_blob_id(p) != want:
            bad.append(f"upstream_data/references/{rel} git blob != {want[:12]}")
    if bad:
        die("integrity check failed (upstream_data/references differs from the shipped files): " + "; ".join(bad), 3)
    return dict(n_upstream_sha256=len(UP_SHA), n_upstream_git_blob=len(UP_BLOB), ok=True)


def check_labels_record(labels, status, allow_unrecorded):
    """labels_d1.json and d1_status.csv must have the sha256 recorded in make_labels.json next to them (written last
    by a passed labels stage)."""
    got = {"labels_d1.json": sha256(labels), "d1_status.csv": sha256(status)}
    rp = Path(labels).parent / "make_labels.json"
    if not rp.is_file():
        msg = f"{rp} not found: {Path(labels).parent} is not the output of a finished labels stage"
        if not allow_unrecorded:
            die(msg + " (--allow-unrecorded-inputs accepts the files as they are)", 3)
        log(f"WARN  {msg} (accepted: --allow-unrecorded-inputs)")
        return dict(record=None, sha256=got, unrecorded_accepted=True)
    r = read_json(rp)
    if not isinstance(r, dict):
        die(f"{rp}: not a JSON object", 3)
    rec = r.get("outputs_sha256") or r.get("outputs") or {}
    bad = [n for n, s in got.items() if rec.get(n) != s]
    if r.get("rc", 0) != 0 or r.get("running") or bad:
        die(f"{rp}: rc {r.get('rc')}, running {r.get('running')}, files not as recorded {bad}: the inputs are not the "
            "outputs of a finished labels stage", 3)
    rs = r.get("restore") or {}
    return dict(record=str(rp), record_sha256=sha256(rp), sha256=got, ledger_dir=r.get("ledger_dir"),
                restore={k: rs.get(k) for k in ("kind", "source", "sha256")})


def unpack_ledger(tgz, dest):
    """bundles.tsv, harvested.tsv and summary/<bundle>.small.tar of the ledger archive -> dest; skipped when dest holds
    an unpack of an archive with the same sha256."""
    mark = dest / ".unpacked"
    got = sha256(tgz)
    want = sha_file_value(tgz.with_name(LEDGER_SHA_FILE))
    if want and got != want:
        die(f"{tgz}: sha256 {got} != {LEDGER_SHA_FILE} {want}", 3)
    if not want:
        log(f"WARN  no {LEDGER_SHA_FILE} next to {tgz}: archive not checked (the summary tars still are)")
    if mark.is_file() and (dest / "bundles.tsv").is_file() and mark.read_text().strip() == got:
        return dest, got
    tmp = dest.with_name(dest.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    n = 0
    with tarfile.open(tgz, "r:*") as T:
        for m in T:
            name = _norm(m.name)
            if not (m.isfile() and name.startswith(LEDGER_PREFIX)):
                continue
            rel = name[len(LEDGER_PREFIX):]
            if not (rel in ("bundles.tsv", "harvested.tsv")
                    or (rel.startswith("summary/") and rel.count("/") == 1 and rel.endswith(".small.tar"))):
                continue
            q = tmp / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            with T.extractfile(m) as f, open(q, "wb") as g:
                shutil.copyfileobj(f, g, 1 << 22)
            n += 1
    if not (tmp / "bundles.tsv").is_file():
        die(f"{tgz}: no {LEDGER_PREFIX}bundles.tsv inside", 3)
    (tmp / ".unpacked").write_text(got + "\n")
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(tmp, dest)
    log(f"ledger: {n} files of {tgz.name} -> {dest}")
    return dest, got


def find_ledger(args, inp):
    """(ledger dir, source string with the archive or bundles.tsv sha256)."""
    if args.ledger:
        d = Path(os.path.abspath(args.ledger))
        if not ((d / "bundles.tsv").is_file() and (d / "summary").is_dir()):
            die(f"--ledger {d}: bundles.tsv and summary/ not found")
        return d, f"dir:{d} bundles.tsv sha256 {sha256(d / 'bundles.tsv')}"
    raw = P.RAW
    if raw is not None:
        tgz = raw / LEDGER_TGZ
        if tgz.is_file():
            d, s = unpack_ledger(tgz, inp / "ledger")
            return d, f"raw:{tgz} sha256 {s}"
        for c in (raw / "dft_ledger" / "home01" / "d1_ledger", raw / "dft_ledger",
                  raw / "home01" / "d1_ledger", raw / "ledger"):
            if (c / "bundles.tsv").is_file() and (c / "summary").is_dir():
                return c, f"raw-dir:{c} bundles.tsv sha256 {sha256(c / 'bundles.tsv')}"
    die(f"ledger not found: set PAIRGNN_RAW (folder with {LEDGER_TGZ}) or pass --ledger <dir with bundles.tsv, summary/>")


def find_restore(args):
    """source of the second-cluster rows: ('tar', second-cluster bundle), ('dir', job folders) or (None, None)."""
    if args.restore_tar:
        return "tar", Path(os.path.abspath(args.restore_tar))
    if args.second_cluster_jobs:
        return "dir", Path(os.path.abspath(args.second_cluster_jobs))
    if P.RAW is not None:
        c = sorted(P.RAW.glob(RESTORE_GLOB))
        if len(c) > 1:
            die(f"more than one {RESTORE_GLOB} in {P.RAW}: {[x.name for x in c]}; pass --restore-tar")
        if c:
            return "tar", c[0]
    return None, None


def check_restore(restore, n_ubai, allow_no_sha):
    """the second-cluster source exists and its bundle matches its .sha256; returns (source string, bundle sha256)."""
    kind, src = restore
    if not n_ubai:
        return None, None
    if kind is None:
        die(f"{n_ubai} label rows were finished on the second cluster: put {RESTORE_GLOB} into $PAIRGNN_RAW or pass "
            "--restore-tar / --second-cluster-jobs")
    if kind == "dir":
        if not src.is_dir():
            die(f"--second-cluster-jobs {src}: not a folder")
        log(f"WARN  the {n_ubai} second-cluster rows are read from the job folders {src}, not from a bundle")
        return f"dir:{src}", None
    if not src.is_file():
        die(f"second-cluster bundle {src} not found")
    sha_p = src.with_suffix(".sha256")
    want = sha_file_value(sha_p)
    got = sha256(src)
    if want is None:
        if not allow_no_sha:
            die(f"{sha_p.name} missing next to {src} (--allow-restore-without-sha256 accepts the bundle unchecked)", 3)
        log(f"WARN  {sha_p.name} missing: second-cluster bundle not checked")
    elif got != want:
        die(f"{src}: sha256 {got} != {sha_p.name} {want}", 3)
    return f"tar:{src} sha256 {got}", got


def _read_members(tar_path, want):
    """{job: {name: bytes}} of the regular members jobs/<job>/<name> listed in want = {job: set(names)}."""
    got = {}
    with tarfile.open(tar_path, "r:*") as T:
        for m in T:
            if not m.isfile():
                continue
            p = _norm(m.name).split("/")
            if len(p) == 3 and p[0] == "jobs" and p[2] in want.get(p[1], ()):
                got.setdefault(p[1], {})[p[2]] = T.extractfile(m).read()
    return got


def _write_dir(root, job, files, source):
    """root/<job>/ with files + source.txt, written as .<job>.tmp and renamed."""
    final, tmp = root / job, root / f".{job}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for n, b in files.items():
        (tmp / n).write_bytes(b)
    (tmp / "source.txt").write_text(source + "\n")
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)


def label_harvest(rows, status):
    """({job: [rel1_file, rel2_file]}, {job: harvested bundle ('' = finished on the second cluster)}) of the label rows."""
    import pandas as pd
    st = pd.read_csv(status, dtype=str, keep_default_na=False).set_index("job_id")
    need = {}
    for r in rows:
        names = [r["rel1_file"], r["rel2_file"]]
        if any((not n) or "/" in n for n in names):
            die(f"{r['job_id']}: unexpected reference file names {names}", 3)
        need[r["job_id"]] = names
    miss = sorted(set(need) - set(st.index))
    if miss:
        die(f"{len(miss)} label rows are not in {status}, first {miss[:5]}", 3)
    return need, st.loc[sorted(need), "harvested"].to_dict()


def extract_jobs(need, harv, ledger, restore, inp):
    """<inp>/d1_jobs/<T>/ (reference xyz of every label row) and <inp>/ubai_jobs/<T>/ ({ts,ref}_result.json of the
    second-cluster rows; the folder that lad_common.UBAI_JOBS names). Complete jobs are skipped, except second-cluster
    rows from a job-folder source. Writes EXTRACT_MANIFEST.tsv and EXTRACT.json; returns the report."""
    import pandas as pd
    d1j, ubj = inp / "d1_jobs", inp / "ubai_jobs"
    d1j.mkdir(parents=True, exist_ok=True)
    ubj.mkdir(parents=True, exist_ok=True)
    kind, src = restore

    def complete(j):
        d = d1j / j
        return (d / "source.txt").is_file() and all((d / n).is_file() for n in need[j])

    todo = [j for j in sorted(need) if not complete(j) or (kind == "dir" and harv[j] == "")]
    groups = {}
    for j in todo:
        groups.setdefault(harv[j], []).append(j)
    rep = dict(n_rows=len(need), n_complete_before=len(need) - len(todo), bundles={}, restore=None)
    bt = pd.read_csv(ledger / "bundles.tsv", sep="\t", dtype=str).set_index("bundle")["summary_sha256"].to_dict()
    for b in sorted(k for k in groups if k):
        jobs = sorted(groups[b])
        tar = ledger / "summary" / f"{b}.small.tar"
        if not tar.is_file():
            die(f"{tar} missing (ledger {ledger})", 3)
        s = sha256(tar)
        if s != bt.get(b):
            die(f"{tar}: sha256 {s} != ledger bundles.tsv summary_sha256 {bt.get(b)}", 3)
        got = _read_members(tar, {j: set(need[j]) for j in jobs})
        bad = [j for j in jobs if set(got.get(j, {})) != set(need[j])]
        if bad:
            die(f"{tar.name}: reference files missing for {len(bad)} jobs, first {bad[:5]}", 3)
        for j in jobs:
            _write_dir(d1j, j, got[j], f"ledger:{tar.name}")
        rep["bundles"][b] = len(jobs)
        log(f"extract: {b}: {len(jobs)} jobs")
    ub = sorted(groups.get("", []))
    if ub:
        wantn = {j: set(need[j]) | set(JOB_JSONS) for j in ub}
        if kind == "tar":                                   # sha256 checked in check_restore
            got = _read_members(src, wantn)
            source = f"restore:{src.name}"
        else:
            got = {j: {n: (src / j / n).read_bytes() for n in sorted(wantn[j]) if (src / j / n).is_file()} for j in ub}
            source = f"second_cluster:{src}"
        bad = [j for j in ub if not set(need[j]) <= set(got.get(j, {}))]
        if bad:
            die(f"{source}: reference files missing for {len(bad)} second-cluster rows, first {bad[:5]}", 3)
        for j in ub:
            files = got[j]
            # ubai_jobs first: complete() looks only at d1_jobs, so an interrupted job is redone
            _write_dir(ubj, j, {n: files[n] for n in JOB_JSONS if n in files}, source)
            _write_dir(d1j, j, {n: files[n] for n in need[j]}, source)
        rep["restore"] = dict(kind=kind, source=str(src), n=len(ub))
        log(f"extract: {len(ub)} second-cluster rows from {source}")
    ub_all = sorted(j for j in need if harv[j] == "")
    rep["n_second_cluster_rows"] = len(ub_all)
    rep["missing_second_cluster_json"] = [f"{j}/{n}" for j in ub_all for n in JOB_JSONS if not (ubj / j / n).is_file()]
    seeded = []
    for j in ub_all:
        p = ubj / j / "ts_result.json"
        try:
            if p.is_file() and "_restored_from" in json.loads(p.read_text()):
                seeded.append(j)
        except ValueError:
            pass
    rep["n_second_cluster_ts_result_seeded"] = len(seeded)
    lines = ["job_id\troot\tfile\tsha256\tsource"]
    for j in sorted(need):
        s = (d1j / j / "source.txt").read_text().strip()
        lines += [f"{j}\td1_jobs\t{n}\t{sha256(d1j / j / n)}\t{s}" for n in need[j]]
    for j in ub_all:
        s = (ubj / j / "source.txt").read_text().strip() if (ubj / j / "source.txt").is_file() else ""
        lines += [f"{j}\tubai_jobs\t{n}\t{sha256(ubj / j / n)}\t{s}" for n in JOB_JSONS if (ubj / j / n).is_file()]
    write_atomic(inp / "EXTRACT_MANIFEST.tsv", "\n".join(lines) + "\n")
    rep["by_source"] = {}
    for ln in lines[1:]:
        s = ln.split("\t")[4].split(":")[0]
        rep["by_source"][s] = rep["by_source"].get(s, 0) + 1
    rep["manifest_sha256"] = sha256(inp / "EXTRACT_MANIFEST.tsv")
    write_json(inp / "EXTRACT.json", rep)
    return rep


def check_geometries(need, d1j, geo):
    """the extracted reference xyz must equal the labels stage's geometries/<T>/ files, so keys and labels come from
    the same raw data; exit 3."""
    if not geo.is_dir():
        log(f"WARN  {geo} not found: the extracted reference xyz are not compared with the labels stage geometries")
        return dict(checked=False, folder=str(geo))
    miss, diff = [], []
    for j in sorted(need):
        for n in need[j]:
            g = geo / j / n
            if not g.is_file():
                miss.append(f"{j}/{n}")
            elif g.read_text() != (d1j / j / n).read_text():
                diff.append(f"{j}/{n}")
    n_files = sum(len(v) for v in need.values())
    if miss or diff:
        die(f"extracted reference xyz vs {geo}: {len(miss)} missing there (first {miss[:5]}), {len(diff)} differ "
            f"(first {diff[:5]}): the labels and the extraction do not come from the same raw data", 3)
    log(f"geometries: {n_files} extracted reference xyz = {geo}")
    return dict(checked=True, folder=str(geo), n_files=n_files, ok=True)


# ---------------------------------------------------------------- vendored modules
def _git_stub(*args):
    """B1: lad_common.git -> the pairgnn-share HEAD. Only 'rev-parse HEAD' is called."""
    if list(args) != ["rev-parse", "HEAD"]:
        raise RuntimeError(f"lad_common.git{args}: EDA-ASM git history is not available in pairgnn-share")
    try:
        head = subprocess.run(["git", "-C", str(P.REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = ""
    return f"pairgnn-share:{head or 'unknown'} (vendored EDA-ASM {CODE_COMMIT[:8]})\n"


def _redirect_reads(fr, logical, physical):
    """B3: fragmenter.read_xyz(<logical>/<rest>) reads <physical>/<rest>; other paths are read as given."""
    orig = fr.read_xyz
    if getattr(orig, "_ref_redirect", None):
        return
    pre = str(logical).rstrip("/") + "/"

    def read_xyz(path):
        s = str(path)
        if s.startswith(pre):
            path = Path(physical) / s[len(pre):]
        return orig(path)
    read_xyz._ref_redirect = (pre, str(physical))
    fr.read_xyz = read_xyz


def setup(out, labels, labels_sha, status, status_sha, ledger):
    """import the vendored modules with the pairgnn-share locations; returns (lad_common, refs_q, refs_v)."""
    os.environ["D1LADDER_SCRATCH"] = str(out)                     # lad_common.LAD (read at import)
    if str(REF_CODE) not in sys.path:
        sys.path.insert(0, str(REF_CODE))
    import lad_common as L
    _expect(L.__file__, REF_CODE / "lad_common.py")
    if Path(L.LAD) != Path(out):
        die(f"lad_common.LAD {L.LAD} != {out}", 3)
    # B2; set before refs_q / refs_v are imported, which bind their result paths at import
    L.RES = Path(out) / "results"
    L.git = _git_stub                                                   # B1
    L.D1_LABELS = Path(labels)
    L.D1_STATUS = Path(status)
    L.D1_LABELS_SHA, L.D1_STATUS_SHA = labels_sha, status_sha          # B5
    L.UBAI_JOBS = Path(out) / "_inputs" / "ubai_jobs"
    L.D1_REPO = VENDOR                                                  # s3_dir() = vendor/label_true/scripts
    L.PILOT = VENDOR / "D1_build" / "d1_autode_pilot"
    L.LEDGER = Path(ledger)
    import refs_q as Q
    _expect(Q.__file__, REF_CODE / "refs_q.py")
    Q.X_TARGETS = UPF["x_targets"]
    _expect(Q.stage3().__file__, VENDOR / "label_true" / "scripts" / "stage3_parse.py")
    _expect(sys.modules["_common"].__file__, VENDOR / "label_true" / "scripts" / "_common.py")
    _expect(Q.stereo_utils().__file__, VENDOR / "D1_build" / "d1_autode_pilot" / "stereo_utils.py")
    fr = Q.fragmenter()
    _expect(fr.__file__, VENDOR / "analysis" / "espley_xtb_repro" / "fragmenter.py")
    _redirect_reads(fr, L.D1_JOBS, Path(out) / "_inputs" / "d1_jobs")   # B3
    import refs_v as V
    _expect(V.__file__, REF_CODE / "refs_v.py")
    V.MOLS = UPF["v_mols"]
    V.RES_TARGETS, V.RES_TREP, V.RES_DECIDE = UPF["v_targets"], UPF["v_trep"], UPF["v_decide"]
    V.done = lambda mid: (V.mdir(mid) / "summary.json").is_file()       # B4
    return L, Q, V


# ---------------------------------------------------------------- steps 2-4
def check_v_choices(Q, out):
    """Replacement check (MAKE_REFERENCES.json 'v_decision_gate'). The conformer search computed lowering_kcal against
    E_min of the labels of the original export, so the replacement rule of refs_v collect is applied again with E_min of
    the input labels (Q_keys.parquet): the keys refs_v replaced must equal the keys with stereo_check 'on...' and
    (E_min - v_best e_label_eh) x KCAL > THR_REPLACE. The corresponding check of the vendored code (every
    conformer-search reference below E_min - THR) covers one direction only."""
    import pandas as pd
    M = pd.read_csv(Path(out) / "results" / "V_molecules.csv", dtype=str, keep_default_na=False)
    K = pd.read_parquet(Path(out) / "Q_keys.parquet", columns=["key", "e_min_eh"])
    emin = K.groupby("key").e_min_eh.first().to_dict()
    done = set(M.key[M.replaced == "True"])
    rule = {k for k, e, sc in zip(M.key, M.v_best_e_eh, M.stereo_check)
            if e and sc.startswith("on") and k in emin and (float(emin[k]) - float(e)) * Q.KCAL > Q.THR_REPLACE}
    return dict(ok=done == rule, n_replaced=len(done), n_rule=len(rule), only_replaced=sorted(done - rule)[:10],
                only_rule=sorted(rule - done)[:10], thr_kcal=Q.THR_REPLACE,
                note="keys replaced by refs_v collect == keys whose best conformer-search conformer lies > THR below E_min of the input labels")


def run_phase(name, fn, *a):
    """exit code of a vendored command: SystemExit -> its code (non-int: 3), unexpected exception -> 4."""
    log(f"{name} ...")
    try:
        rc = fn(*a)
    except SystemExit as e:
        rc = 0 if e.code is None else (e.code if isinstance(e.code, int) else 3)
    except Exception:                                                   # noqa: BLE001
        traceback.print_exc()
        rc = 4
    rc = 0 if rc is None else int(rc)
    log(f"{name}: exit {rc}")
    return rc


def _report_of(p, keys):
    r = read_json(p)
    if r is None:
        return dict(missing=str(p))
    return {k: r.get(k) for k in keys}


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="pipeline stage references (reference audit + conformer-search collect)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--labels", default=os.environ.get("REF_LABELS") or str(P.WORK / "labels" / "labels_d1.json"),
                    help="labels_d1.json of stage labels [env REF_LABELS; default $PAIRGNN_WORK/labels/labels_d1.json]")
    ap.add_argument("--status", default=os.environ.get("REF_STATUS"),
                    help="d1_status.csv of stage labels [env REF_STATUS; default next to --labels]")
    ap.add_argument("--allow-unrecorded-inputs", action="store_true",
                    help="accept labels_d1.json / d1_status.csv without make_labels.json next to them")
    ap.add_argument("--out", default=os.environ.get("REF_OUT") or str(P.WORK / "references"),
                    help="output folder [env REF_OUT; default $PAIRGNN_WORK/references]")
    ap.add_argument("--ledger", default=os.environ.get("REF_LEDGER"),
                    help="unpacked ledger of the DFT run (bundles.tsv, summary/) [default: unpack $PAIRGNN_RAW/" + LEDGER_TGZ + "]")
    ap.add_argument("--restore-tar", default=os.environ.get("REF_RESTORE_TAR"),
                    help="bundle of the rows finished on the second cluster [default: $PAIRGNN_RAW/" + RESTORE_GLOB + "]")
    ap.add_argument("--second-cluster-jobs", default=os.environ.get("REF_SECOND_CLUSTER_JOBS"),
                    help="instead of --restore-tar: folder of the second-cluster job folders <T>/")
    ap.add_argument("--allow-restore-without-sha256", action="store_true",
                    help="accept a second-cluster bundle without its <name>.sha256")
    ap.add_argument("--allow-other-v-data", action="store_true",
                    help="turn a V_TABLE_SHA mismatch of the conformer-search tables (step 4) into a WARN, e.g. with another "
                         "pandas than 2.3.3")
    ap.add_argument("--stage", choices=("all", "extract", "q"), default="all",
                    help="extract: steps 0-1 only; q: up to the reference audit; all: every step [default]")
    ap.add_argument("--force-q", action="store_true", help="recompute the reference audit even if it is up to date")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    out = Path(os.path.abspath(a.out))
    inp = out / "_inputs"
    labels = Path(os.path.abspath(a.labels))
    if not labels.is_file():
        die(f"labels_d1.json not found: {labels} (run stage labels first, or pass --labels)")
    status = Path(os.path.abspath(a.status)) if a.status else labels.parent / "d1_status.csv"
    if not status.is_file():
        die(f"d1_status.csv not found: {status} (stage labels writes it next to labels_d1.json; or pass --status)")
    if (out / "V" / "STOP").is_file():
        die(f"{out / 'V' / 'STOP'} exists (an earlier STOP of the conformer-search collect): resolve it, delete the file, rerun", 3)

    rep = dict(stage="references", run_stage=a.stage, started=time.strftime("%F %T"), running=True, rc=None,
               labels=str(labels), status=str(status), out=str(out), code_commit=CODE_COMMIT,
               make_references_sha256=sha256(Path(__file__)), host=platform.node(), python=sys.executable,
               python_version=platform.python_version(), upstream=str(UP), bypasses=dict(BYPASSES))
    write_json(out / "MAKE_REFERENCES.json", rep)
    # from here on every failure is recorded in MAKE_REFERENCES.json (running false, rc, error)
    try:
        return run_stage(a, rep, t0, out, inp, labels, status)
    except SystemExit as e:                                             # die(): exit 2 / 3
        rc = e.code if isinstance(e.code, int) and e.code else 3
        err = getattr(e, "msg", None) or f"exit {e.code!r}"
    except Exception as e:                                              # noqa: BLE001  unexpected error: exit 4
        traceback.print_exc()
        rc, err = 4, f"{type(e).__name__}: {e}"
    if a.stage in ("all", "q"):
        rep["invalidated_on_failure"] = invalidate(out, REF_OUTPUTS)
    rep.update(rc=rc, running=False, error=err, finished=time.strftime("%F %T"), wall_s=round(time.time() - t0, 1))
    write_json(out / "MAKE_REFERENCES.json", rep)
    log(f"FAILED: exit {rc}: {err}; report {out}/MAKE_REFERENCES.json")
    return rc


def run_stage(a, rep, t0, out, inp, labels, status):
    """steps 0-4; returns the exit code."""
    if a.stage in ("all", "q"):
        rep["invalidated_at_start"] = invalidate(out, REF_OUTPUTS)

    mids = check_upstream()
    integ = check_integrity()
    labrec = check_labels_record(labels, status, a.allow_unrecorded_inputs)
    labels_sha, status_sha = labrec["sha256"]["labels_d1.json"], labrec["sha256"]["d1_status.csv"]
    rep.update(labels_sha256=labels_sha, status_sha256=status_sha, labels_record=labrec, n_v_molecules=len(mids),
               integrity=integ)
    log(f"labels {labels} ({labels_sha[:12]}), status {status} ({status_sha[:12]}), out {out}")
    write_json(out / "MAKE_REFERENCES.json", rep)

    rows = json.loads(labels.read_text())
    need, harv = label_harvest(rows, status)
    del rows
    n_ubai = sum(1 for j in need if harv[j] == "")
    if n_ubai != N_SECOND_CLUSTER_ROWS:
        log(f"WARN  {n_ubai} label rows finished on the second cluster (expected {N_SECOND_CLUSTER_ROWS})")
    restore = find_restore(a)
    rsrc, rsha = check_restore(restore, n_ubai, a.allow_restore_without_sha256)      # before the ledger: fail early
    lab_rsha = (labrec.get("restore") or {}).get("sha256")
    if rsha and lab_rsha and rsha != lab_rsha:
        log(f"WARN  second-cluster bundle sha256 {rsha[:12]} is not the one stage labels read ({lab_rsha[:12]})")
    ledger, lsrc = find_ledger(a, inp)
    # a changed source is extracted again from scratch; the same source resumes (job folders are written atomically)
    src_now = dict(ledger=lsrc, restore=rsrc)
    src_prev = read_json(inp / "SOURCE.json")
    if src_prev != src_now and any((inp / d).exists() for d in ("d1_jobs", "ubai_jobs")):
        log(f"extraction source changed ({src_prev} -> {src_now}): extracting again")
        for d in ("d1_jobs", "ubai_jobs", "EXTRACT_MANIFEST.tsv", "EXTRACT.json"):
            p = inp / d
            if p.is_dir():
                shutil.rmtree(p)
            elif p.is_file():
                p.unlink()
    write_json(inp / "SOURCE.json", src_now)
    rep.update(ledger=lsrc, restore_source=rsrc)
    rep["extract"] = extract_jobs(need, harv, ledger, restore, inp)
    if rep["extract"]["missing_second_cluster_json"]:
        log(f"WARN  second-cluster row records missing {rep['extract']['missing_second_cluster_json'][:5]} (the reference audit only counts them)")
    if rep["extract"]["n_second_cluster_ts_result_seeded"]:
        log(f"INFO  {rep['extract']['n_second_cluster_ts_result_seeded']} second-cluster rows have a seeded ts_result.json without autodE "
            "reactant energies: the G diagnostics (Q_report g_vs_e, Q_audit.csv g_src_rxn) skip them; no label uses "
            "them")
    rep["geometry_check"] = check_geometries(need, inp / "d1_jobs", labels.parent / "geometries")
    if a.stage == "extract":
        rep.update(rc=0, running=False, finished=time.strftime("%F %T"))
        write_json(out / "MAKE_REFERENCES.json", rep)
        return 0

    L, Q, V = setup(out, labels, labels_sha, status, status_sha, ledger)

    # the reference audit's own up-to-date check does not cover these inputs: recompute it when one of them changed
    qkey = dict(extract_manifest_sha256=rep["extract"]["manifest_sha256"], ledger=lsrc, restore=rsrc,
                labels_sha256=labels_sha, status_sha256=status_sha, make_references_sha256=rep["make_references_sha256"])
    qk_path = inp / "Q_INPUTS.json"
    q_prev = read_json(qk_path)
    force_q = bool(a.force_q) or q_prev != qkey
    if force_q and not a.force_q and q_prev is not None:
        log("wrapper inputs changed since the last reference audit (Q_INPUTS.json): the audit is recomputed")
    if qk_path.is_file():
        qk_path.unlink()
    rep["audit_forced"] = force_q

    rc = run_phase("reference audit (refs_q run)", Q.cmd_run, force_q)
    rep["audit"] = dict(rc=rc, **_report_of(Q.RES_REPORT, ("all_pass", "stop", "stop_reason", "reassembly")))
    if rc == 0:
        write_json(qk_path, qkey)
    if rc == 0 and a.stage == "all":
        rc = run_phase("conformer-search collect (refs_v collect)", V.cmd_collect)
        rep["conformer_search"] = dict(rc=rc, **_report_of(V.RES_REPORT, (
            "all_pass", "stop", "stop_reason", "n_keys_replaced", "n_fragments_replaced_by_v", "n_rows_changed_vs_cr",
            "n_rows_changed_vs_orig")))
        if rc == 0:
            vd = check_v_choices(Q, out)
            rep["v_decision_gate"] = vd
            if not vd["ok"]:
                log(f"STOP  keys replaced by refs_v collect != the keys the replacement rule gives with E_min of the input labels: "
                    f"only replaced {vd['only_replaced']}, only by the rule {vd['only_rule']}")
                rc = 3
        if rc == 0:
            got = {k: (sha256(out / k) if (out / k).is_file() else None) for k in V_TABLE_SHA}
            bad = {k: v for k, v in got.items() if v != V_TABLE_SHA[k]}
            rep["v_data_gate"] = dict(ok=not bad, differ=bad, enforced=not a.allow_other_v_data,
                                      note="integrity of the shipped conformer-search summaries (tables built from "
                                           "V_targets.csv + the summaries only)")
            if bad and not a.allow_other_v_data:
                log(f"STOP  conformer-search tables differ from V_TABLE_SHA {sorted(bad)}: the shipped summaries are not the "
                    "EDA-ASM ones, or pandas is not 2.3.3 (--allow-other-v-data)")
                rc = 3
            elif bad:
                log(f"WARN  conformer-search tables differ from V_TABLE_SHA {sorted(bad)} (--allow-other-v-data)")
    if rc == 0 and a.stage == "all":
        drop_stale(out, REF_OUTPUTS)
    elif a.stage == "all":
        rep["invalidated_on_failure"] = invalidate(out, REF_OUTPUTS)
    rep["outputs"] = {k: sha256(out / k) for k in OUTPUTS if (out / k).is_file()}
    rep.update(rc=rc, running=False, finished=time.strftime("%F %T"), wall_s=round(time.time() - t0, 1),
               error=None if rc == 0 else f"exit {rc}: see audit, conformer_search, v_decision_gate, v_data_gate")
    write_json(out / "MAKE_REFERENCES.json", rep)
    log(f"done: exit {rc}; output {out}/labels_d1_cr2.json; report {out}/MAKE_REFERENCES.json")
    return rc


if __name__ == "__main__":
    sys.exit(main())
