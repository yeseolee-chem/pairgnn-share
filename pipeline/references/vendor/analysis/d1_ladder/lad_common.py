#!/usr/bin/env python3
"""Common paths, constants and helpers of analysis/d1_ladder (stage 2, reference energies).

Writes only under $LAD (= $D1LADDER_SCRATCH, default /path/to/work/d1_ladder) and analysis/d1_ladder/results;
labels_d1.json, d1_status.csv, the job folders of the DFT run and the ledger are read only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES = HERE / "results"
LAD = Path(os.environ.get("D1LADDER_SCRATCH", "/path/to/work/d1_ladder"))
G2_DIR = REPO / "analysis" / "d1_g2"                   # results of analysis/d1_g2 (X_targets.csv)
ESP_DIR = REPO / "analysis" / "espley_xtb_repro"       # fragmenter.py
if str(ESP_DIR) not in sys.path:
    sys.path.insert(0, str(ESP_DIR))
KCAL = 627.5094740631

# Inputs of the labels stage; make_references.py sets every location and the input sha256 before use.
D1_LABELS = D1_STATUS = D1_LABELS_SHA = D1_STATUS_SHA = None
N_D1_LABELS = 9496
DPP = ("DppC", "DppT")                                 # dimethylcyclooctyne skeletons (not targets)
D1_JOBS = Path("jobs")                                 # <job_id>/{ref_*.xyz, sp/frag{k}_rel.inp}, as in the raw bundles;
                                                       # also written into the 'cr' dicts as provenance strings
UBAI_JOBS = D1_REPO = PILOT = LEDGER = None


def stop(msg):
    print(f"STOP: {msg}", file=sys.stderr, flush=True)
    sys.exit(3)


def assert_path(p):
    """writes only under $LAD or analysis/d1_ladder/results; exit 3 otherwise."""
    q = Path(os.path.abspath(p))
    for root in (LAD, RES):
        try:
            q.relative_to(Path(os.path.abspath(root)))
            return q
        except ValueError:
            continue
    stop(f"write path {q} outside $LAD / analysis/d1_ladder/results")


def write_atomic(path, data):
    path = assert_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if callable(data):
        data(tmp)
    else:
        tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)
    return path


def write_json(path, obj):
    return write_atomic(path, json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout


def load_d1_labels():
    """labels_d1.json after the sha256 / row checks (exit 3 otherwise): list of records."""
    if sha256(D1_LABELS) != D1_LABELS_SHA:
        stop(f"{D1_LABELS} sha256 != {D1_LABELS_SHA}")
    lab = json.loads(Path(D1_LABELS).read_text())
    if len(lab) != N_D1_LABELS or any(d.get("status") != "ok" for d in lab):
        stop(f"labels_d1.json is not {N_D1_LABELS:,} status-ok rows")
    return lab


def targets():
    """the 9,266 rows of labels_d1.json without dimethylcyclooctynes, job_id order."""
    return sorted((d for d in load_d1_labels() if d["skeleton"] not in DPP), key=lambda d: d["job_id"])
