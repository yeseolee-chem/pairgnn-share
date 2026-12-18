"""Folders shared by all pipeline stages (each stage imports this module instead of hard-coding paths).

    PAIRGNN_RAW   raw data of the dataset, not in git: dft_ledger.tar.gz and dft_second_cluster_<YYYYMMDD>.tar, each
                  with its .sha256 (the second-cluster bundle also with .manifest.tsv)
    PAIRGNN_WORK  intermediate outputs of the stages (default <repo>/work, ignored by git)

Upstream inputs that cannot be rebuilt from the raw data are in <repo>/upstream_data.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIPELINE = REPO / "pipeline"
UPSTREAM = REPO / "upstream_data"
RAW = Path(os.environ["PAIRGNN_RAW"]) if os.environ.get("PAIRGNN_RAW") else None
WORK = Path(os.environ.get("PAIRGNN_WORK", str(REPO / "work")))


def raw() -> Path:
    if RAW is None:
        raise SystemExit("set PAIRGNN_RAW to the folder with the raw data of the dataset (see pipeline/paths.py)")
    return RAW


def work(*parts: str) -> Path:
    p = WORK.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
