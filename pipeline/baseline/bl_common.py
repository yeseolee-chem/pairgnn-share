"""Shared helpers of the baseline stage: locations, the fixed model choice, and the adapter around the vendored code.

The training code is the baseline training code of the source tree, vendored with the fitting code unchanged:

    vendor/analysis/espf/ef_train.py                antisymmetric kernels, SVR / NN fits, per-unit checks, unit files
    vendor/analysis/espf/ef_common.py               constants, sample rules (kernel_sample, fit_rows), I/O helpers
    vendor/analysis/espley_xtb_repro/espley_nn.py   NN layers and Hyperband settings after Espley et al. (2024)
    vendor/analysis/espley_xtb_repro/espley46.py     the names of the 46 descriptors of Espley et al. (2024)

load() imports ef_common / ef_train and rebinds only their location constants: inputs come from WORK/baseline/inputs
(built by train_baseline.py prep) and pipeline/model/data/reactions.csv, units go to WORK/baseline/{units,nn,tmp}.
ef_train.cmd_run (which first runs a pre-registration check of the source tree, not included here) is not called;
train_baseline.py runs the 20 units of SELECTION through ef_train._worker.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                       # pipeline/baseline
sys.path.insert(0, str(HERE.parent))
import paths as P  # noqa: E402  (pipeline/paths.py: REPO, UPSTREAM, WORK)

REPO = P.REPO
DATA = REPO / "pipeline" / "model" / "data"                           # the pipeline tables (pipeline/tables)
PAIRGNN_PACKAGE_PARENT = REPO / "pipeline" / "model"                  # import pairgnn.channels (numpy only, no torch)
VENDOR = HERE / "vendor"
EF_DIR = VENDOR / "analysis" / "espf"
ESP_DIR = VENDOR / "analysis" / "espley_xtb_repro"
UP = P.UPSTREAM / "baseline"                                 # upstream_data/baseline
T_REPORT = P.UPSTREAM / "dataset" / "token_report.json"      # glob_cols = the 182 global feature names of the tokens
TRAIN_SCRIPT = HERE / "train_baseline.py"

# ---------------------------------------------------------------- the fixed model choice (not re-selected here)
TARGETS = ("strain", "inter", "solv", "barrier")
#: chosen in the original run of the baseline training code: lowest inner-validation score of 10 candidates, fixed
#: before any test prediction
SELECTION = {"strain": "SVR", "inter": "NN4", "solv": "SVR", "barrier": "NN4"}
N_FOLDS = 5
POOL_COLUMNS = ["a_rxn", "b_rxn", "core", "strain", "inter", "solv", "barrier"]   # = ef_common.POOL_COLUMNS
#: the name the vendored code gives this baseline (its units are named EB-<model>__<target>__f<fold>)
ARM = "EB"
BOOT_N, BOOT_SEED = 2000, 20261019                          # core bootstrap, as pipeline/model/scripts/evaluate.py


def unit(target: str, fold: int) -> dict:
    """The ef_train unit dict of (target, fold) under SELECTION (same keys as ef_train.unit_list, group main)."""
    return {"arm": ARM, "group": "main", "model": SELECTION[target], "target": target, "fold": int(fold)}


def unit_name(u: dict) -> str:
    return f"{ARM}-{u['model']}__{u['target']}__f{u['fold']}"        # = ef_train.uname for group main


def all_units() -> list[dict]:
    """The 20 units: SVR (strain, solv) first, they take hours; then NN4 (inter, barrier)."""
    order = sorted(TARGETS, key=lambda t: (SELECTION[t] != "SVR", TARGETS.index(t)))
    return [unit(t, k) for t in order for k in range(N_FOLDS)]


# ---------------------------------------------------------------- stops
def stop(message: str, code: int = 3):
    """Print ``message`` to stderr and exit with ``code``: 2 input missing / prep not done, 3 STOP (a failed check)."""
    print(message, file=sys.stderr, flush=True)
    sys.exit(code)


# ---------------------------------------------------------------- files
def sha256(path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path, data) -> None:
    """str / bytes, or a callable(tmp_path) that writes the file; temporary file in the same folder, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        if callable(data):
            os.close(handle)
            data(temporary)
        else:
            with os.fdopen(handle, "wb") as out:
                out.write(data.encode() if isinstance(data, str) else data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_if_changed(path, writer) -> bool:
    """Write through ``writer(tmp_path)``; keep the existing file (and its sha256) when the bytes are the same."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(handle)
    try:
        writer(temporary)
        if path.is_file() and sha256(path) == sha256(temporary):
            return False
        os.replace(temporary, path)
        return True
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "joblib", "tensorflow", "keras", "keras_tuner"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


# ---------------------------------------------------------------- locations of one run
def config(smoke: bool = False, njobs: int | None = None) -> dict:
    """Plain-string locations (passed to child processes through BASELINE_CONFIG)."""
    root = P.work("baseline")
    sub = root / "smoke" if smoke else root
    if njobs is None:
        njobs = int(os.environ.get("BASELINE_NJOBS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    return dict(root=str(root), inputs=str(root / "inputs"), units=str(sub / "units"), nn=str(sub / "nn"),
                mmdir=os.environ.get("BASELINE_MMDIR", str(root / "tmp")), eval=str(root / "eval"), cv=str(root / "cv"),
                reactions=str(DATA / "reactions.csv"), smoke=bool(smoke), njobs=int(njobs))


def inputs_dir(cfg: dict) -> Path:
    return Path(cfg["inputs"])


PREP_REPORT = "prep_report.json"


def require_prep(cfg: dict) -> dict:
    """prep_report.json all_pass and every input and output of prep unchanged since, else exit 2."""
    f = inputs_dir(cfg) / PREP_REPORT
    if not f.is_file():
        stop(f"no {f}: run `train_baseline.py prep` first", 2)
    rep = read_json(f)
    if not rep.get("all_pass"):
        stop(f"{f}: prep did not pass ({rep.get('failed')}); fix and rerun prep", 2)
    for kind in ("inputs", "outputs"):
        changed = [p for p, s in rep.get(kind, {}).items() if not Path(p).is_file() or sha256(p) != s]
        if changed:
            stop(f"prep {kind} changed since {f}: {changed}; rerun prep", 2)
    return rep


def data_tables(rep: dict) -> dict:
    """{file name: sha256} of the pipeline/model/data tables that prep read (prep_report.json inputs)."""
    return {Path(p).name: s for p, s in rep.get("inputs", {}).items() if Path(p).parent == DATA}


# ---------------------------------------------------------------- vendored code
class SubprocessShim:
    """ef_train.nn_call runs each NN stage as `python <vendor>/ef_train.py nn <stage> <json>`, which would use the default
    locations of ef_common. The shim redirects it to `python train_baseline.py _nn <stage> <json>`, which applies the
    same locations (BASELINE_CONFIG in the environment) and calls the same ef_train.nn_stage."""

    def __init__(self, real=subprocess):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def run(self, argv, **kwargs):
        argv = [str(a) for a in argv]
        if len(argv) >= 5 and Path(argv[1]).name == "ef_train.py" and argv[2] == "nn":
            argv = [argv[0], str(TRAIN_SCRIPT), "_nn"] + argv[3:]
        return self._real.run(argv, **kwargs)


_LOADED: dict = {}


def load(cfg: dict):
    """Import the vendored ef_common / ef_train, point their locations at this run, return (C, T)."""
    key = json.dumps(cfg, sort_keys=True)
    if _LOADED.get("key") == key:
        return _LOADED["C"], _LOADED["T"]
    if _LOADED:
        stop("bl_common.load: called twice with different configurations in one process")
    os.environ["ESPF_SMOKE"] = "1" if cfg["smoke"] else "0"     # ef_train reads it at import
    os.environ["ESPF_NJOBS"] = str(cfg["njobs"])
    for name in ("ESPF_UNITS", "ESPF_MMDIR", "ESPF_SCRATCH", "ESPF_GROUP", "ESPF_MODELS"):
        os.environ.pop(name, None)
    if str(EF_DIR) not in sys.path:
        sys.path.insert(0, str(EF_DIR))
    import ef_common as C  # noqa: E402  (vendored)
    if Path(C.__file__).resolve().parent != EF_DIR:
        stop(f"STOP: ef_common resolved outside {EF_DIR}: {C.__file__}")
    inputs = Path(cfg["inputs"])
    # every location ef_train reads
    C.X46 = inputs / "X46.parquet"
    C.POOL_DIR = inputs
    C.P_INNER = inputs / "P_inner_folds.csv"
    C.P_FITS = inputs / "P_fits.csv"
    C.P_REACTIONS = Path(cfg["reactions"])
    C.EF = Path(cfg["root"])
    C.UNITS = Path(cfg["units"])
    C.NN_WORK = Path(cfg["nn"])
    C.MM_DIR = Path(cfg["mmdir"])
    import ef_train as T  # noqa: E402  (vendored; imports numpy / pandas only)
    if Path(T.__file__).resolve().parent != EF_DIR:
        stop(f"STOP: ef_train resolved outside {EF_DIR}: {T.__file__}")
    if T.C is not C or T.SMOKE != bool(cfg["smoke"]):
        stop("STOP: vendored ef_train did not pick up the patched ef_common / smoke flag")
    T.UNITS = Path(cfg["units"])
    T.NN_WORK = Path(cfg["nn"])
    T.N_JOBS = int(cfg["njobs"])
    T.subprocess = SubprocessShim()
    _LOADED.update(key=key, C=C, T=T)
    return C, T


def espley46() -> list[str]:
    """The names of the 46 descriptors of Espley et al. (2024) (`ESPLEY46` of the vendored espley46.py)."""
    if str(ESP_DIR) not in sys.path:
        sys.path.insert(0, str(ESP_DIR))
    import espley46 as TMS  # noqa: E402  (vendored; feature names only)
    if Path(TMS.__file__).resolve().parent != ESP_DIR:
        stop(f"STOP: espley46 resolved outside {ESP_DIR}: {TMS.__file__}")
    from espley46 import ESPLEY46 as DESCRIPTORS  # noqa: E402
    cols = list(DESCRIPTORS)
    if len(cols) != 46 or len(set(cols)) != 46:
        stop(f"STOP: ESPLEY46 has {len(cols)} names")
    return cols
