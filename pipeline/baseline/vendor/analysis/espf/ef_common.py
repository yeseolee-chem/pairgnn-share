"""Paths, constants (incl. the sample rules) and small I/O helpers of the Espley-type pair models (ef_train.py).

Standard library only at import time. The locations are defaults: pipeline/baseline/bl_common.load() points the ones
ef_train reads at the folders of a run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                   # analysis/espf
REPO = HERE.parents[1]                                   # root of the vendored tree

# ---------------------------------------------------------------- locations
EF = Path(os.environ.get("ESPF_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/espf"))
ESP_DIR = REPO / "analysis" / "espley_xtb_repro"         # espley_nn, espley46
POOL_DIR = EF / "inputs"                                 # fam_train_f<k>.parquet, fam_test_f<k>.parquet
X46 = POOL_DIR / "X46.parquet"
P_INNER = POOL_DIR / "P_inner_folds.csv"
P_REACTIONS = POOL_DIR / "reactions.csv"
P_FITS = HERE / "results" / "P_fits.csv"
UNITS = Path(os.environ.get("ESPF_UNITS", EF / "units"))
NN_WORK = EF / "nn"
MM_DIR = Path(os.environ.get("ESPF_MMDIR", EF / "tmp"))          # joblib memmaps of the training distance matrices

# ---------------------------------------------------------------- data layout (counts: prep_report.json of pipeline/baseline prep)
N_FOLDS = 5
N_INNER = 4                                              # inner folds (by core) of each outer fold
TOL = 1e-9
CHANNELS = ["strain", "inter", "solv", "barrier"]       # pair targets
MODELS = ["Ridge", "KRR", "SVR", "NN2", "NN4"]
POOL_COLUMNS = ["a_rxn", "b_rxn", "core", "strain", "inter", "solv", "barrier"]

# ---------------------------------------------------------------- seeds, grids, NN settings
SEED = 20261019
CV_SEED = 22
TUNE_SEED = 23
NN_FINAL_SEEDS = (22, 23, 14, 1, 2)
SCALE_EPS = 1e-12
ANTISYM_TOL = 1e-6
ANTISYM_N = 200
GAMMAS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SVR_C = [1, 10, 100, 1000]
SVR_EPS = [0.05, 0.1, 0.5]
NN_SIZE = {"NN2": 2, "NN4": 4}
EB_RIDGE_ALPHA = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
EB_KRR_ALPHA = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
NN_EPOCHS, NN_BATCH = 500, 32                           # = espley_nn.FIT epochs / batch_size

# ---------------------------------------------------------------- sample rules
SAMPLE_SEED = 20261202                                   # rng([SAMPLE_SEED, k, j]); j = inner fold 0-3, FINAL_J = final fit, S2_J = s2 fit
FINAL_J, S2_J = 4, 5
TUNE_VAL_N, TUNE_VAL_TAG = 10000, 99                     # NN tune validation = 10,000 random V_fam_0 pairs, rng([SAMPLE_SEED, k, 0, 99])
CHUNK = 20000                                            # pairs per prediction / scoring chunk
S1_PREFIX, S2_PREFIX = "S1", "S2"
S2_MODELS = ["KRR", "SVR"]


def path_setup():
    """espley_nn and espley46 (analysis/espley_xtb_repro) on sys.path."""
    if str(ESP_DIR) not in sys.path:
        sys.path.insert(0, str(ESP_DIR))


def espf_module(name: str):
    """Import analysis/espf/<name>.py by its path, so that a module of the same name elsewhere on sys.path is not loaded
    instead."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"espf_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve().parent != HERE:
        raise SystemExit(f"STOP: {name} resolved outside analysis/espf: {module.__file__}")
    return module


def sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def write_atomic(path: Path | str, data) -> None:
    """str / bytes, or a callable(tmp_path) that writes the file; tmp file then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    if callable(data):
        os.close(handle)
        data(temporary)
    else:
        with os.fdopen(handle, "wb") as out:
            out.write(data.encode() if isinstance(data, str) else data)
    os.replace(temporary, path)


def write_json(path: Path | str, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


write_json_safe = write_json                             # name used by the training code


def read_json(path: Path | str):
    return json.loads(Path(path).read_text())


def list_sha(rows) -> str:
    """sha256 of a list of tuples, one comma-joined line each."""
    return hashlib.sha256(("\n".join(",".join(map(str, r)) for r in rows) + "\n").encode()).hexdigest()


def pool_path(kind: str, k: int) -> Path:
    """POOL_DIR/fam_train_f<k>.parquet / fam_test_f<k>.parquet"""
    return POOL_DIR / f"fam_{kind}_f{k}.parquet"


def model_name(arm: str, model: str) -> str:
    return f"{arm}-{model}"


# ---------------------------------------------------------------- the sample rules (shared by prep and ef_train.py)
def sample_rng(k: int, j: int, *extra: int):
    import numpy as np
    return np.random.default_rng([SAMPLE_SEED, int(k), int(j), *[int(e) for e in extra]])


def kernel_sample(k: int, j: int, m_pool: int, size: int):
    """Row positions (into the fit's pool, sorted) of the kernel training sample: rng([SAMPLE_SEED, k, j]).choice(m_pool,
    size, replace=False). j = 0-3 inner fits, FINAL_J the final fit (size = N_fit), S2_J the s2 fit (size = 2 N_fit)."""
    import numpy as np
    rng = sample_rng(k, j)
    return np.sort(rng.choice(int(m_pool), size=int(min(size, m_pool)), replace=False))


def sample_sha(positions) -> str:
    return list_sha([(int(p),) for p in positions])


def fit_rows(core_inner: "list[int]", j: int):
    """Row positions of the fit's pool and of its V_fam inside the fold's fam_train table, from each row's inner fold
    (core -> inner fold of P_inner_folds.csv; both reactions of a pool row share the core). j = FINAL_J / S2_J:
    every row, no V_fam."""
    import numpy as np
    core_inner = np.asarray(core_inner, dtype=int)
    if j >= FINAL_J:
        return np.arange(len(core_inner)), None
    return np.where(core_inner != j)[0], np.where(core_inner == j)[0]


def n_reactions(a_rxn, b_rxn) -> int:
    import numpy as np
    return int(len(np.unique(np.concatenate([np.asarray(a_rxn), np.asarray(b_rxn)]))))
