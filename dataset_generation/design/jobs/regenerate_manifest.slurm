#!/bin/bash
#SBATCH --job-name=regenerate_manifest
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --output=dataset_generation/design/results/logs/%x_%a_%j.out
# Regenerate d1_manifest.csv and compare it with the committed one, one environment per array task (submit from the
# repository root with --array=0-1):
#   0  the environment of dataset_generation/envs/d1_env.txt (RDKit 2024.03.2; pyarrow 17.0.0 installed once into
#      $D1PATH_PYARROW, the venv is not touched)
#   1  a venv with RDKit 2026.03 from PyPI (a second RDKit version for comparison)
# make_ts_rows.py (with the stereo log) -> finalize_manifest.py -> check_manifest.py (check_list.json: the six checks
# on the whole file) -> check_cells.py (per cell) -> stereo_log_summary.py, in $D1PATH_WORK/regeneration/<tag>.
# regeneration_report.py (job afterwards) writes dataset_generation/design/results/regeneration_report.json.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
W=${D1PATH_WORK:-/path/to/work/checks}
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]; then
  source /path/to/work/d1/d1_run/nurion/env.sh
  PY=$D1_PY; export PYTHONPATH=${D1PATH_PYARROW:-$W/py39_pyarrow}; tag=d1env
  [ -d "$PYTHONPATH/pyarrow" ] || "$PY" -m pip install -q --target "$PYTHONPATH" --only-binary=:all: --no-deps pyarrow==17.0.0 || exit 4
else
  unset PYTHONPATH; V=$W/venv_rdkit_2026.3
  [ -x "$V/bin/python" ] || { /path/to/work/d1_pair/fu2/env_d1fu2/bin/python -m venv "$V" &&
                              "$V/bin/pip" install -q "rdkit==2026.3.*" pandas pyarrow; } || exit 4
  PY=$V/bin/python; tag=rdkit2026
fi
O=$W/regeneration/$tag; D=dataset_generation/design; C=dataset_generation/checks
M=dataset_generation/src/d1_run/d1_manifest.csv
rm -rf "$O" && mkdir -p "$O/stereo_log" || exit 2
echo "[regenerate] $(hostname) $(date '+%F %T') $($PY -c 'import sys, rdkit; print(sys.version.split()[0], "rdkit", rdkit.__version__)') -> $O"
STEREO_LOG=$O/stereo_log "$PY" $D/make_ts_rows.py "$O/v16_ts_rows.parquet" > "$O/make_ts_rows.log" 2>&1
echo $? > "$O/gen_rc"; tail -n 3 "$O/make_ts_rows.log"; echo "gen_rc $(cat $O/gen_rc)"
if [ "$(cat $O/gen_rc)" = 0 ]; then
  "$PY" $D/finalize_manifest.py "$O/v16_ts_rows.parquet" "$O/d1_manifest.csv"
  "$PY" $C/check_manifest.py $M "$O/d1_manifest.csv" "$O/check_list.json"
  "$PY" - "$M" "$O/d1_manifest.csv" "$O/T08823.json" <<'PYEOF'
import csv, json, sys
sys.path.insert(0, "dataset_generation/checks")
from check_manifest import mirror_key
row = lambda p: next(r for r in csv.DictReader(open(p, newline="")) if r["job_id"] == "T08823")
c, g = row(sys.argv[1]), row(sys.argv[2])
json.dump(dict(committed=c["product_smiles"], regenerated=g["product_smiles"], ts_id=g["ts_id"],
               same_diastereomer_as_committed=mirror_key(c["product_smiles"]) == mirror_key(g["product_smiles"])),
          open(sys.argv[3], "w"), indent=1)
PYEOF
fi
"$PY" $C/check_cells.py $M "$O/check_cells.json" 16
"$PY" $C/stereo_log_summary.py "$O/stereo_log" "$O/stereo_log.json"
echo "[regenerate] done $(date '+%F %T')"
