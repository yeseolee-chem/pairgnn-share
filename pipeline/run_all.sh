#!/bin/bash
# pipeline/run_all.sh - build pipeline/model/data/*.csv from the raw DFT data of the dataset (plain bash, no SLURM;
# run it on a compute node):
#
#   make_labels.py -> make_references.py -> make_tables.py
#
# Stops at the first failing stage with that stage's exit code and ends with "OVERALL: PASS|FAIL" (exit 2: bad setup,
# 3: a stage wrote no record). Every stage skips finished work, so running it again resumes.
#
#   export PAIRGNN_RAW=/path/to/raw PAIRGNN_WORK=/path/to/work
#   mkdir -p $PAIRGNN_WORK/tokens && tar -xzf upstream_data/tokens/tokens_01.tar.gz -C $PAIRGNN_WORK/tokens
#   export PAIRGNN_TOKENS=$PAIRGNN_WORK/tokens
#   export PY_LABELS=... PY_RDKIT=... [PY_PAIRGNN=...]
#   bash pipeline/run_all.sh
#
# Required:
#   PAIRGNN_RAW     dft_ledger.tar.gz (+ .sha256) and dft_second_cluster_<YYYYMMDD>.tar (+ .sha256, .manifest.tsv)
#   PAIRGNN_WORK    output folder (labels/, references/, tables/)
#   PAIRGNN_TOKENS  folder of the <rxn_id>.npz unpacked from upstream_data/tokens/tokens_01.tar.gz  (tables, QC)
#   PY_LABELS       python >= 3.9 with PyYAML, numpy, networkx                     (labels)
#   PY_RDKIT        python with RDKit 2026.03.2, pandas, numpy, networkx, pyarrow  (references)
# Optional:
#   PY_PAIRGNN           python with numpy and pandas, for make_tables.py [default PY_RDKIT]
#   LEDGER               ledger archive or unpacked folder [default $PAIRGNN_RAW/dft_ledger.tar.gz]
#   SECOND_CLUSTER_TAR   second-cluster bundle [default the single dft_second_cluster_*.tar in PAIRGNN_RAW]
#   FORCE=1              rebuild every stage
#   TABLES_CHECK=1       compare the tables with pipeline/model/data instead of writing them
# Fallbacks, used with a WARN only when the raw file is missing from PAIRGNN_RAW:
#   LEDGER_DIR           unpacked ledger folder (bundles.tsv, harvested.tsv, summary/)
#   RESTORE_DIR          folder holding the single dft_second_cluster_*.tar with its sidecars
#   SECOND_CLUSTER_JOBS  job folders <T>/ of the 58 second-cluster rows (only when there is no second-cluster bundle)
set -uo pipefail
unset CDPATH

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) || exit 2
WARNS=()
warn() { echo "WARN  $1"; WARNS+=("$1"); }
repeat_warns() { for w in ${WARNS[@]+"${WARNS[@]}"}; do echo "WARN  $w"; done; }
fail() { local rc=$1; shift; echo "FAIL  $*"; repeat_warns; echo "OVERALL: FAIL  $(date -Is)"; exit "$rc"; }
abspath() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s/%s\n' "$PWD" "$1" ;; esac; }

echo "== pipeline build: $(hostname) $(date -Is) job ${SLURM_JOB_ID:-none}"
echo "REPO=$REPO  HEAD $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
for v in PAIRGNN_RAW PAIRGNN_WORK PAIRGNN_TOKENS PY_LABELS PY_RDKIT; do
  [ -n "${!v:-}" ] || fail 2 "set $v (see the header of pipeline/run_all.sh)"
done
case "$PAIRGNN_RAW" in */.unpack/*|*/.unpack) fail 2 "PAIRGNN_RAW=$PAIRGNN_RAW: .unpack/ holds 0-byte markers, not the raw data" ;; esac
[ -d "$PAIRGNN_RAW" ] || fail 2 "PAIRGNN_RAW=$PAIRGNN_RAW is not a folder"
compgen -G "$PAIRGNN_TOKENS/*.npz" > /dev/null \
  || fail 2 "PAIRGNN_TOKENS=$PAIRGNN_TOKENS holds no <rxn_id>.npz: unpack upstream_data/tokens/tokens_01.tar.gz into \$PAIRGNN_WORK/tokens and set PAIRGNN_TOKENS to it"
mkdir -p "$PAIRGNN_WORK" || fail 2 "cannot create PAIRGNN_WORK=$PAIRGNN_WORK"
PAIRGNN_RAW=$(cd "$PAIRGNN_RAW" && pwd) && PAIRGNN_WORK=$(cd "$PAIRGNN_WORK" && pwd) \
  && PAIRGNN_TOKENS=$(cd "$PAIRGNN_TOKENS" && pwd) || fail 2 "cannot resolve the folders"
export PAIRGNN_RAW PAIRGNN_WORK PAIRGNN_TOKENS
PY_PAIRGNN=${PY_PAIRGNN:-$PY_RDKIT}
W=$PAIRGNN_WORK
echo "PAIRGNN_RAW=$PAIRGNN_RAW  PAIRGNN_WORK=$W  PAIRGNN_TOKENS=$PAIRGNN_TOKENS"

# explicit arguments only: the stages read these variables as defaults
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP D1_LEDGER \
      REF_LABELS REF_STATUS REF_OUT REF_LEDGER REF_RESTORE_TAR REF_SECOND_CLUSTER_JOBS
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# ---------------------------------------------------------------- 1 interpreters (checked before any long step)
PYTHONNOUSERSITE=1 "$PY_LABELS" -c 'import sys, yaml, numpy, networkx; print("labels env: python", sys.version.split()[0], "| PyYAML", yaml.__version__, "| numpy", numpy.__version__, "| networkx", networkx.__version__); sys.exit(0 if sys.version_info >= (3, 9) else 5)' \
  || fail 2 "environment: PY_LABELS=$PY_LABELS is not python >= 3.9 with PyYAML, numpy, networkx"
"$PY_RDKIT" -c 'import sys, rdkit, pandas, numpy, networkx, pyarrow; print("rdkit env: python", sys.version.split()[0], "| rdkit", rdkit.__version__, "| pandas", pandas.__version__, "| numpy", numpy.__version__); sys.exit(0 if rdkit.__version__ == "2026.03.2" else 5)' \
  || fail 2 "environment: PY_RDKIT=$PY_RDKIT must import rdkit 2026.03.2, pandas, numpy, networkx, pyarrow (another RDKit can change the molecule keys)"
PYTHONNOUSERSITE=1 "$PY_PAIRGNN" -c 'import sys; sys.path.insert(0, sys.argv[1]); import numpy, pandas; from pairgnn import constants, channels; print("tables env: python", sys.version.split()[0], "| numpy", numpy.__version__, "| pandas", pandas.__version__)' "$REPO/pipeline/model" \
  || fail 2 "environment: PY_PAIRGNN=$PY_PAIRGNN (default PY_RDKIT) cannot import numpy, pandas and pairgnn.constants / pairgnn.channels"

# ---------------------------------------------------------------- 2 raw sources
# Chosen once for all stages: stage references checks that it reads the second-cluster source make_labels.json records.
LEDGER_TGZ=$PAIRGNN_RAW/dft_ledger.tar.gz
if [ -n "${LEDGER:-}" ]; then
  [ -e "$LEDGER" ] || fail 2 "LEDGER=$LEDGER does not exist"
  LEDGER_SRC=$(abspath "$LEDGER")
elif [ -f "$LEDGER_TGZ" ]; then
  LEDGER_SRC=$LEDGER_TGZ
elif [ -n "${LEDGER_DIR:-}" ] && [ -f "$LEDGER_DIR/bundles.tsv" ] && [ -f "$LEDGER_DIR/harvested.tsv" ] && [ -d "$LEDGER_DIR/summary" ]; then
  LEDGER_SRC=$(abspath "$LEDGER_DIR")
  warn "ledger: no dft_ledger.tar.gz in PAIRGNN_RAW, reading the folder LEDGER_DIR=$LEDGER_SRC"
else
  fail 2 "ledger: no $LEDGER_TGZ${LEDGER_DIR:+ and no ledger folder LEDGER_DIR=$LEDGER_DIR}: copy the archive into PAIRGNN_RAW or set LEDGER"
fi
L_LEDGER=(--ledger "$LEDGER_SRC")
if [ -d "$LEDGER_SRC" ]; then
  C_LEDGER=(--ledger "$LEDGER_SRC")
elif [ "$LEDGER_SRC" = "$LEDGER_TGZ" ]; then
  C_LEDGER=()                                    # make_references.py unpacks $PAIRGNN_RAW/dft_ledger.tar.gz itself
else
  C_LEDGER=(--ledger "$W/labels/ledger")         # make_references.py --ledger takes a folder: the one make_labels.py
fi                                               # extracts from this archive
echo "ledger: $LEDGER_SRC"

shopt -s nullglob
r_raw=("$PAIRGNN_RAW"/dft_second_cluster_*.tar)
r_dir=()
[ -n "${RESTORE_DIR:-}" ] && r_dir=("$RESTORE_DIR"/dft_second_cluster_*.tar)
shopt -u nullglob
R_TAR="" R_JOBS=""
if [ -n "${SECOND_CLUSTER_TAR:-}" ]; then
  [ -f "$SECOND_CLUSTER_TAR" ] || fail 2 "SECOND_CLUSTER_TAR=$SECOND_CLUSTER_TAR does not exist"
  R_TAR=$(abspath "$SECOND_CLUSTER_TAR")
elif [ ${#r_raw[@]} -gt 1 ]; then
  fail 2 "several second-cluster bundles in PAIRGNN_RAW (${r_raw[*]}): set SECOND_CLUSTER_TAR"
elif [ ${#r_raw[@]} -eq 1 ]; then
  R_TAR=${r_raw[0]}
elif [ ${#r_dir[@]} -gt 1 ]; then
  fail 2 "several second-cluster bundles in RESTORE_DIR=$RESTORE_DIR (${r_dir[*]}): set SECOND_CLUSTER_TAR"
elif [ ${#r_dir[@]} -eq 1 ]; then
  R_TAR=$(abspath "${r_dir[0]}")
  warn "second cluster: no dft_second_cluster_*.tar in PAIRGNN_RAW, reading $R_TAR from RESTORE_DIR"
elif [ -n "${SECOND_CLUSTER_JOBS:-}" ] && [ -d "$SECOND_CLUSTER_JOBS" ]; then
  R_JOBS=$(abspath "$SECOND_CLUSTER_JOBS")
  warn "second cluster: no second-cluster bundle in PAIRGNN_RAW${RESTORE_DIR:+ or RESTORE_DIR=$RESTORE_DIR}, copying the 58 rows from the job folders SECOND_CLUSTER_JOBS=$R_JOBS"
else
  fail 2 "second cluster: no dft_second_cluster_*.tar in PAIRGNN_RAW${RESTORE_DIR:+ or RESTORE_DIR=$RESTORE_DIR}${SECOND_CLUSTER_JOBS:+, and SECOND_CLUSTER_JOBS=$SECOND_CLUSTER_JOBS is not a folder}: copy the bundle with its .sha256 and .manifest.tsv into PAIRGNN_RAW or set SECOND_CLUSTER_TAR"
fi
if [ -n "$R_TAR" ]; then
  for s in sha256 manifest.tsv; do
    [ -f "${R_TAR%.tar}.$s" ] || fail 2 "second cluster: ${R_TAR%.tar}.$s is missing (stage labels needs the .sha256 and the .manifest.tsv)"
  done
  echo "second cluster: $R_TAR"
  L_RESTORE=(--restore "$R_TAR"); C_RESTORE=(--restore-tar "$R_TAR")
else
  echo "second cluster: job folders $R_JOBS"
  L_RESTORE=(--second-cluster-jobs "$R_JOBS"); C_RESTORE=(--second-cluster-jobs "$R_JOBS")
fi

L_FORCE=() C_FORCE=()
[ "${FORCE:-0}" = 1 ] && { L_FORCE=(--force); C_FORCE=(--force-q); }
T_CHECK=()
[ "${TABLES_CHECK:-0}" = 1 ] && T_CHECK=(--check)

# ---------------------------------------------------------------- 3 the stages
stage() {   # stage <name> <command...>: run one stage; the chain stops at the first failure
  local name=$1; shift
  echo; echo "== $name  $(date -Is)"; echo "   $*"
  "$@"
  local rc=$?
  [ $rc -eq 0 ] || fail "$rc" "stage $name (exit $rc)"
  echo "PASS  $name  $(date -Is)"
}

stage labels env PYTHONNOUSERSITE=1 PYTHONUTF8=1 "$PY_LABELS" "$REPO/pipeline/labels/make_labels.py" \
      "${L_LEDGER[@]}" "${L_RESTORE[@]}" ${L_FORCE[@]+"${L_FORCE[@]}"}
[ -s "$W/labels/make_labels.json" ] || fail 3 "make_labels.py exited 0 but wrote no $W/labels/make_labels.json"

stage references "$PY_RDKIT" "$REPO/pipeline/references/make_references.py" --labels "$W/labels/labels_d1.json" \
      --status "$W/labels/d1_status.csv" --out "$W/references" \
      ${C_LEDGER[@]+"${C_LEDGER[@]}"} "${C_RESTORE[@]}" ${C_FORCE[@]+"${C_FORCE[@]}"}
[ -s "$W/references/MAKE_REFERENCES.json" ] || fail 3 "make_references.py exited 0 but wrote no $W/references/MAKE_REFERENCES.json"

stage tables env PYTHONNOUSERSITE=1 PYTHONWARNINGS=ignore "$PY_PAIRGNN" "$REPO/pipeline/tables/make_tables.py" \
      --labels "$W/references/labels_d1_cr2.json" --geometries "$W/labels/geometries" --tokens "$PAIRGNN_TOKENS" \
      --out "$REPO/pipeline/model/data" ${T_CHECK[@]+"${T_CHECK[@]}"}
[ "${TABLES_CHECK:-0}" = 1 ] || [ -s "$W/tables/MAKE_TABLES.json" ] \
  || fail 3 "make_tables.py exited 0 but wrote no $W/tables/MAKE_TABLES.json"
echo "== pipeline/model/data vs HEAD"
git -C "$REPO" diff --stat -- pipeline/model/data 2>/dev/null || true

repeat_warns
echo "OVERALL: PASS$([ ${#WARNS[@]} -gt 0 ] && echo " (${#WARNS[@]} WARN: fallbacks used, see above)")  $(date -Is)"
exit 0
