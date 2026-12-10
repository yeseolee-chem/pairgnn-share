#!/bin/bash
#SBATCH --job-name=pg_check
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=pipeline/model/logs/%x_%j.out
# pipeline/model/jobs/check.slurm — code check on a CPU node (submit from the repository root):
#   compile every file, rebuild the tables of data/ in memory and compare them with the committed ones, unit tests,
#   a tiny training run, the scores of that run.
#   sbatch -p cpu1,cpu2 pipeline/model/jobs/check.slurm [--labels $PAIRGNN_WORK/cr2/labels_d1_cr2.json]
#   (the arguments go to pipeline/tables/make_tables.py --check)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
ENV=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn
export PY=$ENV/bin/python PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PAIRGNN_SCRATCH=${PAIRGNN_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/pairgnn_v2}
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
mkdir -p "$PAIRGNN_SCRATCH/cv" "$PAIRGNN_SCRATCH/final" "$PAIRGNN_SCRATCH/smoke"
echo "[pg_check] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) $($PY --version 2>&1) $(date '+%F %T')"
status=0
step() { echo; echo "=== $*  $(date '+%F %T')"; "$@"; rc=$?; echo "=== exit $rc"; [ $status -eq 0 ] && status=$rc; return $rc; }
step "$PY" -m py_compile pipeline/model/pairgnn/*.py pipeline/model/scripts/*.py pipeline/model/tests/*.py \
    pipeline/tables/make_tables.py
step "$PY" pipeline/tables/make_tables.py --check "$@"
step "$PY" pipeline/model/tests/test_pairgnn.py
rm -rf "$PAIRGNN_SCRATCH/smoke"                            # the smoke run always starts from scratch
step "$PY" pipeline/model/scripts/train_cv.py --smoke
step "$PY" pipeline/model/scripts/evaluate.py --cv "$PAIRGNN_SCRATCH/smoke"
echo
echo "=== queue and GPU partitions  $(date '+%F %T')"
echo "jobs of $USER in the queue: $(squeue -u "$USER" -h | wc -l)"
sinfo -p gpu1,gpu2,gpu3,gpu4,gpu5,gpu6 -o "%.9P %.6t %.12G %C" 2>/dev/null
echo
echo "RESULT: $([ $status -eq 0 ] && echo PASS || echo FAIL) (exit $status)  $(date '+%F %T')"
exit $status
