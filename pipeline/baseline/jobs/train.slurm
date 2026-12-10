#!/bin/bash
# The baseline stage as SLURM jobs (README.md), one mode per submission:
#   prep   train_baseline.py prep                     2 cores, minutes
#   svr    EB-SVR units (strain, solv x 5 folds)      --array=0-4 --cpus-per-task=12 --mem=180G
#   nn     EB-NN4 units (inter, barrier x 5 folds)    --array=0-1 --cpus-per-task=10 --mem=48G
#   eval   evaluate_baseline.py                       after svr and nn
# Units are split over the array (units[i::SLURM_ARRAY_TASK_COUNT]): svr task i trains strain f<i>, then solv f<i>
# (10-23 h); nn task i trains every second NN4 unit (5 workers x 2 TF threads). Finished units are skipped, so a task
# clipped by the 48 h wall is resubmitted unchanged. 9 SLURM tasks in all; needs pipeline/model/data/*.csv,
# upstream_data/baseline/, upstream_data/dataset/T_report.json and the token files. From the repository root:
#   J=pipeline/baseline/jobs/train.slurm
#   P=$(sbatch --parsable $J prep)
#   S=$(sbatch --parsable --dependency=afterok:$P --array=0-4 --cpus-per-task=12 --mem=180G $J svr)
#   N=$(sbatch --parsable --dependency=afterok:$P --array=0-1 --cpus-per-task=10 --mem=48G $J nn)
#   sbatch --dependency=afterok:$S:$N $J eval
# Optional environment (sbatch --export=ALL,VAR=value; defaults below): PAIRGNN_SHARE (repository), PY_SKLEARN
# (python, pipeline/envs/sklearn.txt), PAIRGNN_WORK, PAIRGNN_TOKENS (folder of <rxn_id>.npz), BASELINE_MMDIR (SVR
# memmaps, ~3 GB per running unit; default WORK/baseline/tmp), NN_WORKERS (default 5). The log folder
# /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify must exist.
#SBATCH --job-name=pgs_bl_train
#SBATCH -p cpu1,cpu2
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -o /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/baseline_train_%A_%a.out
#SBATCH -e /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/baseline_train_%A_%a.out
set -uo pipefail

REPO=${PAIRGNN_SHARE:-/gpfs/home1/yeseo1ee/projects/pairgnn-share}
V=/gpfs/tmp_cpu2/yeseo1ee/pgshare_verify
PY=${PY_SKLEARN:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/sklearn/bin/python}
B=$REPO/pipeline/baseline
export PAIRGNN_WORK=${PAIRGNN_WORK:-$V/work}
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP ESPF_SMOKE ESPF_NJOBS ESPF_SCRATCH ESPF_UNITS ESPF_RESULTS ESPF_C ESPF_MMDIR ESPF_R \
      ESPF_GROUP ESPF_MODELS ESPF_WORKERS ESPF_ORDER BASELINE_CONFIG
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2 TMPDIR=${SLURM_TMPDIR:-/tmp}

MODE=${1:?mode: prep | svr | nn | eval}
I=${SLURM_ARRAY_TASK_ID:-0}
N=${SLURM_ARRAY_TASK_COUNT:-1}
echo "== baseline $MODE task $I/$N: $(hostname) $(date -Is) job ${SLURM_JOB_ID:-none} cpus ${SLURM_CPUS_PER_TASK:-?}" \
     "repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)) work $PAIRGNN_WORK tokens $PAIRGNN_TOKENS"
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
mkdir -p "$PAIRGNN_WORK" || { echo "cannot create $PAIRGNN_WORK"; exit 2; }
case "$MODE" in
  prep) "$PY" "$B/train_baseline.py" prep ;;
  svr)  "$PY" "$B/train_baseline.py" run --model SVR --slice "$I" "$N" --workers 1 --njobs "${SLURM_CPUS_PER_TASK:-12}" ;;
  nn)   "$PY" "$B/train_baseline.py" run --model NN4 --slice "$I" "$N" --workers "${NN_WORKERS:-5}" --njobs 1 ;;
  eval) "$PY" "$B/evaluate_baseline.py" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
rc=$?
echo "== exit $rc $(date -Is)"
exit $rc
