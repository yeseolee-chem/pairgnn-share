#!/bin/bash
#SBATCH -p cpu1,cpu2
#SBATCH --job-name=pgs_figure
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -o /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/figure_%j.out
#SBATCH -e /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/figure_%j.out
# The figure stage (README.md): make_figure.py on the pairgnn CV ($PAIRGNN_SCRATCH/cv) and the baseline evaluation
# ($PAIRGNN_WORK/baseline/eval); writes $PAIRGNN_WORK/figures/. Minutes; safe to resubmit. Submit after both:
#   sbatch --dependency=afterok:<pairgnn evaluate job>:<baseline eval job> \
#          --export=ALL,PAIRGNN_SCRATCH=<scratch of the CV> pipeline/figures/run.slurm [make_figure.py options]
# PAIRGNN_SCRATCH is required: the folder train_cv.py and evaluate.py used (a fresh one per retrain, because train_cv.py
# reuses fold files it finds there). Optional: PAIRGNN_WORK, PAIRGNN_SHARE (repository); defaults below.
# Python: PY_RDKIT (pipeline/envs/rdkit.txt). The log folder /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify must exist.
set -uo pipefail
SHARE=${PAIRGNN_SHARE:-/gpfs/home1/yeseo1ee/projects/pairgnn-share}
PY=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/rdkit/bin/python
[ -n "${PAIRGNN_SCRATCH:-}" ] || { echo "set PAIRGNN_SCRATCH to the scratch folder of the pairgnn CV" \
                                          "(sbatch --export=ALL,PAIRGNN_SCRATCH=...)"; exit 2; }
export PAIRGNN_SCRATCH
export PAIRGNN_WORK="${PAIRGNN_WORK:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/work}"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[figure] host=$(hostname) job=${SLURM_JOB_ID:-} $(date '+%F %T') share=$SHARE ($(git -C "$SHARE" rev-parse --short HEAD 2>/dev/null))" \
     "scratch=$PAIRGNN_SCRATCH work=$PAIRGNN_WORK $("$PY" -V 2>&1)"
[ -x "$PY" ] || { echo "python not found: $PY"; exit 2; }
mkdir -p "$PAIRGNN_WORK" || { echo "cannot create $PAIRGNN_WORK"; exit 2; }
"$PY" "$SHARE/pipeline/figures/make_figure.py" "$@"
RC=$?
echo "=== exit $RC ($(date '+%F %T')); outputs $PAIRGNN_WORK/figures"
exit $RC
