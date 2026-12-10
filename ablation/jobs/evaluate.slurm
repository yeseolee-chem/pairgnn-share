#!/bin/bash
#SBATCH --job-name=ablation_eval
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=ablation/logs/%x_%j.out
# evaluate.py, then make_figure.py (needs matplotlib). Submit from the repository root:
#   sbatch -p cpu1,cpu2 ablation/jobs/evaluate.slurm
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
PY=${PY_PAIRGNN:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python}
PY_FIG=${PY_FIGURES:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/rdkit/bin/python}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[ablation_eval] host=$(hostname) job=${SLURM_JOB_ID:-} git=$(git rev-parse --short HEAD 2>/dev/null) $(date '+%F %T')"
"$PY" ablation/evaluate.py && "$PY_FIG" ablation/make_figure.py
