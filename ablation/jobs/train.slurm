#!/bin/bash
#SBATCH --job-name=ablation
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=ablation/logs/%x_%j.out
# Train ablation units on one GPU. Submit from the repository root:
#   sbatch -p gpu1 --array=0-9 ablation/jobs/train.slurm --shard-from-array 10     all 35 units in 10 shards
#   sbatch -p gpu1 ablation/jobs/train.slurm --arm 3 --fold 0                      one unit
# Finished units are skipped; a job stopped at the time limit can be submitted again as it is.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
PY=${PY_PAIRGNN:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "[ablation] host=$(hostname) job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-} git=$(git rev-parse --short HEAD 2>/dev/null) $(date '+%F %T')"
"$PY" ablation/train_units.py "$@"
