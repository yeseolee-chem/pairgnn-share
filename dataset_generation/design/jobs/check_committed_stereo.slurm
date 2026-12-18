#!/bin/bash
#SBATCH --job-name=committed_stereo
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=dataset_generation/design/results/logs/%x_%j.out
# Stereo of the committed d1_manifest.csv (AppE, AppZ, B, Bp) checked on MMFF94-optimised structures, in the
# environment of dataset_generation/envs/d1_env.txt (RDKit 2024.03.2). Submit from the repository root.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
source /path/to/work/d1/d1_run/nurion/env.sh
export PYTHONDONTWRITEBYTECODE=1
echo "[stereo] $(hostname) $(date '+%F %T') $(${D1_PY:?} -V 2>&1)"
"$D1_PY" dataset_generation/design/check_committed_stereo.py dataset_generation/src/d1_run/d1_manifest.csv \
  dataset_generation/design/results/committed_stereo.json 16
