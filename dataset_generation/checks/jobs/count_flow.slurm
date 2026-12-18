#!/bin/bash
#SBATCH --job-name=counts
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=dataset_generation/checks/results/logs/%x_%j.out
# Recount the numbers of the dataset_generation/README.md flow table from the committed files (pandas + pyarrow).
# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
export PYTHONDONTWRITEBYTECODE=1
${PY_RDKIT:-/path/to/work/pgshare_env/rdkit/bin/python} dataset_generation/checks/count_flow.py . \
  dataset_generation/checks/results/count_flow.json
