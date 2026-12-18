#!/bin/bash
#SBATCH --job-name=regeneration_report
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=dataset_generation/checks/results/logs/%x_%j.out
# Summary of the manifest regeneration: dataset_generation/design/results/regeneration_report.json from the two run
# folders of regenerate_manifest.slurm. Submit from the repository root after
# dataset_generation/design/jobs/regenerate_manifest.slurm (--dependency=afterany:<array job>).
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
W=${D1PATH_WORK:-/path/to/work/checks}/regeneration
${PY_STDLIB:-/path/to/work/pgshare_env/rdkit/bin/python} dataset_generation/checks/regeneration_report.py \
  dataset_generation/design/results/regeneration_report.json d1env=$W/d1env rdkit2026=$W/rdkit2026
