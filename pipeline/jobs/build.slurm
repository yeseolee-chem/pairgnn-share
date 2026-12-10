#!/bin/bash
# pipeline/jobs/build.slurm - pipeline/run_all.sh on UBAI, with the UBAI interpreters and data folders.
# pipeline/submit_ubai.sh submits it as the first job of the chain; alone:
#
#   cd /gpfs/home1/yeseo1ee/projects/pairgnn-share && sbatch pipeline/jobs/build.slurm
#
# UBAI has neither the ledger archive nor the restore bundle in PAIRGNN_RAW, so run_all.sh reads the fallback folders
# below, each with a WARN. Any variable can be overridden with sbatch --export=ALL,VAR=value. The log folder must exist.
# Safe to resubmit: every stage skips finished work.
#SBATCH --job-name=pgs_build
#SBATCH -p cpu1,cpu2
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -o /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/build_%j.out
#SBATCH -e /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/build_%j.out
set -uo pipefail

REPO=${PAIRGNN_SHARE:-/gpfs/home1/yeseo1ee/projects/pairgnn-share}
EDA=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction
T=/gpfs/tmp_cpu2/yeseo1ee
export PAIRGNN_RAW=${PAIRGNN_RAW:-$EDA/D1_build/nurion}               # outbox index/ and sidecar files, no tars
export PAIRGNN_WORK=${PAIRGNN_WORK:-$T/pgshare_verify/work}
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}   # upstream_data/tokens/tokens_01.tar.gz, unpacked
export PY_LABELS=${PY_LABELS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/labels/bin/python}     # the D1 export's python 3.9.5
export PY_RDKIT=${PY_RDKIT:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/rdkit/bin/python}   # rdkit 2026.03.2
export PY_PAIRGNN=${PY_PAIRGNN:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python}   # env of pipeline/model/jobs/run.slurm
export LEDGER_DIR=${LEDGER_DIR:-$T/d1/home01/d1_ledger}               # content of d1_extra_04_ledger.tar.gz
export RESTORE_DIR=${RESTORE_DIR:-$T/restore58/bundle}                # d1_restore58_20261209.tar + sidecars
export UBAI_JOBS=${UBAI_JOBS:-$T/d1/d1_scratch/jobs}                  # used only if there is no restore bundle

echo "== build.slurm: $(hostname) $(date -Is) job ${SLURM_JOB_ID:-none}; repo $REPO"
bash "$REPO/pipeline/run_all.sh"
rc=$?
echo "== build.slurm exit $rc  $(date -Is)"
exit $rc
