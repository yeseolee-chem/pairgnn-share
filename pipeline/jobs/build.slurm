#!/bin/bash
# pipeline/jobs/build.slurm - pipeline/run_all.sh on the Slurm cluster the dataset was built on, with its interpreters and
# data folders. pipeline/submit_slurm.sh submits it as the first job of the chain; alone:
#
#   cd /path/to/home/projects/pairgnn-share && sbatch pipeline/jobs/build.slurm
#
# That cluster has neither the ledger archive nor the second-cluster bundle in PAIRGNN_RAW, so run_all.sh reads the
# fallback folders below, each with a WARN. Any variable can be overridden with sbatch --export=ALL,VAR=value. The log
# folder must exist. Safe to resubmit: every stage skips finished work.
#SBATCH --job-name=pgs_build
#SBATCH -p cpu1,cpu2
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -o /path/to/work/pgshare_verify/build_%j.out
#SBATCH -e /path/to/work/pgshare_verify/build_%j.out
set -uo pipefail

REPO=${PAIRGNN_SHARE:-/path/to/home/projects/pairgnn-share}
EDA=/path/to/EDA-ASM
T=/path/to/work
export PAIRGNN_RAW=${PAIRGNN_RAW:-$EDA/D1_build/nurion}               # index/ and sidecar files of the raw data, no tars
export PAIRGNN_WORK=${PAIRGNN_WORK:-$T/pgshare_verify/work}
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/path/to/work/pgshare_env/tokens}   # upstream_data/tokens/tokens_01.tar.gz, unpacked
export PY_LABELS=${PY_LABELS:-/path/to/work/pgshare_env/labels/bin/python}     # python 3.9.5 of the vendored label export
export PY_RDKIT=${PY_RDKIT:-/path/to/work/pgshare_env/rdkit/bin/python}   # rdkit 2026.03.2
export PY_PAIRGNN=${PY_PAIRGNN:-/path/to/work/pgshare_env/pairgnn/bin/python}   # env of pipeline/model/jobs/run.slurm
export LEDGER_DIR=${LEDGER_DIR:-$T/d1/home01/d1_ledger}               # content of dft_ledger.tar.gz
export RESTORE_DIR=${RESTORE_DIR:-$T/restore58/bundle}                # dft_second_cluster_<YYYYMMDD>.tar + sidecars
export SECOND_CLUSTER_JOBS=${SECOND_CLUSTER_JOBS:-$T/d1/d1_scratch/jobs}   # used only if there is no second-cluster bundle

echo "== build.slurm: $(hostname) $(date -Is) job ${SLURM_JOB_ID:-none}; repo $REPO"
bash "$REPO/pipeline/run_all.sh"
rc=$?
echo "== build.slurm exit $rc  $(date -Is)"
exit $rc
