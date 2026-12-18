#!/bin/bash
#SBATCH --job-name=d1lad
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/path/to/work/d1_ladder/logs/%x_%j.out
# usage (submit from analysis/d1_ladder/): sbatch [-p ... --cpus-per-task=N --mem=M -J name --export=ALL,LADENV=<d1|reactot>] \
#        jobs/lad.slurm <script.py> <args...> [ ::: | ;;; <script.py> <args...> ]
#   LADENV=d1 (default): the environment of the DFT run (d1_run/nurion/env.sh: venv python 3.9 + autodE 1.4.5 + rdkit, xtb 6.7.1,
#   ORCA 6.1.1, OpenMPI 4.1.8f); reactot: conda reactot.  ' ::: ' = next only if exit 0;  ' ;;; ' = next regardless.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
case "${LADENV:-d1}" in
  d1) source /path/to/work/d1/d1_run/nurion/env.sh; PY="${D1_PY:?}" ;;
  reactot) source /path/to/home/miniconda3/etc/profile.d/conda.sh; conda activate reactot; PY=python ;;
  *) echo "unknown LADENV ${LADENV}"; exit 2 ;;
esac
export D1LADDER_SCRATCH=/path/to/work/d1_ladder PYTHONUNBUFFERED=1 D1LADDER_JOB_T0=$(date +%s)
echo "[d1lad] host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} env=${LADENV:-d1} git=$(git rev-parse --short HEAD 2>/dev/null) $($PY -V 2>&1) $(date '+%F %T')"
cmd=(); rc=0
for a in "$@" ":::"; do
  if [ "$a" = ":::" ] || [ "$a" = ";;;" ]; then
    if [ ${#cmd[@]} -gt 0 ]; then
      echo "=== ${cmd[*]}  $(date '+%F %T')"
      "$PY" "${cmd[@]}"; r=$?
      echo "=== exit $r $(date '+%F %T')"
      [ $r -ne 0 ] && [ $rc -eq 0 ] && rc=$r
      [ $r -ne 0 ] && [ "$a" = ":::" ] && exit $rc
    fi
    cmd=()
  else
    cmd+=("$a")
  fi
done
exit $rc
