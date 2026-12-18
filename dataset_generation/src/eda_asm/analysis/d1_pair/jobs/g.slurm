#!/bin/bash
#SBATCH --job-name=d1g
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/path/to/work/d1_pair/logs/%x_%j.out
# g.slurm: one python command of the feature code of the pair analysis (D1PAIR_PHASE=G or F) in the environment of jobs/g_env.sh:
#   sbatch [--export=ALL,PYENV=venv5] jobs/g.slurm <script.py> <args...>      (' ::: ' separates commands)
# Array use: an argument '@I' is replaced by $SLURM_ARRAY_TASK_ID.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
if [ "${D1PAIR_PHASE:-G}" = F ] && [ "${PYENV:-reactot}" != venv5 ]; then echo "STOP: D1PAIR_PHASE=F needs PYENV=venv5 (tblite 0.7.0)"; exit 3; fi
source "$SLURM_SUBMIT_DIR/jobs/g_env.sh"
cmd=()
run() { echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc $(date '+%F %T')"; return $rc; }
for a in "$@"; do
  if [ "$a" = ":::" ]; then run || exit $?; cmd=(); else cmd+=("${a//@I/${SLURM_ARRAY_TASK_ID:-0}}"); fi
done
run; exit $?
