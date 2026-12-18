#!/bin/bash
#SBATCH --job-name=d1p
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/path/to/work/espb/logs/%x_%j.out
# py.slurm: one python command of analysis/espb on a compute node (a copy of analysis/d1_pair/jobs/py.slurm), with the interpreter
# that jobs/env.sh selects from PYENV; submit from analysis/espb/:
#   sbatch [--export=ALL,PYENV=...] jobs/py.slurm <script.py> <args...>
# Several commands: separate them with ' ::: ' (each runs only if the previous one exited 0).
# Array use: an argument "@I" is replaced by $SLURM_ARRAY_TASK_ID.
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"
cmd=()
for a in "$@"; do
  if [ "$a" = ":::" ]; then
    echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc"; [ $rc -eq 0 ] || exit $rc; cmd=()
  else
    cmd+=("${a//@I/${SLURM_ARRAY_TASK_ID:-0}}")
  fi
done
echo "=== ${cmd[*]}  $(date '+%F %T')"; "$PY" "${cmd[@]}"; rc=$?; echo "=== exit $rc $(date '+%F %T')"; exit $rc
