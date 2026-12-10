#!/bin/bash
# ablation/submit_ubai.sh - submit the 35 units as 10 GPU shards and the evaluation after them (11 SLURM tasks).
#   bash ablation/submit_ubai.sh
#   AFTER=<jobid> bash ablation/submit_ubai.sh      the training also waits for that job
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) || exit 2
cd "$REPO" || exit 2
export ABLATION_OUT=${ABLATION_OUT:-/gpfs/tmp_cpu2/yeseo1ee/ablation}
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
n=$(squeue -u "$USER" -h | wc -l) || exit 2
[ $((n + 11)) -le 20 ] || { echo "REFUSED: $n tasks in the queue; this adds 11 and the submit cap is 20"; exit 2; }
EXP="--export=ALL,ABLATION_OUT=$ABLATION_OUT,PAIRGNN_TOKENS=$PAIRGNN_TOKENS"
DEP=()
[ -n "${AFTER:-}" ] && DEP=("--dependency=afterok:$AFTER" --kill-on-invalid-dep=yes)
T=$(sbatch --parsable "$EXP" ${DEP[@]+"${DEP[@]}"} -p gpu1,gpu2,gpu3,gpu4,gpu5,gpu6 --array=0-9 \
    ablation/jobs/train.slurm --shard-from-array 10) || exit 1
E=$(sbatch --parsable "$EXP" -p cpu1,cpu2 --dependency=afterok:${T%%;*} --kill-on-invalid-dep=yes \
    ablation/jobs/evaluate.slurm) || exit 1
echo "train ${T%%;*} (array 0-9), evaluate ${E%%;*}; outputs in $ABLATION_OUT/units and $ABLATION_OUT/results"
