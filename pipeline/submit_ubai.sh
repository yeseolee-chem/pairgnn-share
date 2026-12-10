#!/bin/bash
# pipeline/submit_ubai.sh - submit the whole rebuild on UBAI as one afterok chain and print the job ids.
# Run it on the UBAI login node; it only calls sbatch once per job.
#
#   bash pipeline/submit_ubai.sh
#   AFTER=<jobid> bash pipeline/submit_ubai.sh     # the build also waits for that job
#   RESUME=1 bash pipeline/submit_ubai.sh          # continue a stopped chain in the same PAIRGNN_SCRATCH
#
# job  script                                                         after    SLURM tasks
# B    pipeline/jobs/build.slurm (run_all.sh -> pipeline/model/data/*.csv)    AFTER    1  CPU, 2 cores
# CV   pipeline/model/jobs/run.slurm pipeline/model/scripts/train_cv.py --array      B        5  GPU, folds 0-4
# EV   pipeline/model/jobs/run.slurm pipeline/model/scripts/evaluate.py              CV       1  CPU
# FI   pipeline/model/jobs/run.slurm pipeline/model/scripts/train_final.py           CV       1  GPU
# BP   pipeline/baseline/jobs/train.slurm prep                         B        1
# BS   pipeline/baseline/jobs/train.slurm svr (SVR_CPUS, default 12)   BP       5  array 0-4
# BN   pipeline/baseline/jobs/train.slurm nn  (10 cores, 48G)          BP       2  array 0-1
# BE   pipeline/baseline/jobs/train.slurm eval                         BS, BN   1
# FIG  pipeline/figures/run.slurm                                      EV, BE   1
#                                                                               18 (submit cap 20, arrays count)
# Every job gets PAIRGNN_SHARE (this repo), PAIRGNN_WORK, PAIRGNN_SCRATCH (pairgnn cv/ and final/) and PAIRGNN_TOKENS;
# defaults below. train_cv.py and train_final.py reuse any result file they find in PAIRGNN_SCRATCH, so a scratch that
# already holds results is refused unless RESUME=1. When a job fails, the jobs waiting on it leave the queue
# (--kill-on-invalid-dep=yes); fix the cause and run this script again.
# Logs: /gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/{build,baseline_train,figure}_*.out, pipeline/model/logs/pg_{cv,eval,final}_*.out
set -uo pipefail
unset CDPATH

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) || exit 2
cd "$REPO" || exit 2                             # pipeline/model/jobs/run.slurm runs in $SLURM_SUBMIT_DIR
V=/gpfs/tmp_cpu2/yeseo1ee/pgshare_verify
export PAIRGNN_SHARE=$REPO
export PAIRGNN_WORK=${PAIRGNN_WORK:-$V/work}
export PAIRGNN_SCRATCH=${PAIRGNN_SCRATCH:-/gpfs/tmp_cpu2/yeseo1ee/pairgnn_v2}
export PAIRGNN_TOKENS=${PAIRGNN_TOKENS:-/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens}
SCR=${PAIRGNN_SCRATCH%/}
N_TASKS=18


if [ "${RESUME:-0}" != 1 ]; then
  if compgen -G "$SCR/cv/fold*" >/dev/null || compgen -G "$SCR/final/final*" >/dev/null; then
    echo "REFUSED: $SCR/cv or $SCR/final already holds results, which train_cv.py / train_final.py would reuse."
    echo "         Use a new PAIRGNN_SCRATCH for a retrain, or RESUME=1 to continue that run on the same tables."
    exit 2
  fi
fi
n=$(squeue -u "$USER" -h | wc -l) || { echo "squeue failed: not on a SLURM login node?"; exit 2; }
if [ $((n + N_TASKS)) -gt 20 ]; then
  echo "REFUSED: $n tasks of $USER are in the queue; this chain adds $N_TASKS and the submit cap is 20 (array elements count)."
  exit 2
fi
mkdir -p "$V" "$SCR" || { echo "cannot create $V or $SCR"; exit 2; }

EXP="--export=ALL,PAIRGNN_SHARE=$REPO,PAIRGNN_WORK=$PAIRGNN_WORK,PAIRGNN_SCRATCH=$SCR,PAIRGNN_TOKENS=$PAIRGNN_TOKENS"
KILL=--kill-on-invalid-dep=yes
GPU=(-p gpu1,gpu2,gpu3,gpu4,gpu5,gpu6 --gres=gpu:1)
BL=pipeline/baseline/jobs/train.slurm
DONE=()
submit() {   # submit <label> <sbatch arguments...>: sets JID; stops at the first sbatch that fails
  local label=$1 out
  shift
  if ! out=$(sbatch --parsable "$@"); then
    echo "FAIL  sbatch of $label did not submit: sbatch $*"
    [ ${#DONE[@]} -gt 0 ] && echo "      already submitted: ${DONE[*]} (they stay queued; decide whether to scancel them)"
    exit 1
  fi
  JID=${out%%;*}
  DONE+=("$label=$JID")
  printf '%-4s %s\n' "$label" "$JID"
}

echo "== submit_ubai.sh $(date -Is): repo $REPO (HEAD $(git rev-parse --short HEAD 2>/dev/null)), queue $n tasks"
echo "   PAIRGNN_WORK=$PAIRGNN_WORK  PAIRGNN_SCRATCH=$SCR  PAIRGNN_TOKENS=$PAIRGNN_TOKENS"
DEP_B=()
[ -n "${AFTER:-}" ] && DEP_B=("--dependency=afterok:$AFTER" "$KILL")
submit B   "$EXP" ${DEP_B[@]+"${DEP_B[@]}"} pipeline/jobs/build.slurm;                                         B=$JID
submit CV  "$EXP" "${GPU[@]}" --array=0-4 -J pg_cv --dependency=afterok:$B $KILL \
           pipeline/model/jobs/run.slurm pipeline/model/scripts/train_cv.py --array --out "$SCR/cv";                          CV=$JID
submit EV  "$EXP" -p cpu1,cpu2 -J pg_eval --dependency=afterok:$CV $KILL \
           pipeline/model/jobs/run.slurm pipeline/model/scripts/evaluate.py --cv "$SCR/cv";                                   EV=$JID
submit FI  "$EXP" "${GPU[@]}" -J pg_final --dependency=afterok:$CV $KILL \
           pipeline/model/jobs/run.slurm pipeline/model/scripts/train_final.py --cv "$SCR/cv" --out "$SCR/final";             FI=$JID
submit BP  "$EXP" --dependency=afterok:$B $KILL $BL prep;                                                       BP=$JID
submit BS  "$EXP" --dependency=afterok:$BP $KILL --array=0-4 --cpus-per-task=${SVR_CPUS:-12} --mem=180G $BL svr;             BS=$JID
submit BN  "$EXP" --dependency=afterok:$BP $KILL --array=0-1 --cpus-per-task=10 --mem=48G $BL nn;               BN=$JID
submit BE  "$EXP" --dependency=afterok:$BS:$BN $KILL $BL eval;                                                  BE=$JID
submit FIG "$EXP" --dependency=afterok:$EV:$BE $KILL pipeline/figures/run.slurm --cv "$SCR/cv";                 FIG=$JID

echo "B=$B CV=$CV EV=$EV FI=$FI BP=$BP BS=$BS BN=$BN BE=$BE FIG=$FIG"
echo "build log  $V/build_$B.out   (pipeline/model/data is rewritten in $REPO when it passes)"
echo "outputs    $PAIRGNN_WORK/{labels,cr2,baseline,figures}, $SCR/{cv,final}"
