# run_env.sh: sourced by run_task.sh and s0_host.sh (the worker and the host check use the same environment).
#
#   Sources the repository's pilot_env.sh unchanged, then redefines only run_stage and run_sp (pilot_env.sh itself
#   is not modified).
#   - run_stage: when a stage starts, appends one line to <job>/attempts.tsv
#                (stage, start time as epoch, host, SLURM_CPUS_PER_TASK, job ID), so the attempt is recorded even if
#                the job dies midway. The 6-column format of timing.tsv and the rest of the behaviour are as in
#                pilot_env.sh.
#                Job ID: a PBS server has no SLURM_JOB_ID, so PBS_JOBID is used there.
#   - run_sp:    runs the 4 standalone fragment calculations (frag1_dist, frag2_dist, frag1_rel, frag2_rel)
#                concurrently, waits until all have finished, then runs eda.inp (%pal nprocs =
#                config sp_stage.eda_nprocs, written by build_sp_inputs.py).
#                The normal-termination check of the 7 outputs, the .done_sp / .fail_sp markers and the idempotency
#                rule (outputs that terminated normally are skipped) are as in pilot_env.sh.
#                run_task.sh calls the sp stage through run_stage -> timing.tsv gets an sp row.
#
#   Required variables: PILOT_DIR (the repository's D1_build/d1_autode_pilot), D1P_CONFIG.
# shellcheck disable=SC1090,SC1091
source "${PILOT_DIR:?PILOT_DIR must point at the d1_autode_pilot bundle directory}/pilot_env.sh"

run_stage() {
    local job=$1 st=$2; shift 2
    local jd=$SCRATCH/jobs/$job; mkdir -p "$jd"
    if [ -f "$jd/.done_$st" ]; then echo "[$job] $st: done (skip)"; return 0; fi
    if [ -f "$jd/.fail_$st" ]; then echo "[$job] $st: FAILED earlier: $(cat "$jd/.fail_$st")"; return 1; fi
    echo "[$job] $st: start $(date -Is) on $(hostname)"
    local t0; t0=$(date +%s)
    printf "%s\t%s\t%s\t%s\t%s\n" "$st" "$t0" "$(hostname)" "${SLURM_CPUS_PER_TASK:-unset}" "${SLURM_JOB_ID:-${PBS_JOBID:-none}}" >> "$jd/attempts.tsv"
    ( cd "$PILOT_DIR" && "$@" ); local rc=$?
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$st" "$t0" "$(date +%s)" "$rc" "${SLURM_CPUS_PER_TASK:-1}" "$(hostname)" >> "$jd/timing.tsv"
    if [ -f "$jd/.done_$st" ]; then echo "[$job] $st: done"; return 0; fi
    echo "[$job] $st: no done marker (rc=$rc) — see log; a crash without .fail_$st is retried on resubmit"
    return 1
}

run_sp() {
    local job=$1 spd=$SCRATCH/jobs/$1/sp s p pids=""
    [ -d "$spd" ] || { echo "no sp dir"; return 1; }
    cd "$spd" || return 1
    # 1) the 4 standalone fragment calculations (serial ORCA, no %pal), concurrently, until all have finished
    for s in frag1_dist frag2_dist frag1_rel frag2_rel; do
        if [ -f $s.out ] && grep -q "ORCA TERMINATED NORMALLY" $s.out; then continue; fi
        rm -f $s.out $s.err $s.gbw
        ( "$ORCA_BIN" $s.inp > $s.out 2> $s.err ) &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done
    # 2) EDA (eda_nprocs processes)
    if ! { [ -f eda.out ] && grep -q "ORCA TERMINATED NORMALLY" eda.out; }; then
        find . -maxdepth 1 -name 'eda*' ! -name 'eda.inp' -delete
        "$ORCA_BIN" eda.inp > eda.out 2> eda.err
    fi
    # 3) as in pilot_env.sh: check the 7 outputs and write the marker
    local bad=""
    for s in eda eda_frag1 eda_frag2 frag1_dist frag2_dist frag1_rel frag2_rel; do
        grep -q "ORCA TERMINATED NORMALLY" $s.out 2>/dev/null || bad="$bad $s"
    done
    if [ -z "$bad" ]; then
        rm -f ./*.tmp ./*.densities* 2>/dev/null
        date -Is > ../.done_sp
    else
        echo "ORCA did not terminate normally:$bad" > ../.fail_sp
    fi
}
