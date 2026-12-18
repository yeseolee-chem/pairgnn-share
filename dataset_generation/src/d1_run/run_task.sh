#!/bin/bash
# run_task.sh: runs the stage chain of one reaction.
#
#   bash run_task.sh <job_id> <manifest> [stages]
#   e.g. bash run_task.sh T00019 pilot_manifest.csv ts;stereo;ref;inputs;sp;label
#
# Exit codes
#   0  finished through the last stage, or a scientific failure (.fail_*) was recorded and the chain cannot go on
#      (a rerun that ended in a scientific failure also ends here; the marker files decide the class)
#   1  anything else (infrastructure failure etc.; the worker counts it as failed)
#   4  the reaction was already harvested, or it is packed but a stage marker is missing; nothing is run
#
# Node-local work folders (config run.local_trees, default ts and sp; a node-local probe found TMPDIR = tmpfs, 84.7 GB)
#   The autodE tree of the TS stage (400-800 files per reaction) and the ORCA work folder of the SP stage (~150 files
#   including temporary files while running) are kept in node memory ($TMPDIR/d1loc/<job>/), and $JD/ts, $JD/sp are
#   links pointing there. The repository code is unchanged
#   (run_ts.py chdirs to jd/"ts" to run autodE, run_sp cds to jd/sp to run ORCA).
#   On the shared scratch file system, one tar per stage ($JD/ts.tar, $JD/sp.tar) is refreshed every CKPT_S
#   (10 min), only when the tree has changed.
#   When a stage ends: the TS tree is kept only as ts.tar (it goes into archive.tgz at packing), and the SP results
#   are moved back to the real folder on scratch (the label stage and the independent check read them). If the job
#   is cut, the next attempt restores the tree from the tar and continues.
#
# Note: if the repository has the validated D1_build/validation/run_task.sh, it is better to copy it and add
#   stereo to its stage list. This file is a behaviour-equivalent version for environments where that copy cannot
#   be made. All scientific code is called from the repository.
set -uo pipefail

JOB="${1:?job_id 필요}"
MANIFEST="${2:?manifest 경로 필요}"
STAGES="${3:-ts;stereo;ref;inputs;sp;label}"

RUN_DIR="${RUN_DIR:-$(cd "$(dirname "$0")" && pwd)}"
CONFIG="${D1P_CONFIG:-$RUN_DIR/config_run.yaml}"
# The system python3 (3.6.8) has no pyyaml; use the venv Python.
PY="${D1_PY:-python}"
command -v "$PY" >/dev/null || PY=python3
REPO="${REPO_ROOT:-$("$PY" -c "import yaml,sys;print(yaml.safe_load(open('$CONFIG'))['repo_root'])")}"
SCRATCH="${SCRATCH_DIR:-$("$PY" -c "import yaml,sys;print(yaml.safe_load(open('$CONFIG'))['scratch'])")}"
if [ -z "$REPO" ] || [ -z "$SCRATCH" ]; then
    echo "config 를 못 읽었다 ($CONFIG). D1_PY=$PY 에 pyyaml 이 있는지 볼 것." >&2
    exit 3
fi
LOCAL_TREES="${LOCAL_TREES-$("$PY" -c "import yaml;r=(yaml.safe_load(open('$CONFIG')).get('run') or {});print(' '.join(r.get('local_trees') or []))")}"
CKPT_S="${CKPT_S:-600}"
# Node-local folder: $TMPDIR of PBS (PBS cluster: tmpfs). If it is not writable, stop instead of silently running on
# scratch: the concurrency (cycle plan, worker file threshold) assumes ~70 scratch files per reaction.
LOCAL_BASE="${TMPDIR:-/tmp}"
if [ -n "${LOCAL_TREES// /}" ]; then
    if ! { [ -d "$LOCAL_BASE" ] && [ -w "$LOCAL_BASE" ] && mkdir -p "$LOCAL_BASE/d1loc" 2>/dev/null; }; then
        echo "노드 로컬 폴더를 쓸 수 없다: $LOCAL_BASE (config run.local_trees=$LOCAL_TREES) — 돌리지 않는다" >&2
        exit 3
    fi
fi
PILOT="$REPO/D1_build/d1_autode_pilot"
# pilot_env.sh dies as soon as it is sourced if PILOT_DIR is unset (`${PILOT_DIR:?}`).
export PILOT_DIR="${PILOT_DIR:-$PILOT}"
JD="$SCRATCH/jobs/$JOB"
# Rerunning a harvested reaction (folder moved to the outbox and deleted) would run autodE again from the beginning,
# which is not allowed. The worker already drops it from the candidates; this is a second safeguard.
# The list is written by main_submit.sh cycle.
if [ -n "${Q:-}" ] && [ -f "$Q/harvested.list" ] && grep -qxF "$JOB" "$Q/harvested.list"; then
    echo "[$JOB] 이미 거두어 간 반응이다 ($Q/harvested.list) — 아무것도 돌리지 않는다" >&2
    exit 4
fi
mkdir -p "$JD"

export D1P_CONFIG="$CONFIG"
export D1P_MANIFEST="$MANIFEST"
export AUTODE_LOG_LEVEL="${AUTODE_LOG_LEVEL:-WARNING}"

log() { echo "[$(date +%H:%M:%S)] $JOB $*"; }

# ── Running one stage ──────────────────────────────────────────────────
# The environment comes from run_env.sh: it sources the repository's pilot_env.sh and redefines only run_stage
# (attempt record attempts.tsv) and run_sp (4 standalone fragments -> EDA order). s0_host.sh uses the same file.
# Without it run_stage is undefined and every stage silently breaks with rc=127, so stop here first.
RUN_ENV="${RUN_ENV:-$RUN_DIR/run_env.sh}"
if [ ! -f "$RUN_ENV" ]; then
    echo "run_env.sh 가 없다: $RUN_ENV" >&2
    echo "  저장소 $REPO 의 D1_build/d1_autode_pilot 내용을 확인할 것:" >&2
    ls "$PILOT" 2>&1 | sed 's/^/    /' >&2
    exit 3
fi
# shellcheck disable=SC1090
source "$RUN_ENV"
for fn in run_stage run_sp; do
    declare -F "$fn" >/dev/null || { echo "$RUN_ENV 가 $fn 을 정의하지 않는다" >&2; exit 3; }
done
# Core-count check, before the chain starts. On a mismatch, exit with code 1 and leave no marker.
# (reads cpus_per_task from the config, the same value as cfgget cpus_per_task)
CPT=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['cpus_per_task'])" 2>/dev/null)
[ "${SLURM_CPUS_PER_TASK:-0}" -eq "${CPT:-x}" ] 2>/dev/null || { echo "cores mismatch: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}"; exit 1; }

# pilot_env.sh hard-codes OMPI_MCA_btl=self,vader,tcp. On these nodes vader does not open because
# libxpmem.so.0 is missing, and when a requested component fails to open, parallel ORCA dies.
# Once a working combination has been found and recorded in nurion/mpi_btl.txt, it overrides the setting here.
if [ -f "$RUN_DIR/nurion/mpi_btl.txt" ]; then
    # shellcheck disable=SC1091
    . "$RUN_DIR/nurion/mpi_btl.txt"
    # An empty value means "not set" (OpenMPI chooses by itself).
    if [ -z "${OMPI_MCA_btl:-}" ]; then unset OMPI_MCA_btl; else export OMPI_MCA_btl; fi
    # op/avx can emit AVX-512BW code on KNL and raise SIGILL (see mpi_solve.pbs).
    [ -n "${OMPI_MCA_op:-}" ] && export OMPI_MCA_op
    [ -n "${EXTRA_LD:-}" ] && export LD_LIBRARY_PATH="$EXTRA_LD:${LD_LIBRARY_PATH:-}"
    export OMPI_MCA_btl_base_warn_component_unused=0
fi

stage_cmd() {
    case "$1" in
        ts)     echo "python $PILOT/run_ts.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        stereo) echo "python $RUN_DIR/stereo_check.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        ref)    echo "python $PILOT/make_reference.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        inputs) echo "python $PILOT/build_sp_inputs.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        sp)     echo "RUN_SP" ;;
        label)  echo "python $PILOT/assemble.py --job $JOB --config $CONFIG --manifest $MANIFEST" ;;
        *)      echo "" ;;
    esac
}

# Infrastructure-failure test (ts, ref): true only if .fail_<stage> starts with 'autodE exception',
# some *_orca.out in that stage folder (recursive) fails autodE's normal-termination rule (_orca_ok),
# and that file or autode.log contains 'error termination'. The test is orca_parse.infra_evidence
# (a verbatim copy of the repository's validation_report._orca_ok, compared with it on 99 trial-run ORCA outputs).
# sp is rerun once without this test (run_sp is idempotent and reruns only abnormal outputs).
is_infra_failure() {
    local st="$1" f="$JD/.fail_$st"
    [ -f "$f" ] || return 1
    case "$st" in
        sp) return 0 ;;
        ts|ref) ;;
        *) return 1 ;;
    esac
    grep -q '^autodE exception' "$f" || return 1
    "$PY" "$RUN_DIR/orca_parse.py" --infra "$JD/$st" >/dev/null 2>&1
}

# Return code after the rerun: success 0, ended in a scientific failure 10, infrastructure failure again 11
after_retry() {
    local st="$1"
    [ -f "$JD/.done_$st" ] && { log "$st 재실행 성공"; return 0; }
    if [ -f "$JD/.fail_$st" ] && [ "$st" != sp ] && ! grep -q '^autodE exception' "$JD/.fail_$st"; then
        log "$st 재실행이 과학적 실패로 끝남: $(head -c 160 "$JD/.fail_$st")"; return 10
    fi
    log "$st 재실행도 실패 (infra_fail)"; return 11
}

retry_once() {   # .fail_<st> -> .retry1_<st>, log it, run once more
    local st="$1" cmd="$2"
    log "$st: 인프라 실패로 판정 — 1회 재실행"
    mv "$JD/.fail_$st" "$JD/.retry1_$st" || { log "$st: .fail 이름을 바꾸지 못했다"; return 11; }
    {   echo "$(date -Is) $JOB $st"
        echo "  사유: $(head -c 300 "$JD/.retry1_$st")"
        echo "  노드: $(uname -n)"
        echo "  조치: §9.3 1회 재실행 ($( [ "$st" = sp ] && echo '비정상 출력만 다시' || echo 'autodE checkpoint 에서 이어 감'))"
    } >> "${RETRIES_LOG:-$RUN_DIR/RETRIES.md}"
    if [ "$cmd" = "RUN_SP" ]; then timed_sp; else run_stage "$JOB" "$st" $cmd; fi
    after_retry "$st"
}

# sp is also called through run_stage: the same code as for the other stages writes the sp rows of attempts.tsv
# and timing.tsv.
timed_sp() {
    local rc
    run_stage "$JOB" sp run_sp "$JOB"; rc=$?
    # When node-local, run_sp's marker is in $LOC. On success, .done_sp is moved only after all results are on
    # scratch (if the job were cut with the marker present but the results only in node memory, the next attempt
    # would skip SP and the label would break).
    if [ -n "$LOC" ] && [ -f "$LOC/.done_sp" ]; then
        local_stop_loop                                     # SP is done; keep checkpoints out of the copy-back
        sp_materialize || { log "sp: 결과를 /scratch 로 되돌리지 못해 완료로 적지 않는다"; rm -f "$LOC/.done_sp"; return 1; }
    fi
    sp_markers
    return $rc
}

retry_ok() {   # rerun candidate: enabled, not rerun yet, and the test says infrastructure failure
    [ "${RETRY_INFRA_ONCE:-1}" = 1 ] && [ ! -f "$JD/.retry1_$1" ] && is_infra_failure "$1"
}

# ── Node-local work folders ──────────────────────────────────────────────
LOC=""; CKPT_PID=""
use_local() {   # $1 stage: only stages listed in run.local_trees. The node-local folder was checked at startup.
    case " $LOCAL_TREES " in *" $1 "*) return 0 ;; esac
    return 1
}
ckpt_now() {    # $1 stage -> node-local tree as $JD/<stage>.tar (atomic rename); tar rc 1 (file changed) is fine
    local st=$1 rc part="$JD/.$1.tar.part.$BASHPID"   # loop (subshell) and final checkpoint never write the same file
    local ex=()
    [ "$st" = sp ] && ex=(--exclude='*.tmp' --exclude='*.tmp.*' --exclude='*.densities*' --exclude='*.gbw')
    tar -C "$LOC" -cf "$part" ${ex[@]+"${ex[@]}"} "$st" 2>>"$LOC/.ckpt.err"; rc=$?   # (bash 4.2: empty array + set -u)
    if [ $rc -le 1 ] && [ -s "$part" ] && mv "$part" "$JD/$st.tar"; then touch "$LOC/.ckpt_$st"; return 0; fi
    rm -f "$part"; log "$st: 체크포인트 실패 (tar rc=$rc)"; return 1
}
ckpt_loop() {   # every CKPT_S while the stage runs, only when the tree has changed
    local st=$1
    while sleep "$CKPT_S"; do
        [ -n "$(find "$LOC/$st/" -newer "$LOC/.ckpt_$st" -print -quit 2>/dev/null)" ] && ckpt_now "$st"
    done
}
local_begin() { # $1 stage: prepare the node-local tree and make $JD/<stage> a link pointing to it
    local st=$1 tarf="$JD/$1.tar" part
    LOC="$LOCAL_BASE/d1loc/$JOB"; mkdir -p "$LOC" || return 1
    if [ -L "$JD/$st" ]; then
        if [ "$(readlink "$JD/$st")" = "$LOC/$st" ] && [ -d "$LOC/$st" ]; then
            :                                                    # again within the same job (e.g. a rerun)
        else
            rm -f "$JD/$st"                                      # link left by another node or an earlier generation
        fi
    fi
    if [ ! -L "$JD/$st" ]; then
        rm -rf "${LOC:?}/$st"
        if [ -d "$JD/$st" ]; then
            # a real folder on scratch (a TS tree run without node-local storage, or SP inputs written by the inputs
            # stage): keep it as a tar first, then move it
            part="$JD/.$st.tar.part.$$"
            tar -C "$JD" -cf "$part" "$st" && mv "$part" "$tarf" || { rm -f "$part"; log "$st: /scratch 폴더를 tar 로 남기지 못했다"; return 1; }
            tar -C "$LOC" -xf "$tarf" || { log "$st: tar 를 노드에 풀지 못했다"; return 1; }
            rm -rf "${JD:?}/$st" || return 1
            log "$st: /scratch 폴더를 노드 로컬로 옮김 ($(tar -tf "$tarf" | wc -l) 항목)"
        elif [ -f "$tarf" ]; then
            tar -C "$LOC" -xf "$tarf" || { log "$st: 체크포인트 $tarf 를 풀지 못했다"; return 1; }
            log "$st: 체크포인트에서 이어 감 ($(tar -tf "$tarf" | wc -l) 항목)"
        else
            mkdir -p "$LOC/$st" || return 1
        fi
        [ -d "$LOC/$st" ] || mkdir -p "$LOC/$st" || return 1
        ln -s "$LOC/$st" "$JD/$st" || { log "$st: 링크를 만들지 못했다"; return 1; }
    fi
    touch "$LOC/.ckpt_$st"
    ckpt_loop "$st" & CKPT_PID=$!
    return 0
}
local_stop_loop() { [ -n "$CKPT_PID" ] && { kill "$CKPT_PID" 2>/dev/null; wait "$CKPT_PID" 2>/dev/null; CKPT_PID=""; }; return 0; }
local_end() {   # $1 stage: final checkpoint -> (TS) keep only the tar, (SP) move back to the real folder on scratch
    local st=$1
    local_stop_loop
    [ -L "$JD/$st" ] && [ -d "$LOC/$st" ] || return 0
    ckpt_now "$st" || return 1
    rm -f "$JD/.$st.tar.part."*                            # leftovers of the stopped loop (safe even if still written)
    if [ "$st" = ts ]; then
        # On a TS failure, record the ORCA scan for the engine_abnormal classification while the tree still exists
        # (it is gone at packing)
        if [ -f "$JD/.fail_ts" ] && [ ! -f "$JD/engine_scan.json" ]; then
            ( cd "$RUN_DIR" && "$PY" -c "import json,sys; import orca_parse as op; print(json.dumps(op.engine_scan(sys.argv[1])))" "$LOC/ts" ) \
                > "$JD/engine_scan.json.part" 2>/dev/null && [ -s "$JD/engine_scan.json.part" ] \
                && mv "$JD/engine_scan.json.part" "$JD/engine_scan.json" || rm -f "$JD/engine_scan.json.part"
        fi
        rm -f "$JD/ts" && rm -rf "${LOC:?}/ts"
    else
        sp_materialize || return 1
        sp_markers || return 1
    fi
    return 0
}
sp_materialize() {   # node-local SP folder -> real $JD/sp on scratch (no temp files); deletes node folder and sp.tar
    [ -L "$JD/sp" ] && [ -d "$LOC/sp" ] || return 0
    rm -rf "$JD/.sp.new"; mkdir -p "$JD/.sp.new" || return 1
    ( tar -C "$LOC/sp" -cf - --exclude='*.tmp' --exclude='*.tmp.*' --exclude='*.densities*' . | tar -C "$JD/.sp.new" -xf - ) \
        || { log "sp: 결과를 /scratch 로 되돌리지 못했다"; rm -rf "$JD/.sp.new"; return 1; }
    rm -f "$JD/sp" && mv "$JD/.sp.new" "$JD/sp" || return 1
    rm -f "$JD/sp.tar"; rm -rf "${LOC:?}/sp"
    log "sp: 결과를 /scratch 로 되돌림 ($(find "$JD/sp" -type f | wc -l) 파일)"
}
sp_markers() {       # run_sp writes its marker as ../.done_sp -> when node-local it lands in $LOC. Move it to $JD.
    local m
    for m in .fail_sp .done_sp; do
        [ -n "$LOC" ] && [ -f "$LOC/$m" ] && { mv -f "$LOC/$m" "$JD/$m" || return 1; }
    done
    return 0
}

run_one() {
    local st="$1" rc
    [ -f "$JD/.done_$st" ] && { log "$st: 이미 완료"; return 0; }
    if use_local "$st" && [ ! -f "$JD/.packed" ] && [ ! -f "$JD/archive.tgz" ]; then
        if ! local_begin "$st"; then
            local_stop_loop; log "$st: 노드 로컬 작업 폴더를 준비하지 못했다"; return 12
        fi
        run_one_inner "$st"; rc=$?
        if ! local_end "$st"; then
            log "$st: 노드 로컬 작업 폴더를 /scratch 로 정리하지 못했다"; [ "$rc" -eq 0 ] && rc=12
        fi
        return $rc
    fi
    run_one_inner "$st"
}

run_one_inner() {
    local st="$1" cmd
    [ -f "$JD/.done_$st" ] && { log "$st: 이미 완료"; return 0; }
    cmd="$(stage_cmd "$st")"
    [ -n "$cmd" ] || { log "$st: 알 수 없는 단계"; return 2; }
    if [ -f "$JD/.fail_$st" ]; then
        # an earlier run may have written the failure and been cut before the rerun test -> same test on re-entry
        if retry_ok "$st"; then retry_once "$st" "$cmd"; return $?; fi
        if [ -f "$JD/.retry1_$st" ]; then
            log "$st: 이미 재실행했고 실패 기록이 있다"; after_retry "$st"; return $?
        fi
        log "$st: 이미 실패 기록 — 중단"; return 10
    fi
    # The reaction is packed but has no marker for this stage: the subfolders were archived and deleted, so running
    # here would rerun autodE from the beginning. Do nothing and leave it for manual inspection.
    if [ -f "$JD/.packed" ] || [ -f "$JD/archive.tgz" ]; then
        log "$st: 정리된 반응인데 단계 표시가 없다 — 돌리지 않는다 (손으로 볼 것)"; return 4
    fi
    export AUTODE_LOG_FILE="$JD/$st/autode.log"; mkdir -p "$JD/$st"
    log "$st 시작"
    if [ "$cmd" = "RUN_SP" ]; then
        timed_sp; rc=$?
    else
        run_stage "$JOB" "$st" $cmd ; rc=$?
    fi
    if [ -f "$JD/.done_$st" ]; then log "$st 완료"; return 0; fi
    if [ -f "$JD/.fail_$st" ]; then
        if retry_ok "$st"; then retry_once "$st" "$cmd"; return $?; fi
        # re-entered after being cut during the rerun: this failure is the result of the rerun
        if [ -f "$JD/.retry1_$st" ]; then after_retry "$st"; return $?; fi
        log "$st 실패(과학적): $(head -c 160 "$JD/.fail_$st")"; return 10
    fi
    log "$st: done/fail 표시가 없다 (rc=$rc) — pipeline 오류"; return 12
}

# ── Chain ─────────────────────────────────────────────────────────────
IFS=';' read -r -a LIST <<< "$STAGES"
for st in "${LIST[@]}"; do
    run_one "$st"; rc=$?
    case $rc in
        0)  ;;                                  # next stage
        10) exit 0 ;;                           # scientific failure, counted as a normal exit
        4)  exit 4 ;;                           # packed reaction with a missing marker, not run
        *)  exit 1 ;;                           # infrastructure/pipeline failure
    esac
done
log "사슬 완료"
exit 0
