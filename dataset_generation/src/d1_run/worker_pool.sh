#!/bin/bash
# =====================================================================
# worker_pool.sh — work pool of the DFT run (stage 1), PBS version, generation mode.
#
#   One PBS job = one KNL node (68 cores). Inside it SLOTS slots each run the work pool.
#   One slot = one reaction, NC cores per reaction (→ SLURM_CPUS_PER_TASK → autodE n_cores).
#   Not called directly: nurion/worker.pbs calls it, and main_submit.sh submits worker.pbs.
#
# Generation mode
#   - Workers submit nothing. When all jobs of one generation (48 h wall clock) have ended, main_submit.sh cycle
#     is run on the login node: tidy the previous generation → harvest finished reactions (outbox)
#     → resubmit only the unfinished ones.
#   - A reaction cut at 48 h keeps its claim. cycle records it in the attempt log (attempts) and removes the claim.
#     When the next generation claims the reaction again, autodE skips finished calculations and continues.
#
# Base: the validated single-task worker of the validation runs (Slurm cluster, one task per job).
#   claim_is_stale · try_claim · heartbeat are taken from it unchanged. Additions:
#   - heartbeat: stops by itself when its slot (subshell) dies (otherwise a heartbeat left alone would keep
#     refreshing owner and the claim would never become stale). It also writes progress (.progress) every
#     PROGRESS_EVERY_S.
#   - squeue → qstat (PBS). The list of live jobs is trusted only if it contains this job, as in the base worker.
#   - SLOTS slots per job. The owner file holds "jobID slot node time" (same column order as the base worker).
#   - Candidates are filtered by reading the done/failed/parked/claims lists and harvested.list once each.
#     The new-claim step never touches a task someone already holds (prevents a metadata storm).
#   - If a worker dies inside a generation (node failure · qdel), its heartbeat (workers/<job>.alive) stops.
#     Only then does the "takeover step" take over that worker's claims. Takeover comes before the thresholds,
#     so dead claims cannot fill the cap and stall everything (takeover does not raise the in-progress count).
#   - Thresholds for a new claim: (1) number of claims < max_inflight
#                       (2) files on the shared scratch: current usage + (reactions in progress + 1) × the share
#                           one reaction can still add < limit × QUOTA_FILES_FRAC. Same for capacity
#                           (limit × QUOTA_KB_FRAC). An 'all' generation (max_inflight = 10^6) already reserved
#                           the share of every reaction in its plan, so only current usage + one share is checked.
#     In the run of the earlier development dataset, 5,200 concurrent tasks hit the 1-million-file limit and died with EDQUOT.
#   - A finished task (rc=0) is checked and tidied by pack_job.sh (gbw deleted, the rest archived), then marked done.
#   - Interim checks: aggregate_run.py --interim after 300 finished tasks, then every 2,000.
#     If a check fails it is not marked done and is retried later (3 failures of the same check → STOP).
#   - long pool (POOL=long, long queue 120 h): TASKS = $Q/long/tasks.csv (largest molecules + parked). The normal
#     pool skips that list ($Q/long.list) and parked. The two pools cannot hold the same reaction (shared claims).
#   - STOP: claim no new tasks. STOP_NOW: also stop running calculations and exit (claims kept → next generation).
#   - Circuit breakers: a slot with 3 consecutive rc≠0 stops. 3 rc≠0 on one node stop the node.
#     If failed ≥ 50 overall and > 20% of finished tasks, $Q/STOP is written (to protect resources).
#   - Logs go straight to $Q/log/worker.<job number>.log (PBS copies stdout only when the job ends).
# =====================================================================
set -uo pipefail

RUN_DIR=${RUN_DIR:-/path/to/scratch/d1_run}
CONFIG=${CONFIG:-$RUN_DIR/config_run.yaml}
MANIFEST=${MANIFEST:-$RUN_DIR/d1_manifest.csv}
TASKS=${TASKS:-$RUN_DIR/tasks.csv}
SLOTS=${SLOTS:-16}
NC=${NC:-4}
WALL_H=${WALL_H:-48}
GEN=${GEN:-0}                            # generation number (given by cycle)
POOL=${POOL:-normal}                     # normal (normal queue, generation mode) · long (long queue 120 h, long list only)
SIZE_MIN=${SIZE_MIN:-0}                  # n_heavy range handled by this job (cycle splits the work by size)
SIZE_MAX=${SIZE_MAX:-999}
RUN_TASK=${RUN_TASK:-$RUN_DIR/run_task.sh}
PACK=${PACK:-$RUN_DIR/pack_job.sh}
QSTAT=${QSTAT:-qstat}                    # replaced by a fake in tests
LFS=${LFS:-lfs}
PYBIN=${D1_PY:-python3}

cfgget() { "$PYBIN" -c "import yaml,sys; c=yaml.safe_load(open('$CONFIG')); v=c$1; print(v if v is not None else '')"; }
SCRATCH=${SCRATCH_OVERRIDE:-$(cfgget "['scratch']")}
[ -n "$SCRATCH" ] || { echo "config 에서 scratch 를 못 읽었다"; exit 2; }
# Passed explicitly so that all child processes (run_task.sh, pack_job.sh, aggregate_run.py) see the **same**
# reaction folders.
export D1P_CONFIG="$CONFIG" SCRATCH_OVERRIDE="$SCRATCH" SCRATCH_DIR="$SCRATCH"
RESULTS_DIR=${RESULTS_DIR:-$RUN_DIR/results}
export Q=${Q:-$SCRATCH/queue}
mkdir -p "$Q/claims" "$Q/done" "$Q/failed" "$Q/log" "$Q/interim" "$Q/pack_failed" "$Q/attempts" \
         "$Q/parked" "$Q/workers" || exit 2

JOB_ID=${PBS_JOBID:-manual-$$}
JOB_NUM=${JOB_ID%%.*}                     # compare by number even if qstat (<id>.pbs) and the environment variable differ
exec >> "$Q/log/worker.$JOB_NUM.log" 2>&1
TMPW=${TMPDIR:-/tmp}/d1w.$JOB_NUM        # per-slot temporary files stay node-local (saves files on the shared scratch)
mkdir -p "$TMPW" || exit 2
ME=${USER:-$(id -un)}
NODE=$(hostname -s 2>/dev/null || uname -n)
JOB_START=$(date +%s)
WALL_S=$(( WALL_H * 3600 ))
DEADLINE=$(( JOB_START + WALL_S ))
SAFETY_H=${SAFETY_H:-$(cfgget "['run']['worker_safety_h']")}
SAFETY_S=$(awk -v h="${SAFETY_H:-2}" 'BEGIN{printf "%d", h*3600}')
HEARTBEAT_S=${HEARTBEAT_S:-120}          # value of the base worker
STALE_AGE_S=${STALE_AGE_S:-900}          # value of the base worker
EMPTY_OWNER_AGE_S=${EMPTY_OWNER_AGE_S:-$((6*3600))}
MARKER_AGE_S=${MARKER_AGE_S:-7200}
QUOTA_FILES_FRAC=${QUOTA_FILES_FRAC:-0.85}
QUOTA_KB_FRAC=${QUOTA_KB_FRAC:-0.85}
ROW_GROWTH_FILES=${ROW_GROWTH_FILES:-$(cfgget "['run'].get('row_growth_files', 1300)")}   # number of files one reaction can still add
QUOTA_WAIT_S=${QUOTA_WAIT_S:-600}
QUOTA_CACHE_S=${QUOTA_CACHE_S:-300}     # interval for re-reading lfs quota (per slot)
IDLE_WAIT_S=${IDLE_WAIT_S:-600}          # re-check interval when there is nothing to claim
IDLE_TRIES=${IDLE_TRIES:-$(( (STALE_AGE_S + 120 + IDLE_WAIT_S - 1) / IDLE_WAIT_S ))}   # extra waits when the whole node is idle
PROGRESS_EVERY_S=${PROGRESS_EVERY_S:-600}    # interval for writing progress (.progress) in the reaction folder
WATCH_S=${WATCH_S:-120}                 # interval for the heartbeat (workers/<job>.alive) and node-state log
INTERIM_FIRST=${INTERIM_FIRST:-300}; INTERIM_EVERY=${INTERIM_EVERY:-2000}    # interim checks (finished tasks)
SPEED=${SPEED:-1}                       # speed of this node (KNL = 1, SKL ≈ 5.5 — config run.skl_pool.speed)
PRED_MARGIN=${PRED_MARGIN:-$(cfgget "['run'].get('pred_margin', 1.3)")}   # do not claim if pred_h / SPEED × this > time left
INTERIM_EARLY=${INTERIM_EARLY:-10}      # one initial check after 10 finished tasks (0 = off)
INTERIM_LOCK_STALE_S=${INTERIM_LOCK_STALE_S:-10800}
INTERIM_WAIT_S=${INTERIM_WAIT_S:-900}; INTERIM_POLL_S=${INTERIM_POLL_S:-20}
KILL_GRACE_S=${KILL_GRACE_S:-60}

log() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- base worker v5 functions (squeue → qstat)
alive_jobs() {   # my job numbers (any state: Q R H E … all count as alive)
    "$QSTAT" -u "$ME" 2>/dev/null | awk '$1 ~ /^[0-9]+/ {sub(/\..*/, "", $1); sub(/\[.*/, "", $1); print $1}'
}
claim_is_stale() {
    local c=$1 own=$2 ref age alive
    ref="$c/owner"; [ -f "$ref" ] || ref="$c"
    age=$(( $(date +%s) - $(stat -c %Y "$ref" 2>/dev/null || date +%s) ))
    [ "$age" -ge "$STALE_AGE_S" ] || return 1
    [ -n "$own" ] || [ "$age" -ge "$EMPTY_OWNER_AGE_S" ] || return 1
    alive=$(alive_jobs) || return 1
    echo "$alive" | grep -qxF "$JOB_NUM" || return 1          # do not trust the list if this job is not in it
    if [ -n "$own" ] && echo "$alive" | grep -qxF "${own%%.*}"; then return 1; fi
    return 0
}
try_claim() {    # 0 on success. After taking over an abandoned claim, TOOK_OVER="<old owner> <old heartbeat time>"
    local c=$1 own mt m omt
    TOOK_OVER=""
    mkdir "$c" 2>/dev/null && return 0
    [ -d "$c" ] || return 1
    own=$(awk '{print $1}' "$c/owner" 2>/dev/null)
    mt=$(stat -c %Y "$c" 2>/dev/null) || return 1
    omt=$(stat -c %Y "$c/owner" 2>/dev/null || echo "$mt")
    claim_is_stale "$c" "$own" || return 1
    m="$c.takeover.${own:-none}.$mt"
    if ! mkdir "$m" 2>/dev/null; then
        if [ $(( $(date +%s) - $(stat -c %Y "$m" 2>/dev/null || date +%s) )) -ge $MARKER_AGE_S ]; then
            rmdir "$m" 2>/dev/null
        fi
        return 1
    fi
    if [ "$(awk '{print $1}' "$c/owner" 2>/dev/null)" != "$own" ] || \
       [ "$(stat -c %Y "$c" 2>/dev/null)" != "$mt" ]; then
        rmdir "$m" 2>/dev/null; return 1
    fi
    log "  stale claim 인계: $(basename "$c") (owner ${own:-none})"
    if ! rm -rf "$c" || ! mkdir "$c" 2>/dev/null; then
        rmdir "$m" 2>/dev/null; return 1
    fi
    TOOK_OVER="${own:-none} $omt"
}
heartbeat() {    # $1 = claim folder, $2 = reaction folder (progress every PROGRESS_EVERY_S), $3 = PID of the slot holding it
    local sp= n=0 every=$(( PROGRESS_EVERY_S / HEARTBEAT_S ))
    [ "$every" -ge 1 ] || every=1
    trap '[ -n "$sp" ] && kill $sp 2>/dev/null; exit 0' TERM
    while :; do
        sleep "$HEARTBEAT_S" & sp=$!
        wait $sp
        # if the slot died, stop the heartbeat too — otherwise an orphaned claim looks 'alive' and nobody can take it over
        [ -n "${3:-}" ] && ! kill -0 "$3" 2>/dev/null && exit 0
        touch -c "$1/owner" 2>/dev/null
        n=$((n+1)); [ $((n % every)) -eq 0 ] && progress_note "$2"
    done
}
# ---------------------------------------------------------------- end of the base worker functions

# Progress of a reaction = number of finished calculations (counted, not timed: SP's ORCA keeps rewriting .out).
#   finished stages × 100000 + *.out in the TS·ref trees (autodE moves only finished outputs into the tree;
#   ts/ may be a node-local link) + SP outputs that terminated normally. One line is appended each time
#   ("time value"). cycle compares the first and the last line within an attempt.
progress_note() {
    local jd=$1 d o s f
    [ -d "$jd" ] || return 0
    d=$(find "$jd" -maxdepth 1 -name '.done_*' 2>/dev/null | wc -l)
    o=$(find "$jd/ts/" "$jd/ref/" -name '*.out' 2>/dev/null | wc -l)
    s=0
    for f in "$jd"/sp/*.out; do
        [ -f "$f" ] && tail -c 400 "$f" 2>/dev/null | grep -q 'TERMINATED NORMALLY' && s=$((s+1))
    done
    echo "$(date +%s) $(( d * 100000 + o + s ))" >> "$jd/.progress" 2>/dev/null
    return 0
}

n_entries() { find "$1" -mindepth 1 -maxdepth 1 -name 'T*' ! -name '*.takeover.*' 2>/dev/null | wc -l; }

# Quota of the shared scratch (cached for QUOTA_CACHE_S, default 5 min). If lfs does not work on the compute node,
# the value cycle wrote on the login node ($Q/quota.txt, at most 72 h old) is used. If neither exists, nothing is
# claimed — fail on the safe side.
QCACHE_T=0; QCACHE_OK=0; QCACHE_MSG=""; Q_F=0; Q_FL=0; Q_KB=0; Q_KBL=0; Q_SRC=""
quota_read() {
    local now line kb kbl f fl t src cf="$TMPW/quota.cache" age
    now=$(date +%s)
    [ $(( now - QCACHE_T )) -lt "$QUOTA_CACHE_S" ] && return $(( QCACHE_OK ? 0 : 1 ))
    QCACHE_T=$now
    # Slots on the same node share one reading: lfs quota once per node per QUOTA_CACHE_S (so that a generation
    # starting 11,600 slots at once does not query the quota server thousands of times)
    if [ -f "$cf" ]; then
        age=$(( now - $(stat -c %Y "$cf" 2>/dev/null || echo 0) ))
        if [ "$age" -lt "$QUOTA_CACHE_S" ] && read -r f fl kb kbl src < "$cf" \
           && [[ "${f:-}" =~ ^[0-9]+$ && "${fl:-}" =~ ^[0-9]+$ && "${kb:-}" =~ ^[0-9]+$ && "${kbl:-}" =~ ^[0-9]+$ ]] \
           && [ "$fl" -gt 0 ] && [ "$kbl" -gt 0 ]; then
            Q_F=$f; Q_FL=$fl; Q_KB=$kb; Q_KBL=$kbl; Q_SRC="$src·노드 공유 ${age}s 전"; QCACHE_OK=1; return 0
        fi
    fi
    line=$("$LFS" quota -u "$ME" /scratch 2>/dev/null | awk '$1=="/scratch"{print; exit} NF==1 && $1=="/scratch"{getline; print "/scratch " $0; exit}')
    # If an OST does not answer, lfs wraps numbers in [ ] (lower bounds). Using them as they are is safe for the thresholds.
    read -r _ kb _ kbl _ f _ fl _ <<< "$(echo "$line" | tr -d '*[]')"
    if [[ "${kb:-}" =~ ^[0-9]+$ && "${kbl:-}" =~ ^[0-9]+$ && "${f:-}" =~ ^[0-9]+$ && "${fl:-}" =~ ^[0-9]+$ ]] && [ "$fl" -gt 0 ] && [ "$kbl" -gt 0 ]; then
        Q_F=$f; Q_FL=$fl; Q_KB=$kb; Q_KBL=$kbl; Q_SRC="lfs"; QCACHE_OK=1
        echo "$f $fl $kb $kbl lfs" > "$cf.$BASHPID" 2>/dev/null && mv "$cf.$BASHPID" "$cf" 2>/dev/null
        return 0
    fi
    if [ -f "$Q/quota.txt" ] && read -r f fl kb kbl t < "$Q/quota.txt" && [[ "${t:-}" =~ ^[0-9]+$ ]] \
       && [ $(( now - t )) -lt 259200 ] && [[ "$f" =~ ^[0-9]+$ && "$fl" =~ ^[0-9]+$ && "$kb" =~ ^[0-9]+$ && "$kbl" =~ ^[0-9]+$ ]] \
       && [ "$fl" -gt 0 ] && [ "$kbl" -gt 0 ]; then
        Q_F=$f; Q_FL=$fl; Q_KB=$kb; Q_KBL=$kbl; Q_SRC="quota.txt($(( (now - t) / 3600 ))h 전)"; QCACHE_OK=1
        echo "$f $fl $kb $kbl quota.txt" > "$cf.$BASHPID" 2>/dev/null && mv "$cf.$BASHPID" "$cf" 2>/dev/null
        return 0
    fi
    QCACHE_OK=0; QCACHE_MSG="lfs quota 를 읽지 못했고 quota.txt 도 없다/오래됐다: '$line'"; return 1
}
ALL_CAP=1000000   # max_inflight that cycle_tools plan writes for an 'all' generation (all remaining at once) (= 10**6)
quota_ok() {   # $1 = claims now in progress, $2 = concurrency cap (max_inflight)
    quota_read || return 1
    local proj how
    if [ "${2:-0}" -ge "$ALL_CAP" ]; then
        # 'all' generation: when cycle planned it, the per-reaction share was already reserved for every remaining
        # reaction ('all' only if usage + reactions × share ≤ limit × fraction). Files already made by reactions in
        # progress are in Q_F, so adding (in progress + 1) × share again would count them twice — with 11,600 tasks
        # starting at once the last ~900 slots (largest molecules) would wait idle. Check actual usage + one share.
        proj=$(( Q_F + ROW_GROWTH_FILES )); how="새 반응 1×$ROW_GROWTH_FILES (all 세대: 진행 중 반응 몫은 계획이 잡아 둠)"
    else
        proj=$(( Q_F + ($1 + 1) * ROW_GROWTH_FILES )); how="(진행 $1+1)×$ROW_GROWTH_FILES"
    fi
    if awk -v a="$proj" -v b="$Q_FL" -v r="$QUOTA_FILES_FRAC" 'BEGIN{exit !(a > b*r)}'; then
        QCACHE_MSG="파일 $Q_F + $how = $proj > $Q_FL×$QUOTA_FILES_FRAC [$Q_SRC]"; return 1
    fi
    if awk -v a="$Q_KB" -v b="$Q_KBL" -v r="$QUOTA_KB_FRAC" 'BEGIN{exit !(a > b*r)}'; then
        QCACHE_MSG="용량 $Q_KB / $Q_KBL KB > $QUOTA_KB_FRAC [$Q_SRC]"; return 1
    fi
    QCACHE_MSG="파일 $Q_F / $Q_FL [$Q_SRC]"; return 0
}

max_inflight() { local v; v=$(cat "$Q/max_inflight" 2>/dev/null); [[ "$v" =~ ^[0-9]+$ ]] && echo "$v" || echo 0; }

# Candidate tasks for this job (priority order = tasks.csv order). Excludes done/failed/parked/harvested tasks and
# those this slot has already tried.
# Output: "task_id job_id stages claimed(0/1)"
candidates() {   # $1 = file listing the tasks this slot has already tried
    # The normal pool skips parked reactions (not finishing within 48 h) and the long list (long-queue reactions).
    # For the long pool TASKS is the long list itself, and it also takes parked reactions.
    local tried=$1
    awk -F, -v smin="$SIZE_MIN" -v smax="$SIZE_MAX" -v qd="$Q" -v tried="$tried" -v nh="$Q/n_heavy.tsv" \
        -v hv="$Q/harvested.list" -v pool="$POOL" -v ll="$Q/long.list" -v sl="$Q/skl.list" -v mp="$(cat "$Q/max_priority" 2>/dev/null)" -v lp="$(cat "$Q/long_prio" 2>/dev/null)" \
        -v remh="$(( (DEADLINE - SAFETY_S - $(date +%s)) / 60 ))" -v spd="$SPEED" -v mg="$PRED_MARGIN" '
        BEGIN {
            while ((("ls " qd "/done")   | getline x) > 0) skip[x] = 1
            while ((("ls " qd "/failed") | getline x) > 0) skip[x] = 1
            if (pool != "long") {
                while ((("ls " qd "/parked") | getline x) > 0) skip[x] = 1
                while ((getline x < ll) > 0) skip[x] = 1
            }
            if (pool != "skl")
                while ((getline x < sl) > 0) skip[x] = 1               # SKL 풀(norm_skl)이 맡은 가장 큰 행
            while ((getline x < hv) > 0) skip[x] = 1
            while ((("ls " qd "/claims") | getline x) > 0) if (x !~ /\.takeover\./) held[x] = 1
            while ((getline x < tried) > 0) skip[x] = 1
            while ((getline x < nh) > 0) { split(x, a, "\t"); heavy[a[1]] = a[2] + 0 }
        }
        NR > 1 {
            t = $1; if (t in skip) next
            if (mp ~ /^[0-9]+$/ && ($3 + 0) > (mp + 0)) next     # FIX1 §9: 보류 판정 전의 우선순위 2·3
            if (pool != "long" && lp ~ /^[0-9]+$/ && ($3 + 0) == (lp + 0)) next   # long 전용 우선순위 (run.long_priority)
            if (($8 + 0) > 0 && ($8 / spd) * mg * 60 > remh) next  # 남은 시간 안에 못 끝낼 행은 잡지 않는다 (pred_h, 분 단위)
            h = (($5) in heavy) ? heavy[$5] : -1
            if (h >= 0 && (h < smin || h > smax)) next
            print t, $5, $6, ((t in held) ? 1 : 0)
        }' "$TASKS"
}

# Workers whose heartbeat stopped in this generation (a worker that ends normally removes its .alive). Workers whose
# claims in this size range were all taken over already (.cleared.<range>) are left out.
# The slots of a node share one lookup for DEAD_CACHE_S (default STALE_AGE_S/3, at most 300 s): if thousands of idle
# slots each stat hundreds of .alive files every 10 min, the metadata server of the shared scratch gets thousands of
# requests per second.
DEAD_CACHE_S=${DEAD_CACHE_S:-$(( STALE_AGE_S / 3 < 300 ? STALE_AGE_S / 3 : 300 ))}
dead_workers() {
    local d cf="$TMPW/dead.cache" now part="$TMPW/dead.cache.$BASHPID"   # ($BASHPID differs inside a pipe — set it beforehand)
    now=$(date +%s)
    if [ ! -f "$cf" ] || [ $(( now - $(stat -c %Y "$cf" 2>/dev/null || echo 0) )) -ge "$DEAD_CACHE_S" ]; then
        find "$Q/workers" -maxdepth 1 -name '*.alive' ! -newermt "@$(( now - STALE_AGE_S ))" -printf '%f\n' 2>/dev/null \
            | sed 's/\.alive$//' > "$part" && mv "$part" "$cf"
        rm -f "$part"
    fi
    [ -f "$cf" ] || return 0
    while read -r d; do
        [ -n "$d" ] && [ "$d" != "$JOB_NUM" ] || continue
        [ -e "$Q/workers/$d.cleared.$SIZE_MIN-$SIZE_MAX" ] || echo "$d"
    done < "$cf"
}

# Next task: 0 = TID·JOB·STAGES filled · 1 = nothing to claim · 2 = blocked by a threshold (GATE_MSG)
HELD_N=0; GATE_MSG=""
next_task() {
    local cands t j s h dead d own
    cands=$(candidates "$TRIED_F")
    HELD_N=$(echo "$cands" | awk '$4==1' | grep -c . || true)
    # 1) takeover: only when there are dead workers. Done before the thresholds.
    dead=$(dead_workers)
    if [ -n "$dead" ] && [ "$HELD_N" -gt 0 ]; then
        local theirs left
        theirs=$(for d in $dead; do cat "$Q/workers/$d.claims" 2>/dev/null; done | sort -u)
        left=""
        while read -r t j s h; do
            [ "$h" = 1 ] || continue
            echo "$theirs" | grep -qxF "$t" || continue
            own=$(awk '{print $1}' "$Q/claims/$t/owner" 2>/dev/null); own=${own%%.*}
            echo "$dead" | grep -qxF "$own" || continue                 # already taken over by another live worker
            left="$left $own"
            if try_claim "$Q/claims/$t"; then TID=$t; JOB=$j; STAGES=$s; return 0; fi
        done <<< "$cands"
        for d in $dead; do                                                # no more claims of that worker in this range
            case " $left " in *" $d "*) ;; *) touch "$Q/workers/$d.cleared.$SIZE_MIN-$SIZE_MAX" ;; esac
        done
    fi
    # 2) thresholds (only for newly added in-progress reactions)
    local cap n; cap=$(max_inflight); n=$(n_entries "$Q/claims")
    if [ "$cap" -le 0 ]; then GATE_MSG="max_inflight=$cap"; return 2; fi
    if [ "$n" -ge "$cap" ]; then GATE_MSG="claims $n / 상한 $cap"; return 2; fi
    quota_ok "$n" "$cap" || { GATE_MSG=$QCACHE_MSG; return 2; }
    # 3) new claim: only unclaimed tasks, in priority order
    while read -r t j s h; do
        [ "$h" = 0 ] || continue
        if mkdir "$Q/claims/$t" 2>/dev/null; then TID=$t; JOB=$j; STAGES=$s; NEW_CLAIM_N=$n; NEW_CLAIM_CAP=$cap; return 0; fi
    done <<< "$cands"
    return 1
}

maybe_interim() {   # interim check; on failure it is not marked done (retried later). 3 failures of one check → STOP.
    # Only one check runs at a time (one lock: interim/running). If it is held, the next finishing task looks again.
    # First comes the initial check (after INTERIM_EARLY=10 finished tasks, named early10), handled the same way.
    local total thr lock rc nf age name
    total=$(( $(n_entries "$Q/done") + $(n_entries "$Q/failed") ))
    lock="$Q/interim/running"
    for thr in $( [ "${INTERIM_EARLY:-0}" -gt 0 ] && echo "early$INTERIM_EARLY"; seq "$INTERIM_FIRST" "$INTERIM_EVERY" "$total" 2>/dev/null ); do
        case "$thr" in early*) [ "$total" -ge "$INTERIM_EARLY" ] || continue ;; esac
        if [ ! -e "$Q/interim/$thr.done" ]; then
            if ! mkdir "$lock" 2>/dev/null; then
                age=$(( $(date +%s) - $(stat -c %Y "$lock" 2>/dev/null || date +%s) ))
                if [ "$age" -ge "$INTERIM_LOCK_STALE_S" ] && mv "$lock" "$lock.stale.$$" 2>/dev/null && mkdir "$lock" 2>/dev/null; then
                    log "  중간 점검: 오래된 잠금(${age}s, $(cat "$lock.stale.$$/owner" 2>/dev/null))을 넘겨받음"
                    rm -rf "$lock.stale.$$"
                else
                    return 0
                fi
            fi
            echo "$JOB_ID $NODE $(date +%s) thr=$thr" > "$lock/owner"
            if [ -e "$Q/interim/$thr.done" ]; then rm -rf "$lock"; continue; fi
            log "  중간 점검: 끝난 작업 $total ≥ $thr"
            case "$thr" in
                early*) ( cd "$RUN_DIR" && "$PYBIN" aggregate_run.py --initial "$INTERIM_EARLY" --config "$CONFIG" \
                              --manifest "$MANIFEST" --queue "$Q" --out "$RESULTS_DIR" ) >> "$Q/log/interim_$thr.log" 2>&1 ;;
                *)      ( cd "$RUN_DIR" && "$PYBIN" aggregate_run.py --interim --threshold "$thr" --first "$INTERIM_FIRST" \
                              --every "$INTERIM_EVERY" --config "$CONFIG" \
                              --manifest "$MANIFEST" --queue "$Q" --out "$RESULTS_DIR" ) >> "$Q/log/interim_$thr.log" 2>&1 ;;
            esac
            rc=$?
            if [ $rc -eq 0 ]; then
                touch "$Q/interim/$thr.done"
            else
                nf=$(( $(cat "$Q/interim/$thr.fails" 2>/dev/null || echo 0) + 1 )); echo "$nf" > "$Q/interim/$thr.fails"
                log "  중간 점검 $thr 실패 (rc=$rc, ${nf}번째) — $Q/log/interim_$thr.log"
                if [ "$nf" -ge 3 ] && [ ! -f "$Q/STOP" ]; then
                    echo "중간 점검 $thr 이 3번 실패했다 — $Q/log/interim_$thr.log ($(date -Is), $JOB_ID)" > "$Q/STOP"
                fi
            fi
            rm -rf "$lock"
            [ -f "$Q/STOP" ] && log "  STOP: $(head -3 "$Q/STOP" | tr '\n' ' ')"
        fi
    done
}

interim_pending() {   # is an interim check due by the finished count but not done yet? (3-time failures: STOP handles them)
    local total thr nf
    total=$(( $(n_entries "$Q/done") + $(n_entries "$Q/failed") ))
    for thr in $( [ "${INTERIM_EARLY:-0}" -gt 0 ] && [ "$total" -ge "${INTERIM_EARLY:-0}" ] && echo "early$INTERIM_EARLY"; seq "$INTERIM_FIRST" "$INTERIM_EVERY" "$total" 2>/dev/null ); do
        nf=$(cat "$Q/interim/$thr.fails" 2>/dev/null || echo 0)
        [ ! -e "$Q/interim/$thr.done" ] && [ "${nf:-0}" -lt 3 ] && return 0
    done
    return 1
}
maybe_interim_final() {   # before a slot exits: if checks are pending, wait for another slot's check, then run them
    local t0; t0=$(date +%s)
    while interim_pending; do
        [ -f "$Q/STOP" ] && return 0
        maybe_interim
        interim_pending || return 0
        [ $(( $(date +%s) - t0 )) -ge "$INTERIM_WAIT_S" ] && { log "  중간 점검을 ${INTERIM_WAIT_S}s 기다렸지만 끝나지 않았다 — cycle 이 한다"; return 0; }
        sleep "$INTERIM_POLL_S"
    done
}

breaker_check() {   # global circuit breaker to protect resources
    local d f
    d=$(n_entries "$Q/done"); f=$(n_entries "$Q/failed")
    if [ "$f" -ge 50 ] && awk -v f="$f" -v d="$d" 'BEGIN{exit !(f > 0.2*(f+d))}'; then
        [ -f "$Q/STOP" ] || echo "차단기: failed $f / 끝남 $((d+f)) > 20% ($(date -Is), $JOB_ID $NODE)" > "$Q/STOP"
    fi
}

attempt() { local t=$1; shift; echo "$* gen=$GEN job=$JOB_NUM t=$(date +%s)" >> "$Q/attempts/$t"; }   # $1 = TID, rest = text

slot_loop() {
    local IDX=$1 TRIED_F="$TMPW/tried.$1" consec=0 processed=0 idle=0 TID JOB STAGES
    local SLOT_PID=$BASHPID    # PID of this slot (subshell), taken beforehand: in '... "$BASHPID" &' it would expand
                               # in the child to the child itself
    : > "$TRIED_F"; echo 0 > "$TMPW/busy.$IDX"
    export SLURM_CPUS_PER_TASK=$NC     # read by pilot_common.n_cores() of the repository
    while :; do
        [ -f "$Q/STOP_NOW" ] && { log "[칸$IDX] STOP_NOW — 끝"; break; }
        [ -f "$Q/STOP" ] && { log "[칸$IDX] STOP — claim 하지 않음: $(head -1 "$Q/STOP")"; break; }
        local remain=$(( DEADLINE - $(date +%s) ))
        [ $remain -lt $SAFETY_S ] && { log "[칸$IDX] 벽시계 ${remain}s 남음 < ${SAFETY_S}s — 새 작업을 잡지 않음"; break; }
        [ $consec -ge 3 ] && { log "[칸$IDX] 연속 3건 rc≠0 — 이 칸을 멈춤"; break; }
        if [ "$(cat "$TMPW"/fail.* 2>/dev/null | wc -l)" -ge 3 ]; then
            log "[칸$IDX] 이 노드에서 rc≠0 이 3건 — 노드 차단 ($NODE)"
            echo "$JOB_ID $(date -Is)" > "$Q/log/badnode.$NODE"; break
        fi
        TID=""; TOOK_OVER=""; NEW_CLAIM_N=""; NEW_CLAIM_CAP=""
        next_task; local nt=$?
        if [ $nt -eq 2 ]; then
            log "[칸$IDX] 대기: $GATE_MSG"; sleep "$QUOTA_WAIT_S"; continue
        fi
        if [ $nt -ne 0 ]; then
            # Nothing to claim. If only claims of live workers remain, wait so they can be taken over if that worker
            # dies. Keep waiting while another slot on this node is busy (the node is held anyway); if the whole
            # node is idle, wait only for the stale-claim time and then exit (release the node).
            local busy_sib; busy_sib=$(cat "$TMPW"/busy.* 2>/dev/null | grep -c '^1$' || true)
            if [ "$HELD_N" -gt 0 ] && { [ "$busy_sib" -gt 0 ] || [ $idle -lt "$IDLE_TRIES" ]; }; then
                [ "$busy_sib" -gt 0 ] || idle=$((idle+1))
                sleep "$IDLE_WAIT_S"; continue
            fi
            log "[칸$IDX] 잡을 작업이 없다 (다른 worker 가 쥔 것 $HELD_N)"
            maybe_interim_final; break
        fi
        idle=0
        echo "$TID" >> "$TRIED_F"
        local CLAIM_DIR=$Q/claims/$TID JD=$SCRATCH/jobs/$JOB
        if ! echo "$JOB_ID $IDX $NODE $(date -Is)" > "$CLAIM_DIR/owner"; then
            log "[칸$IDX] [SKIP] $TID owner 파일을 쓸 수 없다"; rm -rf "$CLAIM_DIR"; continue
        fi
        if [ -e "$Q/done/$TID" ] || [ -e "$Q/failed/$TID" ] || { [ "$POOL" != long ] && [ -e "$Q/parked/$TID" ]; }; then
            rm -rf "$CLAIM_DIR"; continue
        fi
        # Strict concurrency cap: after claiming, rank all claims by creation time (then name) and back off if this
        # claim ranks beyond the cap (prevents overshooting through the race between counting and claiming).
        # If the cap is ≥ the number of tasks (a generation running everything at once) it cannot be exceeded, so
        # no ranking. A takeover replaces one claim by one, so it is not ranked either.
        if [ -z "$TOOK_OVER" ] && [ -n "$NEW_CLAIM_CAP" ] && [ "$NEW_CLAIM_CAP" -lt "$TASKS_N" ]; then
            local rank
            rank=$(find "$Q/claims" -mindepth 1 -maxdepth 1 -name 'T*' ! -name '*.takeover.*' -printf '%T@ %f\n' 2>/dev/null \
                   | sort -k1,1n -k2,2 | awk -v t="$TID" '{n++} $2==t {print n; exit}')
            if [ -z "$rank" ] || [ "$rank" -gt "$NEW_CLAIM_CAP" ]; then
                rm -rf "$CLAIM_DIR"; sed -i "/^${TID}\$/d" "$TRIED_F"
                log "[칸$IDX] 상한 $NEW_CLAIM_CAP 초과 (순번 ${rank:-?}) — $TID 를 놓고 기다림"
                sleep "$QUOTA_WAIT_S"; continue
            fi
        fi
        if [ -n "$TOOK_OVER" ]; then
            read -r old_own old_t <<< "$TOOK_OVER"
            echo "end gen=$GEN job=${old_own%%.*} t=$old_t reason=dead_owner by=$JOB_NUM" >> "$Q/attempts/$TID"
        fi
        attempt "$TID" "start slot=$IDX node=$NODE deadline=$DEADLINE"
        echo "$TID" >> "$Q/workers/$JOB_NUM.claims"
        heartbeat "$CLAIM_DIR" "$JD" "$SLOT_PID" & local HB=$!
        echo 1 > "$TMPW/busy.$IDX"
        local T0; T0=$(date +%s)
        log "[칸$IDX] [RUN] $TID ($JOB)${TOOK_OVER:+ — 넘겨받음}"
        # Start in its own process group (set -m) so that STOP_NOW can stop only this reaction's processes
        # (python·ORCA·mpirun). The session stays the job's (no setsid), so it also ends when PBS ends the job
        # at the wall time.
        set -m
        RUN_DIR="$RUN_DIR" D1P_CONFIG="$CONFIG" SCRATCH_DIR="$SCRATCH" SLURM_CPUS_PER_TASK="$NC" \
            bash "$RUN_TASK" "$JOB" "$MANIFEST" "$STAGES" < /dev/null >> "$Q/log/$TID.log" 2>&1 &
        local RP=$!
        set +m
        echo "$RP" > "$TMPW/run.$IDX"
        wait "$RP"; local RC=$?
        rm -f "$TMPW/run.$IDX"
        local EL=$(( $(date +%s) - T0 ))
        if [ -e "$TMPW/killed" ]; then
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            attempt "$TID" "end reason=stop"
            log "[칸$IDX] [STOP_NOW] $TID 를 멈췄다 (${EL}s) — claim 은 남긴다, 다음 세대가 이어 받는다"; break
        fi
        if [ "$(awk '{print $1, $2}' "$CLAIM_DIR/owner" 2>/dev/null)" != "$JOB_ID $IDX" ]; then
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            log "[칸$IDX] [LOST] $TID 실행 중에 claim 이 인계됐다 (rc=$RC ${EL}s) — 새 owner 에게 맡김"
            echo 0 > "$TMPW/busy.$IDX"; continue
        fi
        if [ $RC -eq 0 ]; then
            # Finished task: check and tidy (delete gbw, archive). A failure there leaves the label intact, so the
            # task is still marked done and flagged separately.
            local PRC=0 PSTALE=${PACK_LOCK_STALE_S:-7200}
            # For a reaction taken over from a dead worker, a leftover pack lock is that worker's (only the claim owner packs)
            [ -n "$TOOK_OVER" ] && PSTALE=0
            PACK_LOCK_STALE_S=$PSTALE bash "$PACK" "$JOB" >> "$Q/log/$TID.log" 2>&1 || PRC=$?
            if [ $PRC -ne 0 ]; then
                echo "$JOB_ID $NODE rc=$PRC $(date -Is)" > "$Q/pack_failed/$TID"
                log "[칸$IDX] [PACK 실패 rc=$PRC] $TID — cycle 이 다시 정리한다"
            fi
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            echo "$JOB_ID $NODE $EL $(date -Is)" > "$Q/done/$TID"
            attempt "$TID" "end rc=0"
            processed=$((processed+1)); consec=0
            log "[칸$IDX] [DONE] $TID ${EL}s"
        elif [ $RC -eq 4 ] && [ -f "$Q/harvested.list" ] && grep -qxF "$TID" "$Q/harvested.list"; then
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            attempt "$TID" "end rc=4 reason=harvested"
            log "[칸$IDX] [SKIP] $TID 는 이미 거두어 갔다 — 표시 없이 놓는다"
        else
            kill $HB 2>/dev/null; wait $HB 2>/dev/null
            echo "$JOB_ID $NODE $EL rc=$RC $(date -Is)" > "$Q/failed/$TID"
            attempt "$TID" "end rc=$RC"
            if [ $RC -ne 4 ]; then echo "$TID rc=$RC" >> "$TMPW/fail.$IDX"; consec=$((consec+1)); fi
            log "[칸$IDX] [FAILED] $TID rc=$RC ${EL}s — $Q/log/$TID.log (자동 재시도 없음)"
        fi
        rm -rf "$CLAIM_DIR"
        echo 0 > "$TMPW/busy.$IDX"
        maybe_interim
        breaker_check
    done
    echo 0 > "$TMPW/busy.$IDX"
    echo "$processed" > "$TMPW/processed.$IDX"
}

stop_now() {   # stop all running calculations (whole process group of each reaction: run_task · python · ORCA · mpirun).
               # Claims are kept.
    touch "$TMPW/killed"
    local f p
    for f in "$TMPW"/run.*; do p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -TERM -- "-$p" 2>/dev/null; done
    sleep "$KILL_GRACE_S"
    for f in "$TMPW"/run.*; do p=$(cat "$f" 2>/dev/null); [ -n "$p" ] && kill -KILL -- "-$p" 2>/dev/null; done
}

node_state() {   # memory · node-local disk · busy slots (evidence for checking the slot count in canary runs)
    local mem tmp busy
    mem=$(free -m 2>/dev/null | awk '/^Mem:/{printf "사용 %.1fG 가용 %.1fG", $3/1024, $7/1024}')
    tmp=$(df -Pk "${TMPDIR:-/tmp}" 2>/dev/null | awk 'NR==2{printf "사용 %.1fG 남음 %.1fG", $3/1048576, $4/1048576}')
    busy=$(cat "$TMPW"/busy.* 2>/dev/null | grep -c '^1$' || true)
    echo "메모리 $mem · TMPDIR $tmp · 바쁜 칸 $busy/$SLOTS"
    free -m 2>/dev/null | awk '/^Mem:/{print $3}' > "$TMPW/mem.now"
}

# ---------------------------------------------------------------- start
log "=== D1 worker JOB=$JOB_ID GEN=$GEN POOL=$POOL NODE=$NODE SLOTS=$SLOTS NC=$NC WALL=${WALL_H}h SIZE=[$SIZE_MIN,$SIZE_MAX] ==="
# Core-count check: cores per reaction = config cpus_per_task. If different, claim nothing and exit with code 1.
export SLURM_CPUS_PER_TASK=$NC
[ "${SLURM_CPUS_PER_TASK:-0}" -eq "$(cfgget "['cpus_per_task']")" ] || { log "cores mismatch: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset} (config cpus_per_task=$(cfgget "['cpus_per_task']"))"; exit 1; }
[ -f "$Q/n_heavy.tsv" ] || { log "$Q/n_heavy.tsv 가 없다 — main_submit.sh 가 만든다"; exit 2; }
TASKS_N=$(( $(wc -l < "$TASKS") - 1 ))
echo "gen=$GEN pool=$POOL size=$SIZE_MIN-$SIZE_MAX slots=$SLOTS nc=$NC node=$NODE start=$JOB_START deadline=$DEADLINE" > "$Q/workers/$JOB_NUM"
touch "$Q/workers/$JOB_NUM.alive"
log "노드: $(node_state)"
for i in $(seq 1 "$SLOTS"); do
    slot_loop "$i" &
    sleep "${SLOT_STAGGER_S:-2}"            # stagger slot starts so they do not race for the same task
done
MEM_PEAK=0
while [ -n "$(jobs -rp)" ]; do
    sleep "$WATCH_S" & wait $! 2>/dev/null
    touch "$Q/workers/$JOB_NUM.alive"
    log "[상태] $(node_state)"
    m=$(cat "$TMPW/mem.now" 2>/dev/null || echo 0); [[ "$m" =~ ^[0-9]+$ ]] && [ "$m" -gt "$MEM_PEAK" ] && MEM_PEAK=$m
    if [ -f "$Q/STOP_NOW" ] && [ ! -e "$TMPW/killed" ]; then
        log "STOP_NOW: $(head -1 "$Q/STOP_NOW") — 도는 계산을 멈춘다"
        stop_now
    fi
done
total=0; for f in "$TMPW"/processed.*; do [ -f "$f" ] && total=$(( total + $(cat "$f") )); done
why="모든 칸 끝"; [ -e "$TMPW/killed" ] && why="STOP_NOW"
echo "end=$(date +%s) processed=$total mem_peak_mb=$MEM_PEAK reason=$why" > "$Q/workers/$JOB_NUM.end"
rm -f "$Q/workers/$JOB_NUM.alive"
log "=== $why. 이 잡이 끝낸 작업 $total 건 · 메모리 최대 $(( MEM_PEAK / 1024 )) GB ==="
rm -rf "$TMPW"
log "=== worker 끝 ==="
