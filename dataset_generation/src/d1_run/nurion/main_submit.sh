#!/bin/bash
# =====================================================================
# main_submit.sh -- submit and manage the DFT run (stage 1; login node, run from ttyd), generation scheme
#
#   /bin/bash nurion/main_submit.sh status              current state (changes nothing)
#   /bin/bash nurion/main_submit.sh canary              canary = generation 0: 32 rows of canary_tasks.csv,
#                                                    1 node per size bin
#   /bin/bash nurion/main_submit.sh cycle               switch generation (once every 48 h -- after all jobs ended)
#                                                    1. close the last generation (record cut-off rows, clear
#                                                       claims, park slow rows)
#                                                    2. re-pack rows whose packing failed, run missing interim checks
#                                                    3. harvest finished rows -> outbox/ (bundles of 500, sha256),
#                                                       ledger (home storage)
#                                                    4. if there is no STOP: checks (preflight) -> submit only the
#                                                       remaining rows
#   /bin/bash nurion/main_submit.sh cycle --no-submit   steps 1-3 only (harvest, submit nothing)
#   /bin/bash nurion/main_submit.sh submit              submit only what this generation's plan still lacks
#                                                    (after a qsub failure)
#   /bin/bash nurion/main_submit.sh stop "<reason>"     STOP -- take no new rows (running calculations finish)
#   /bin/bash nurion/main_submit.sh stop-now "<reason>" STOP_NOW -- also stop running calculations (the next
#                                                    generation resumes them)
#   /bin/bash nurion/main_submit.sh resume              remove STOP and STOP_NOW (only after the cause has been checked)
#   /bin/bash nurion/main_submit.sh attempts T00123     attempt record of one reaction
#   /bin/bash nurion/main_submit.sh long                refill only the long-queue (120 h) pool
#                                                    (config run.long_pool.enabled)
#   /bin/bash nurion/main_submit.sh d0check             cross-check with the earlier dataset: 2 rows (C0020, C0105) from empty folders,
#                                                    8-core EDA (d1v job)
#                                                    verdict: $D1_PY d0_recheck.py -> results/D0_RECHECK.md
#   /bin/bash nurion/main_submit.sh topup [--reclaim-skl]  top-up during a generation: submit the rows freed by the
#                                                    hold verdict (priority 3 -> long queue 120 h, the rest -> KNL
#                                                    normal). --reclaim-skl: if no SKL job is running, run the
#                                                    unclaimed rows of the SKL list on KNL
#   the host check runs separately: cd /path/to/scratch/d1_run && qsub nurion/s0.pbs -> S0_REPORT.md
#
# The task list is config run.tasks_file (tasks_m1.csv = first batch only). Priorities 2 and 3 (carbonyl ylides)
# are not run before the hold verdict (3 probe rows + T02935) ($Q/max_priority). Each generation records a
# fingerprint of the settings, scripts and environment; if it changed, unfinished folders move to jobs_stale/
# (stale-folder rule).
# Production submission only after the host check and the cross-check with the earlier dataset PASS (preflight).
#
# long pool (config run.long_pool: enabled, jobs, slots): the jobs*slots largest molecules + parked rows are
# reserved in the long list ($Q/long.list) and run in d1L jobs (-q long, 120 h). Normal generations skip that list.
# d1L jobs may run across generations -- cycle proceeds while d1L jobs are alive (their claims are left alone).
#
# On the ttyd of login05 always run with /bin/bash (a plain "bash file" ends without running anything).
# cycle does nothing while any job (queued ones included) remains. Running it twice is safe:
# the second run finds nothing to close or harvest, and an already submitted generation is not submitted again.
# The submitting commands (canary, cycle, submit) run preflight.py first and submit nothing if any check FAILs.
# =====================================================================
set -uo pipefail
# Paths and tools are overridden only in tests. Normally the defaults below apply.
RUN_DIR=${D1_RUN_DIR:-/path/to/scratch/d1_run}
source "${D1_ENV_SH:-$RUN_DIR/nurion/env.sh}" >/dev/null 2>&1 || { echo "env.sh 를 읽지 못했다"; exit 2; }
PY=${D1_PY:?}
CONFIG=${D1P_CONFIG:-$RUN_DIR/config_run.yaml}; export D1P_CONFIG=$CONFIG
cfg_run() { "$PY" -c "import yaml,sys; print((yaml.safe_load(open('$CONFIG')).get('run') or {}).get(sys.argv[1]) or sys.argv[2])" "$1" "$2"; }
SCRATCH=$("$PY" -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['scratch'])")
Q=$SCRATCH/queue
OUTBOX=$(cfg_run outbox_dir "$SCRATCH/outbox")
LEDGER=$(cfg_run ledger_dir /path/to/home/d1_ledger)
RESULTS=${D1_RESULTS:-$RUN_DIR/results}
QSTAT=${QSTAT:-qstat}; QSUB=${QSUB:-qsub}; LFS=${LFS:-lfs}
PREFLIGHT=${D1_PREFLIGHT:-"$PY $RUN_DIR/preflight.py"}
WORKER_PBS=${D1_WORKER_PBS:-$RUN_DIR/nurion/worker.pbs}
WALL_H=${WALL_H:-48}
NAMES="d1w d1c d1v d1S"                           # worker job names of this scheme (production, canary, cross-check rerun, SKL pool)
TASKS_FILE=$RUN_DIR/$(cfg_run tasks_file tasks.csv)   # e.g. tasks_m1.csv (first batch)
NC_CFG=$(cfg_run nc 8)                                # cores per reaction (= cpus_per_task, checked by the worker)
MAXP0=$(cfg_run max_priority_start "")                # priority cap before the hold verdict
CMD=${1:-status}
cd "$RUN_DIR" || exit 2

init_queue() {
    mkdir -p "$Q/claims" "$Q/done" "$Q/failed" "$Q/log" "$Q/interim" "$Q/pack_failed" "$Q/pbslog" \
             "$Q/attempts" "$Q/parked" "$Q/workers" "$Q/gen" "$OUTBOX" "$LEDGER/summary" || exit 2
    "$PY" - "$RUN_DIR/d1_manifest.csv" "$Q/n_heavy.tsv" <<'PY'
import csv, sys, os
rows = list(csv.DictReader(open(sys.argv[1])))
tmp = sys.argv[2] + ".tmp"
with open(tmp, "w") as f:
    for r in rows:
        f.write(f"{r['job_id']}\t{r['n_heavy']}\n")
os.replace(tmp, sys.argv[2])
PY
    [ -f "$Q/harvested.list" ] || : > "$Q/harvested.list"
}

my_jobs() {   # "id name state" -- all of my jobs (rc != 0 if qstat fails)
    local out rc
    out=$("$QSTAT" -u "$USER" 2>&1); rc=$?
    if [ $rc -ne 0 ]; then
        # some versions return rc != 0 when there are no jobs: an empty list with a responding server (qstat -B)
        # = no jobs
        if [ -z "$(echo "$out" | awk '$1 ~ /^[0-9]+/')" ] && "$QSTAT" -B >/dev/null 2>&1; then
            out=""
        else
            echo "qstat 실패 (rc=$rc): $out" >&2; return 1
        fi
    fi
    echo "$out" | awk '$1 ~ /^[0-9]+/ {id=$1; sub(/\..*/, "", id); print id, $4, $10}'
}
worker_jobs() { my_jobs | awk -v names=" $NAMES " 'index(names, " " $2 " ") > 0'; }

cur_gen() { local g; g=$(cat "$Q/gen/current" 2>/dev/null); [[ "$g" =~ ^[0-9]+$ ]] && echo "$g" || echo -1; }

save_quota() {   # values the worker uses when lfs fails on compute nodes (files, file limit, KB, KB limit, time)
    "$LFS" quota -u "$USER" /scratch 2>/dev/null | tr -d '*[]' \
        | awk -v t="$(date +%s)" '$1=="/scratch"{print $6, $8, $2, $4, t; exit}' > "$Q/quota.txt.tmp" \
        && [ -s "$Q/quota.txt.tmp" ] && mv "$Q/quota.txt.tmp" "$Q/quota.txt"
}

backup_code() {   # keep a copy of code, settings and tables on home storage too (scratch is purged after 15 days)
    local b="$LEDGER/code_backup"; mkdir -p "$b/nurion" "$b/tests"
    cp -p "$RUN_DIR"/*.py "$RUN_DIR"/*.sh "$RUN_DIR"/*.yaml "$RUN_DIR"/*.csv "$RUN_DIR"/*.md "$RUN_DIR"/*.txt "$b/" 2>/dev/null
    cp -p "$RUN_DIR"/nurion/*.sh "$RUN_DIR"/nurion/*.pbs "$RUN_DIR"/nurion/*.txt "$b/nurion/" 2>/dev/null
    cp -p "$RUN_DIR"/tests/* "$b/tests/" 2>/dev/null
    [ -d "$RESULTS" ] && { mkdir -p "$b/results"; cp -p "$RESULTS"/*.md "$RESULTS"/*.json "$b/results/" 2>/dev/null; }
    return 0
}

LONG_ON=$(cfg_run long_pool "{}" | "$PY" -c "import sys,ast; d=ast.literal_eval(sys.stdin.read() or '{}'); print(1 if isinstance(d, dict) and d.get('enabled') else 0)" 2>/dev/null || echo 0)
LONG_WALL_H=$(cfg_run long_pool "{}" | "$PY" -c "import sys,ast; d=ast.literal_eval(sys.stdin.read() or '{}'); print(int((d or {}).get('walltime_h', 120)))" 2>/dev/null || echo 120)
long_jobs() { my_jobs | awk '$2 == "d1L"'; }
SKL=$(cfg_run skl_pool "{}" | "$PY" -c "import sys,ast; d=ast.literal_eval(sys.stdin.read() or '{}') or {}; print(1 if d.get('enabled') else 0, int(d.get('ncpus', 40)), int(d.get('slots', 5)), int(d.get('walltime_h', 48)), float(d.get('speed', 5.5)))" 2>/dev/null || echo "0 40 5 48 5.5")
read -r SKL_ON SKL_NCPUS SKL_SLOTS SKL_WALL_H SKL_SPEED <<< "$SKL"
skl_jobs() { my_jobs | awk '$2 == "d1S"'; }

submit_skl() {   # $1 = generation. As many d1S jobs as 'jobs' in skl/plan.tsv (-q norm_skl, 40 cores, 5 slots). Record: gen/<gen>/skl_jobs.tsv
    local gen=$1 pl="$Q/skl/plan.tsv" rows slots want have i out sub=0 fails=0
    [ -f "$pl" ] || { echo "SKL 계획이 없다: $pl"; return 1; }
    read -r rows slots want < <(awk -F'\t' 'NR==2{print $1, $2, $3}' "$pl")
    touch "$Q/gen/$gen/skl_jobs.tsv"
    have=$(wc -l < "$Q/gen/$gen/skl_jobs.tsv")
    for (( i = have; i < want; i++ )); do
        out=$("$QSUB" -N d1S -q norm_skl -l "select=1:ncpus=$SKL_NCPUS:mpiprocs=1:ompthreads=$SKL_NCPUS" -l "walltime=${SKL_WALL_H}:00:00" \
              -v "GEN=$gen,POOL=skl,SLOTS=$slots,NC=$NC_CFG,WALL_H=$SKL_WALL_H,SIZE_MIN=0,SIZE_MAX=999,SPEED=$SKL_SPEED,TASKS=$Q/skl/tasks.csv" \
              "$WORKER_PBS" 2>&1)
        if [[ "$out" =~ ^[0-9]+\. ]]; then
            printf '%s\t%s\n' "${out%%.*}" "$(date -Is)" >> "$Q/gen/$gen/skl_jobs.tsv"
            echo "$(date -Is) gen=$gen d1S norm_skl slots=$slots $out" >> "$Q/submissions.log"
            sub=$((sub+1)); fails=0
        else
            fails=$((fails+1)); echo "  SKL qsub 실패 ($fails): $out"
            echo "$(date -Is) gen=$gen d1S 실패: $out" >> "$Q/submissions.log"
            [ $fails -ge 3 ] && { echo "  SKL qsub 이 3번 연달아 실패 — 멈춘다 (이번에 $sub 개). 나머지는: /bin/bash nurion/main_submit.sh submit"; return 1; }
            sleep 10; i=$((i-1))
        fi
        sleep "${QSUB_PAUSE:-0.3}"
    done
    echo "  SKL 잡 제출 $sub 개 (모두 $want 개, $rows 행)"
}

submit_long() {   # per bin of long/plan.tsv, as many d1L jobs as 'workers' (-q long, the bin's slot count). Record: gen/L/jobs.tsv
    local pl="$Q/long/plan.tsv" lo hi slots nc ntask want have i out sub=0 fails=0
    [ -f "$pl" ] || { echo "long 계획이 없다: $pl"; return 1; }
    mkdir -p "$Q/gen/L"; touch "$Q/gen/L/jobs.tsv"
    while IFS=$'\t' read -r lo hi slots nc ntask want; do
        [ "$lo" = size_min ] && continue
        for (( i = 0; i < want; i++ )); do
            out=$("$QSUB" -N d1L -q long -l "walltime=${LONG_WALL_H}:00:00" \
                  -v "GEN=L,POOL=long,SLOTS=$slots,NC=$nc,WALL_H=$LONG_WALL_H,SIZE_MIN=$lo,SIZE_MAX=$hi,TASKS=$Q/long/tasks.csv" \
                  "$WORKER_PBS" 2>&1)
            if [[ "$out" =~ ^[0-9]+\. ]]; then
                printf '%s\t%s\t%s\t%s\n' "${out%%.*}" "$lo" "$hi" "$(date -Is)" >> "$Q/gen/L/jobs.tsv"
                echo "$(date -Is) long d1L size=$lo-$hi slots=$slots $out" >> "$Q/submissions.log"
                sub=$((sub+1)); fails=0
            else
                fails=$((fails+1)); echo "  long qsub 실패 ($fails): $out"
                echo "$(date -Is) long d1L 실패: $out" >> "$Q/submissions.log"
                [ $fails -ge 3 ] && { echo "  long qsub 이 3번 연달아 실패 — 멈춘다 (이번에 $sub 개). 나중에: /bin/bash nurion/main_submit.sh long"; return 1; }
                sleep 10; i=$((i-1))
            fi
            sleep "${QSUB_PAUSE:-0.3}"
        done
    done < <(tac "$pl")
    echo "  long 잡 제출 $sub 개"
}

plan_and_submit_long() {
    local alive; alive=$(long_jobs | grep -c . || true)
    "$PY" cycle_tools.py longplan --config "$CONFIG" --tasks "$TASKS_FILE" --alive-long "$alive" || return 1
    submit_long
}

submit_skl_topup() {   # $1 = generation, $2 = number of SKL jobs (SKL also used to the maximum for waiting rows). Record: gen/<gen>/skl_jobs.tsv
    # TASKS = the whole task list (tasks_all.csv, largest expected first): the worker skips finished, claimed, parked
    # and long-list rows. (sklreclaim has reduced skl/tasks.csv to the rows left in the SKL list.) norm_skl runs at
    # most 5 jobs per account at once -- fewer are submitted if needed.
    local gen=$1 want=$2 run i out sub=0 fails=0 hi=999 sj
    [[ "$want" =~ ^[0-9]+$ ]] || { echo "  D1_TOPUP_SKL=$want 는 0 이상의 정수가 아니다"; return 1; }
    sj=$(skl_jobs) || { echo "  qstat 을 읽지 못했다 — SKL 잡을 내지 않는다"; return 1; }
    run=$(echo "$sj" | grep -c . || true)
    if [ $((run + want)) -gt 5 ]; then want=$(( run >= 5 ? 0 : 5 - run )); echo "  norm_skl 동시 실행 한도 5: 지금 ${run}개 → ${want}개만 낸다"; fi
    [ "${D1_TOPUP_ORPHANS:-}" = 1 ] && hi=0999          # a distinct size-bin name for the new jobs (same reason as in cycle_tools topplan)
    touch "$Q/gen/$gen/skl_jobs.tsv"
    for (( i = 0; i < want; i++ )); do
        out=$("$QSUB" -N d1S -q norm_skl -l "select=1:ncpus=$SKL_NCPUS:mpiprocs=1:ompthreads=$SKL_NCPUS" -l "walltime=${SKL_WALL_H}:00:00" \
              -v "GEN=$gen,POOL=skl,SLOTS=$SKL_SLOTS,NC=$NC_CFG,WALL_H=$SKL_WALL_H,SIZE_MIN=0,SIZE_MAX=$hi,SPEED=$SKL_SPEED,TASKS=$TASKS_FILE" \
              "$WORKER_PBS" 2>&1)
        if [[ "$out" =~ ^[0-9]+\. ]]; then
            printf '%s\t%s\n' "${out%%.*}" "$(date -Is)" >> "$Q/gen/$gen/skl_jobs.tsv"
            echo "$(date -Is) gen=$gen d1S topup norm_skl slots=$SKL_SLOTS $out" >> "$Q/submissions.log"
            sub=$((sub+1)); fails=0
        else
            fails=$((fails+1)); echo "  SKL qsub 실패 ($fails): $out"
            [ $fails -ge 3 ] && { echo "  SKL qsub 이 3번 연달아 실패 — 멈춘다 (이번에 $sub 개)"; return 1; }
            sleep 10; i=$((i-1))
        fi
        sleep "${QSUB_PAUSE:-0.3}"
    done
    echo "  SKL 잡 제출 $sub 개"
}

submit_topup() {   # $1 = generation. As many d1w jobs as 'workers' in gen/<gen>/topup.tsv (KNL normal). Record: gen/<gen>/topup_jobs.tsv
    local gen=$1 tp="$Q/gen/$1/topup.tsv" lo hi slots nc ntask want i out fails=0 sub=0
    [ -f "$tp" ] || { echo "보충 계획이 없다: $tp"; return 1; }
    touch "$Q/gen/$gen/topup_jobs.tsv"
    while IFS=$'\t' read -r lo hi slots nc ntask want; do
        [ "$lo" = size_min ] && continue
        for (( i = 0; i < want; i++ )); do
            out=$("$QSUB" -N d1w -l "walltime=${WALL_H}:00:00" \
                  -v "GEN=$gen,SLOTS=$slots,NC=$nc,WALL_H=$WALL_H,SIZE_MIN=$lo,SIZE_MAX=$hi,TASKS=$TASKS_FILE" \
                  "$WORKER_PBS" 2>&1)
            if [[ "$out" =~ ^[0-9]+\. ]]; then
                printf '%s\t%s\t%s\t%s\n' "${out%%.*}" "$lo" "$hi" "$(date -Is)" >> "$Q/gen/$gen/topup_jobs.tsv"
                echo "$(date -Is) gen=$gen d1w topup size=$lo-$hi slots=$slots $out" >> "$Q/submissions.log"
                sub=$((sub+1)); fails=0
            else
                fails=$((fails+1)); echo "  보충 qsub 실패 ($fails): $out"
                [ $fails -ge 3 ] && { echo "  qsub 이 3번 연달아 실패 — 멈춘다 (이번에 $sub 개). 다시: /bin/bash nurion/main_submit.sh topup"; return 1; }
                sleep 10; i=$((i-1))
            fi
            sleep "${QSUB_PAUSE:-0.3}"
        done
    done < <(tac "$tp")
    echo "  보충 잡 제출 $sub 개"
}

submit_plan() {   # $1 = generation, $2 = job name, $3 = TASKS -- submit only the part of plan.tsv not yet submitted
    local gen=$1 name=$2 tasks=$3 gd="$Q/gen/$1" lo hi slots nc ntask want have i out fails=0 sub=0
    [ -f "$gd/plan.tsv" ] || { echo "계획이 없다: $gd/plan.tsv"; return 1; }
    touch "$gd/jobs.tsv"
    while IFS=$'\t' read -r lo hi slots nc ntask want; do
        [ "$lo" = size_min ] && continue
        have=$(awk -v lo="$lo" -v hi="$hi" '$2==lo && $3==hi' "$gd/jobs.tsv" | wc -l)
        for (( i = have; i < want; i++ )); do
            out=$("$QSUB" -N "$name" -l "walltime=${WALL_H}:00:00" \
                  -v "GEN=$gen,SLOTS=$slots,NC=$nc,WALL_H=$WALL_H,SIZE_MIN=$lo,SIZE_MAX=$hi,TASKS=$tasks" \
                  "$WORKER_PBS" 2>&1)
            if [[ "$out" =~ ^[0-9]+\. ]]; then
                printf '%s\t%s\t%s\t%s\n' "${out%%.*}" "$lo" "$hi" "$(date -Is)" >> "$gd/jobs.tsv"
                echo "$(date -Is) gen=$gen $name size=$lo-$hi slots=$slots $out" >> "$Q/submissions.log"
                sub=$((sub+1)); fails=0
            else
                fails=$((fails+1))
                echo "  qsub 실패 ($fails): $out"
                echo "$(date -Is) gen=$gen $name size=$lo-$hi 실패: $out" >> "$Q/submissions.log"
                [ $fails -ge 3 ] && { echo "  qsub 이 3번 연달아 실패 — 멈춘다. 나머지는 나중에: /bin/bash nurion/main_submit.sh submit"; echo "  이번에 제출: $sub"; return 1; }
                sleep 10; i=$((i-1))
            fi
            sleep "${QSUB_PAUSE:-0.3}"
        done
    done < <(tac "$gd/plan.tsv")   # largest-molecule bins first: jobs left queued beyond the run limit (800) are then not the slow ones
    echo "  제출 $sub 개 (세대 $gen 계획을 모두 채움: $(wc -l < "$gd/jobs.tsv") 개)"
}

refresh_pilot_link() {   # following the repository link on scratch (used by the stereo step) does not update its atime -> recreate it before the 15-day purge
    local l=${D1_PILOT_LINK:-$RUN_DIR/../d1_autode_pilot} t
    t=$(readlink "$l" 2>/dev/null || echo "${PILOT_DIR:-}")
    [ -n "$t" ] || return 0
    ln -s "$t" "$l.new.$$" 2>/dev/null && mv -T "$l.new.$$" "$l" || rm -f "$l.new.$$"
}

show_outbox() {
    local n; n=$(ls "$OUTBOX"/*.tar 2>/dev/null | wc -l)
    if [ "$n" -eq 0 ]; then echo "  outbox: 옮길 묶음 없음"; return; fi
    echo "  outbox: 옮길 묶음 $n 개 ($(du -ch "$OUTBOX"/*.tar 2>/dev/null | tail -1 | cut -f1)) — $OUTBOX"
    local old; old=$(find "$OUTBOX" -maxdepth 1 -name '*.tar' -mtime +7 | wc -l)
    [ "$old" -gt 0 ] && echo "  ⚠ 7일 넘은 묶음 $old 개 — /scratch 는 15일 안 쓴 파일을 지운다. 먼저 옮길 것"
    ls -1t "$OUTBOX"/*.tar 2>/dev/null | head -5 | sed 's|.*/|    |'
}

case "$CMD" in
status)
    echo "=== D1 본실험 상태 $(date '+%F %T') ==="
    [ -d "$Q" ] || { echo "  queue 가 아직 없다 ($Q)"; exit 0; }
    g=$(cur_gen)
    cnt() { find "$Q/$1" -mindepth 1 -maxdepth 1 -name 'T*' ! -name '*.takeover.*' 2>/dev/null | wc -l; }
    nh=$( [ -f "$LEDGER/harvested.tsv" ] && echo $(( $(wc -l < "$LEDGER/harvested.tsv") - 1 )) || echo 0)
    echo "  세대 ${g/#-1/없음}  ·  계획 노드 $( [ -f "$Q/gen/$g/plan.tsv" ] && awk -F'\t' 'NR>1{s+=$6} END{print s+0}' "$Q/gen/$g/plan.tsv" || echo -)" \
         " · 제출 $( [ -f "$Q/gen/$g/jobs.tsv" ] && wc -l < "$Q/gen/$g/jobs.tsv" || echo 0)"
    if wj=$(worker_jobs); then
        echo "  worker 잡: $(echo "$wj" | grep -c . ) 개 (R $(echo "$wj" | awk '$3=="R"' | wc -l) · Q $(echo "$wj" | awk '$3=="Q"' | wc -l) · 그 밖 $(echo "$wj" | awk '$3!="R" && $3!="Q" && NF' | wc -l))"
    else
        echo "  worker 잡: qstat 실패"
    fi
    echo "  반응: 끝남 $(cnt done) (거둠 $nh) · 실패 $(cnt failed) · 진행 중(claim) $(cnt claims) · parked $(cnt parked) · 정리 실패 $(cnt pack_failed)   (전체 11,596)"
    echo "  max_inflight=$(cat "$Q/max_inflight" 2>/dev/null || echo -)"
    if [ -s "$Q/long.list" ] || [ "$LONG_ON" = 1 ]; then
        lj=$(long_jobs 2>/dev/null | grep -c . || true)
        echo "  long 풀: $( [ "$LONG_ON" = 1 ] && echo 켜짐 || echo 꺼짐) · 목록 $(grep -c . "$Q/long.list" 2>/dev/null || echo 0)건 · d1L 잡 ${lj}개"
    fi
    echo "  S0: $( [ -f "$RUN_DIR/S0_REPORT.md" ] && tail -1 "$RUN_DIR/S0_REPORT.md" | sed 's/^## //' || echo '아직 없음 (qsub nurion/s0.pbs)') · D0 대조(§4.2): $( [ -f "$RESULTS/D0_RECHECK.json" ] && "$PY" -c "import json;print('PASS' if json.load(open('$RESULTS/D0_RECHECK.json'))['pass'] else 'FAIL')" || echo '아직 없음 (d0check)')"
    [ "$SKL_ON" = 1 ] && echo "  SKL 풀: 목록 $(grep -c . "$Q/skl.list" 2>/dev/null || echo 0)건 · d1S 잡 $(skl_jobs 2>/dev/null | grep -c . || true)개 (R $(skl_jobs 2>/dev/null | awk '$3=="R"' | wc -l))"
    echo "  long 전용 우선순위 $(cat "$Q/long_prio" 2>/dev/null || echo 없음) · 보충 잡 $(cat "$Q/gen/$g/topup_jobs.tsv" 2>/dev/null | wc -l)개"
    echo "  우선순위 상한 $(cat "$Q/max_priority" 2>/dev/null || echo 없음) · 보류 판정 $( [ -f "$Q/hold_decision.json" ] && echo 적용됨 || echo '대기 (탐침 3행 + T02935)')"
    [ -f "$Q/STOP" ] && { echo "  ⚠ STOP:"; sed 's/^/    /' "$Q/STOP"; }
    [ -f "$Q/STOP_PENDING" ] && { echo "  ⚠ STOP_PENDING (중간 점검이 찾은 조건 — 사람이 판단, 멈추려면 stop):"; tail -6 "$Q/STOP_PENDING" | sed 's/^/    /'; }
    [ -f "$Q/STOP_NOW" ] && echo "  ⚠ STOP_NOW 있음 (도는 계산도 멈춤)"
    ls "$Q"/log/badnode.* >/dev/null 2>&1 && echo "  ⚠ 차단된 노드: $(ls "$Q"/log/badnode.* | sed 's/.*badnode\.//' | tr '\n' ' ')"
    show_outbox
    "$LFS" quota -u "$USER" /scratch 2>/dev/null | tr -d '*[]' | awk '$1=="/scratch"{printf "  /scratch: 파일 %\047d / %\047d (%.1f%%) · 용량 %.1f GB\n", $6, $8, 100*$6/$8, $2/1048576}'
    if [ -n "${wj:-}" ] && [ "$(echo "$wj" | grep -c .)" -gt 0 ]; then
        echo "  다음: 세대 $g 의 잡이 모두 끝나면 → /bin/bash nurion/main_submit.sh cycle"
    else
        echo "  다음: 돌고 있는 잡이 없다 → /bin/bash nurion/main_submit.sh cycle"
    fi
    ;;
canary)
    echo "=== 카나리아 (세대 0): 사전 점검 ==="
    [ "$(cur_gen)" = -1 ] || { echo "이미 세대 $(cur_gen) 가 있다 — 카나리아는 처음에만"; exit 1; }
    $PREFLIGHT --canary "$RUN_DIR/canary_tasks.csv" --allow-pilot-running || { echo "점검 실패 — 제출하지 않는다"; exit 1; }
    init_queue
    wj=$(worker_jobs) || exit 1
    [ -z "$wj" ] || { echo "이미 worker 잡이 있다 — 제출하지 않는다:"; echo "$wj"; exit 1; }
    "$PY" cycle_tools.py plan --config "$CONFIG" --gen 0 --tasks "$RUN_DIR/canary_tasks.csv" --other-jobs "$(my_jobs | wc -l)" || exit 1
    echo 0 > "$Q/gen/current"
    echo "=== 카나리아 제출 ==="
    submit_plan 0 d1c "$RUN_DIR/canary_tasks.csv" || exit 1
    echo "끝나면(또는 48시간 뒤): $D1_PY canary_report.py  →  통과하면 /bin/bash nurion/main_submit.sh cycle"
    ;;
cycle)
    NO_SUBMIT=0; [ "${2:-}" = "--no-submit" ] && NO_SUBMIT=1
    echo "=== 세대 교대 $(date '+%F %T') ==="
    wj=$(worker_jobs) || { echo "qstat 을 읽지 못했다 — 아무것도 하지 않는다"; exit 1; }
    if [ -n "$wj" ]; then
        echo "아직 worker 잡이 $(echo "$wj" | grep -c .) 개 있다 (대기 포함) — 모두 끝난 뒤에 다시 칠 것. 아무것도 바꾸지 않았다."
        echo "$wj" | head -5 | sed 's/^/    /'
        echo "  (지금 끝내려면: qdel \$(qstat -u \$USER | awk '\$4==\"d1w\"||\$4==\"d1c\"{print \$1}') — 도는 반응은 다음 세대가 이어 받는다)"
        exit 1
    fi
    init_queue
    g=$(cur_gen)
    if [ "$g" -ge 0 ] && [ ! -f "$Q/gen/$g/closed" ]; then
        echo "--- 1. 세대 $g 닫기"
        my_jobs | awk '{print $1}' > "$Q/gen/alive.tmp"
        "$PY" cycle_tools.py close --config "$CONFIG" --gen "$g" --alive "$Q/gen/alive.tmp" || { echo "세대 닫기 실패 — 멈춘다"; exit 1; }
        # the generation's worker logs and PBS logs go to the outbox as one bundle (fewer files)
        wl=$(cd "$Q" && ls log/worker.*.log pbslog/* 2>/dev/null)
        if [ -n "$wl" ]; then
            W="$OUTBOX/d1_g$(printf %02d "$g")_workerlogs.tar"
            if ( cd "$Q" && tar -cf "$W.partial" $wl ) && [ "$(tar -tf "$W.partial" | wc -l)" -eq "$(echo "$wl" | wc -l)" ]; then
                mv "$W.partial" "$W" && ( cd "$Q" && rm -f $wl ) && echo "  worker 로그 $(echo "$wl" | wc -l)개 → $W"
            else
                rm -f "$W.partial"; echo "  ⚠ worker 로그를 묶지 못했다 — 그대로 둔다"
            fi
        fi
    elif [ "$g" -ge 0 ]; then
        echo "--- 1. 세대 $g 는 이미 닫혔다"
    fi
    "$PY" cycle_tools.py adopt-pilot --config "$CONFIG" || { echo "파일럿 채택 실패 — 멈춘다"; exit 1; }
    echo "--- 2. 정리 실패 다시 정리 · 빠진 중간 점검"
    for f in "$Q"/pack_failed/T*; do
        [ -e "$f" ] || continue
        t=$(basename "$f"); j=$(awk -F, -v t="$t" '$1==t {print $5; exit}' "$RUN_DIR/tasks.csv")
        j=${j:-$t}                                    # task name = reaction name (trial and cross-check rows included)
        if PACK_LOCK_STALE_S=0 bash "$RUN_DIR/pack_job.sh" "$j" >> "$Q/log/$t.log" 2>&1; then rm -f "$f"; echo "  다시 정리함: $t"; else echo "  ⚠ 또 실패: $t ($Q/log/$t.log)"; fi
    done
    total=$(( $(find "$Q/done" -mindepth 1 -maxdepth 1 | wc -l) + $(find "$Q/failed" -mindepth 1 -maxdepth 1 | wc -l) ))
    rm -rf "$Q/interim/running"                      # all jobs have ended, so no checking process is left either
    if [ ! -e "$Q/interim/early10.done" ]; then      # initial check (first 10 new rows)
        "$PY" aggregate_run.py --initial 10 --config "$CONFIG" --queue "$Q" --out "$RESULTS" >> "$Q/log/interim_early10.log" 2>&1; rc=$?
        case $rc in
            0) touch "$Q/interim/early10.done"; echo "  초기 점검(10건): 통과 — $RESULTS/INITIAL_10.md" ;;
            3) echo "  초기 점검(10건): 새로 끝난 작업이 아직 10건이 안 된다" ;;
            *) echo "  ⚠ 초기 점검(10건) rc=$rc — $Q/log/interim_early10.log. 제출하지 않는다"; NO_SUBMIT=1 ;;
        esac
    fi
    for (( thr = 300; thr <= total; thr += 2000 )); do
        [ -e "$Q/interim/$thr.done" ] && continue
        echo "  중간 점검 $thr (끝난 작업 $total)"
        if "$PY" aggregate_run.py --interim --threshold "$thr" --config "$CONFIG" --queue "$Q" --out "$RESULTS" >> "$Q/log/interim_$thr.log" 2>&1; then
            touch "$Q/interim/$thr.done"
        else
            echo "  ⚠ 중간 점검 $thr 실패 — $Q/log/interim_$thr.log. 제출하지 않는다"; NO_SUBMIT=1
        fi
    done
    "$PY" aggregate_run.py --hold --config "$CONFIG" --queue "$Q" --out "$RESULTS" 2>&1 | sed 's/^/  /'   # hold verdict (once)
    echo "--- 3. 끝난 반응 거두기"
    "$PY" harvest.py --config "$CONFIG" --gen "$(( g < 0 ? 0 : g ))" || { echo "거두기 실패 — 제출하지 않는다 (원본은 그대로다)"; exit 1; }
    save_quota; backup_code
    show_outbox
    if [ -f "$Q/STOP" ] || [ -f "$Q/STOP_NOW" ]; then
        echo "⚠ STOP 이 있다 — 다음 세대를 제출하지 않는다:"; cat "$Q/STOP" 2>/dev/null | sed 's/^/    /'
        echo "  원인을 확인한 뒤: /bin/bash nurion/main_submit.sh resume  →  /bin/bash nurion/main_submit.sh cycle"; exit 0
    fi
    [ $NO_SUBMIT -eq 1 ] && { echo "제출하지 않음 (--no-submit 또는 위 경고)"; exit 0; }
    n=$(( g < 0 ? 1 : g + 1 ))                       # if the canary was skipped, production starts at generation 1
    echo "--- 잔재 규칙 (§2)"
    my_jobs | awk '{print $1}' > "$Q/gen/alive.tmp"
    "$PY" cycle_tools.py stale --config "$CONFIG" --gen "$n" --alive "$Q/gen/alive.tmp" || { echo "잔재 규칙 실패 — 멈춘다"; exit 1; }
    [ -f "$Q/max_priority" ] || { [ -n "$MAXP0" ] && echo "$MAXP0" > "$Q/max_priority" && echo "  우선순위 상한 $MAXP0 (보류 판정 전)"; }
    LPR=$(cfg_run long_priority "")                   # rows of this priority are taken only by the long pool (KNL normal and SKL skip them)
    if [ -n "$LPR" ]; then echo "$LPR" > "$Q/long_prio"; else rm -f "$Q/long_prio"; fi
    echo "--- 4. 세대 $n: 사전 점검"
    refresh_pilot_link
    $PREFLIGHT || { echo "점검 실패 — 제출하지 않는다"; exit 1; }
    if [ "$LONG_ON" = 1 ]; then
        echo "--- long 풀 (long 큐 ${LONG_WALL_H}시간)"
        plan_and_submit_long || { echo "long 풀 제출 실패 — normal 세대는 그대로 진행한다 (나중에: /bin/bash nurion/main_submit.sh long)"; }
    fi
    if [ "$SKL_ON" = 1 ]; then                          # the largest rows go to the SKL pool (the normal plan leaves out skl.list)
        echo "--- SKL 풀 (norm_skl, ${SKL_NCPUS}코어 × ${SKL_SLOTS}칸)"
        "$PY" cycle_tools.py sklplan --config "$CONFIG" --tasks "$TASKS_FILE" || exit 1
    fi
    "$PY" cycle_tools.py plan --config "$CONFIG" --gen "$n" --tasks "$TASKS_FILE" --other-jobs "$(my_jobs | wc -l)" || exit 1
    left=$(awk -F'\t' 'NR>1{s+=$5} END{print s+0}' "$Q/gen/$n/plan.tsv")
    [ "$left" -gt 0 ] || { echo "남은 반응이 없다 — 제출하지 않는다. 최종 집계: $D1_PY aggregate_run.py --final"; exit 0; }
    echo "$n" > "$Q/gen/current"
    if [ "$SKL_ON" = 1 ]; then submit_skl "$n" || echo "  ⚠ SKL 잡을 다 내지 못했다 — 나중에: /bin/bash nurion/main_submit.sh submit"; fi
    echo "--- 세대 $n 제출"
    submit_plan "$n" d1w "$TASKS_FILE" || exit 1
    echo "다음: outbox 의 묶음을 옮기고(sha256sum -c), 이 세대의 잡이 모두 끝나면(최대 48시간) 다시 cycle"
    ;;
submit)
    g=$(cur_gen); [ "$g" -ge 0 ] || { echo "세대가 없다"; exit 1; }
    [ -f "$Q/STOP" ] && { echo "STOP 이 있다 — 제출하지 않는다"; exit 1; }
    $PREFLIGHT $( [ "$g" = 0 ] && echo "--canary $RUN_DIR/canary_tasks.csv --allow-pilot-running" ) \
        || { echo "점검 실패 — 제출하지 않는다"; exit 1; }
    if [ "$g" = 0 ]; then submit_plan 0 d1c "$RUN_DIR/canary_tasks.csv" || exit 1
    else
        [ "$SKL_ON" = 1 ] && [ -f "$Q/skl/plan.tsv" ] && { submit_skl "$g" || exit 1; }
        submit_plan "$g" d1w "$TASKS_FILE" || exit 1
    fi
    ;;
long)
    [ "$LONG_ON" = 1 ] || { echo "config run.long_pool.enabled 가 꺼져 있다 — 켜려면 사용자 결정 뒤 config_run.yaml 을 고친다"; exit 1; }
    [ -f "$Q/STOP" ] && { echo "STOP 이 있다 — 제출하지 않는다"; exit 1; }
    init_queue
    $PREFLIGHT || { echo "점검 실패 — 제출하지 않는다"; exit 1; }
    plan_and_submit_long || exit 1
    ;;
topup)
    g=$(cur_gen); [ "$g" -ge 1 ] || { echo "본실험 세대가 없다 — 먼저 cycle"; exit 1; }
    [ -f "$Q/STOP" ] && { echo "STOP 이 있다 — 보충하지 않는다: $(head -1 "$Q/STOP")"; exit 1; }
    echo "=== 보충 (세대 $g) $(date '+%F %T')"
    "$PY" aggregate_run.py --hold --config "$CONFIG" --queue "$Q" --out "$RESULTS" 2>&1 | sed 's/^/  /'
    if [ "${2:-}" = "--reclaim-skl" ]; then
        if [ "${D1_TOPUP_ORPHANS:-}" = 1 ]; then
            # top-up of orphaned claims: only after all SKL jobs have left qstat, and only if the reclaim succeeds
            # (normal and long skip rows left in the SKL list, so a new job starting first would mark them
            # 'nothing to take over')
            sj=$(skl_jobs) || { echo "  qstat 을 읽지 못했다 — 보충하지 않는다"; exit 1; }
            [ -z "$sj" ] || { echo "  SKL 잡이 아직 qstat 에 있다 ($(echo "$sj" | grep -c .)개) — 끝난 뒤 다시"; exit 1; }
            "$PY" cycle_tools.py sklreclaim --config "$CONFIG" 2>&1 | sed 's/^/  /'
            [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "  SKL 회수를 하지 못했다 — 보충하지 않는다"; exit 1; }
        elif [ -n "$(skl_jobs | awk '$3=="R"')" ]; then echo "  SKL 잡이 돌고 있다 — 회수하지 않는다"
        else "$PY" cycle_tools.py sklreclaim --config "$CONFIG" | sed 's/^/  /'; fi
    fi
    if [ "${D1_TOPUP_RELEASE_LONG:-}" = 1 ]; then      # release the unclaimed long-list rows so that normal and SKL can take them
        "$PY" cycle_tools.py longrelease --config "$CONFIG" 2>&1 | sed 's/^/  /'
        [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "  long 목록을 풀지 못했다 — 보충하지 않는다"; exit 1; }
    fi
    $PREFLIGHT || { echo "점검 실패 — 제출하지 않는다"; exit 1; }
    mp=$(cat "$Q/max_priority" 2>/dev/null || echo 9); lpr=$(cat "$Q/long_prio" 2>/dev/null || echo "")
    if [ -n "$lpr" ] && [ "$mp" -ge "$lpr" ]; then    # the long-only priority has been released -> long queue (120 h)
        echo "--- 우선순위 $lpr → long 큐 (${LONG_WALL_H}시간)"
        "$PY" cycle_tools.py longplan --config "$CONFIG" --tasks "$TASKS_FILE" --prio "$lpr" --alive-long "$(long_jobs | grep -c . || true)" \
            && submit_long || echo "  ⚠ long 잡을 다 내지 못했다 — 다시: /bin/bash nurion/main_submit.sh topup"
    fi
    echo "--- KNL normal 보충"
    "$PY" cycle_tools.py topplan --config "$CONFIG" --gen "$g" --tasks "$TASKS_FILE" || exit 1
    submit_topup "$g" || exit 1
    if [ "${D1_TOPUP_SKL:-0}" != 0 ]; then
        echo "--- SKL 보충 (norm_skl, ${SKL_NCPUS}코어 × ${SKL_SLOTS}칸)"
        submit_skl_topup "$g" "$D1_TOPUP_SKL" || exit 1
    fi
    ;;
release-orphans)
    # release claims whose owner job has ended so that any slot can take them (when the worker's takeover is
    # blocked by a .cleared marker)
    g=$(cur_gen); [ "$g" -ge 1 ] || { echo "본실험 세대가 없다"; exit 1; }
    [ -f "$Q/STOP" ] && { echo "STOP 이 있다 — 하지 않는다: $(head -1 "$Q/STOP")"; exit 1; }
    echo "=== 주인 잡이 끝난 claim 풀기 (세대 $g) $(date '+%F %T')"
    "$PY" cycle_tools.py orphanrelease --config "$CONFIG" --gen "$g"
    ;;
d0check)
    echo "=== D0 대조 재계산 (§4.2): C0020 · C0105, 빈 폴더에서, 반응당 ${NC_CFG}코어 · EDA $(${PY} -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['sp_stage']['eda_nprocs'])")프로세스 ==="
    init_queue
    for j in C0020 C0105; do               # the 1-core results move to jobs_pilot_v1/ (not deleted)
        if [ -d "$SCRATCH/jobs/$j" ] && [ ! -e "$SCRATCH/jobs_pilot_v1/$j" ]; then
            mkdir -p "$SCRATCH/jobs_pilot_v1" && mv "$SCRATCH/jobs/$j" "$SCRATCH/jobs_pilot_v1/$j" && echo "  $j → $SCRATCH/jobs_pilot_v1/"
        fi
        [ -e "$SCRATCH/jobs_pilot_v1/$j" ] || { echo "  $SCRATCH/jobs_pilot_v1/$j 가 없다 — 1코어 결과 없이는 판정할 수 없다"; exit 1; }
        rm -f "$Q/done/$j" "$Q/failed/$j"
    done
    $PREFLIGHT --d0check "$RUN_DIR/d0check_tasks.csv" --allow-pilot-running || { echo "점검 실패 — 제출하지 않는다"; exit 1; }
    wj=$(worker_jobs) || exit 1
    [ -z "$(echo "$wj" | awk '$2=="d1v"')" ] || { echo "이미 d1v 잡이 있다 — 제출하지 않는다"; exit 1; }
    mkdir -p "$Q/gen/V"
    out=$("$QSUB" -N d1v -l walltime=12:00:00 \
          -v "GEN=V,SLOTS=2,NC=$NC_CFG,WALL_H=12,SIZE_MIN=0,SIZE_MAX=999,TASKS=$RUN_DIR/d0check_tasks.csv,MANIFEST=$RUN_DIR/pilot_manifest.csv,PACK=$RUN_DIR/nurion/nopack.sh" \
          "$WORKER_PBS" 2>&1)
    if [[ "$out" =~ ^[0-9]+\. ]]; then
        printf '%s\t%s\t%s\t%s\n' "${out%%.*}" 0 999 "$(date -Is)" >> "$Q/gen/V/jobs.tsv"
        echo "$(date -Is) gen=V d1v d0check $out" >> "$Q/submissions.log"
        echo "  제출: $out (12시간). 끝나면: cd $RUN_DIR && source nurion/env.sh && \$D1_PY d0_recheck.py"
    else
        echo "  qsub 실패: $out"; exit 1
    fi
    ;;
stop)
    msg=${2:-"사용자 STOP"}
    mkdir -p "$Q"; echo "$msg ($(date -Is), main_submit stop)" > "$Q/STOP"
    echo "STOP 을 썼다. 도는 계산은 끝까지 돌고, 새 작업은 잡지 않는다. 풀려면: /bin/bash nurion/main_submit.sh resume"
    ;;
stop-now)
    msg=${2:-"사용자 STOP_NOW"}
    mkdir -p "$Q"; echo "$msg ($(date -Is), main_submit stop-now)" > "$Q/STOP"; cp "$Q/STOP" "$Q/STOP_NOW"
    echo "STOP_NOW 를 썼다. worker 들이 5분 안에 도는 계산을 멈추고 내려온다 (반응은 다음 세대가 이어 받는다)."
    ;;
resume)
    for f in STOP STOP_NOW; do [ -f "$Q/$f" ] && { mkdir -p "$Q/log"; { echo "$(date -Is) resume — 지운 $f:"; cat "$Q/$f"; } >> "$Q/log/stop_history.log"; rm -f "$Q/$f"; echo "지움: $Q/$f"; }; done
    echo "다시 진행하려면: /bin/bash nurion/main_submit.sh cycle"
    ;;
attempts)
    shift; "$PY" cycle_tools.py attempts --config "$CONFIG" "$@"
    ;;
*)
    sed -n '3,22p' "$0"; exit 1 ;;
esac
