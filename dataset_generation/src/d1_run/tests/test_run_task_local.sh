#!/bin/bash
# =====================================================================
# test_run_task_local.sh — tests the node-local work trees of run_task.sh (config run.local_trees: ts sp).
# The run_stage/run_sp of the fake pilot_env.sh behave like the real ones: TS chdirs into jd/"ts" and runs autodE
# (Path.mkdir(exist_ok=True) fails on a dangling link); run_sp cds into jd/sp, runs ORCA and writes ../.done_sp.
# No QM. The real queue and reaction folders are not touched.
#
#   bash tests/test_run_task_local.sh [run_task.sh]        (~1 min)
#
#   L1 normal run: only ts.tar remains, no link and no node-side folder · SP results in a real folder on the
#      shared scratch · no temporary files · .done_sp in $JD
#   L2 killed during TS → node memory lost (another node) → resume from the checkpoint
#   L3 killed during SP → another node → finished SP outputs are not rerun
#   L4 legacy layout (real ts folder on the shared scratch, TS in progress) → moved node-local and resumed,
#      old outputs kept
#   L5 retry-once rule: one rerun after an ORCA error termination found in the node-local tree
#   L6 no TS → engine_scan.json is written while the tree still exists
#   L7 SP fails twice → rc=1, the failed outputs are also copied back to the shared scratch
#   L8 while TS runs, the reaction folder on the shared scratch holds only a few files
#   L9 with node-local trees off, behaviour is the legacy one (real folder on the shared scratch)
# =====================================================================
set -uo pipefail
RUN_DIR=$(cd "$(dirname "$0")/.." && pwd)
RUN_TASK=${1:-$RUN_DIR/run_task.sh}
T=${TMPDIR:-/tmp}/d1_localtest.$$
case "$T" in /path/to/scratch/d1_scratch*|/path/to/scratch/d1_run*|/home01/*) echo "시험 폴더가 실제 경로 안이다: $T"; exit 2;; esac
rm -rf "$T"; mkdir -p "$T/scratch/jobs" "$T/plan"
PASS=0; FAIL=0
ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1  ($2)"; fi; }

python3 - "$RUN_DIR/config_run.yaml" "$T/config.yaml" "$T/scratch" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["scratch"] = sys.argv[3]; c["run"]["local_trees"] = ["ts", "sp"]
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, allow_unicode=True)
PY

cat > "$T/fake_env.sh" <<'SH'
SCRATCH=$FAKE_SCRATCH
next_outcome() {   # $1 job $2 stage → 계획 파일의 다음 줄 (없으면 ok)
    local f="$FAKE_PLAN/$1.$2" n
    n=$(( $(cat "$f.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$f.n"
    sed -n "${n}p" "$f" 2>/dev/null | grep . || echo ok
}
run_stage() {
    local job=$1 st=$2; shift 2
    local jd=$SCRATCH/jobs/$job; mkdir -p "$jd"
    [ -f "$jd/.done_$st" ] && return 0
    [ -f "$jd/.fail_$st" ] && return 1
    if [ "$st" = sp ]; then   # 저장소 run_stage 처럼: 명령(run_sp)을 돌리고 timing.tsv 에 한 줄 (run_task.sh 는 sp 도 run_stage 로 부른다)
        local t0; t0=$(date +%s); ( "$@" ); local rc=$?
        printf "sp\t%s\t%s\t%s\t%s\t%s\n" "$t0" "$(date +%s)" "$rc" "${SLURM_CPUS_PER_TASK:-1}" "$(hostname)" >> "$jd/timing.tsv"
        [ -f "$jd/.done_sp" ]; return
    fi
    echo "$st" >> "$jd/calls"
    if [ "$st" = ts ]; then
        local beh; beh=$(next_outcome "$job" ts)
        (   wd="$jd/ts"
            # run_ts.py: wd.mkdir(exist_ok=True) — 끊긴 링크면 FileExistsError 로 죽는다
            if [ -L "$wd" ] && [ ! -d "$wd" ]; then echo "FileExistsError: $wd" >&2; exit 1; fi
            [ -d "$wd" ] || mkdir "$wd" || exit 1
            cd "$wd" || exit 1
            echo "resume_from $(ls conf_*.out 2>/dev/null | wc -l) cwd=$(pwd -P)" >> "$jd/ts_resume.log"
            for i in 1 2 3 4 5 6; do
                f=conf_$i.out; [ -f "$f" ] && continue
                [ "$beh" = slow ] && sleep 1
                printf 'opt\n****ORCA TERMINATED NORMALLY****\n' > "$f"; echo xyz > "conf_$i.xyz"
            done
            case "$beh" in
                exc_err) printf 'x\nORCA finished by error termination in LEANSCF\n' > bad_hess_orca.out
                         echo "autodE exception: CouldNotGetProperty: Could not get energy" > "$jd/.fail_ts" ;;
                noTS)    printf 'x\n' > ts_opt_orca.out; echo "autodE found no transition state" > "$jd/.fail_ts" ;;
                *)       echo "6" > "$jd/ts.xyz"; date -Is > "$jd/.done_ts" ;;
            esac )
        return 0
    fi
    date -Is > "$jd/.done_$st"
    if [ "$st" = inputs ]; then
        mkdir -p "$jd/sp"; for s in eda frag1_dist frag2_dist frag1_rel frag2_rel; do echo "! SMD(water)" > "$jd/sp/$s.inp"; done
    fi
    return 0
}
run_sp() {            # 저장소 pilot_env.sh 의 run_sp 와 같은 모양 (cd · 상대 경로 표시)
    local job=$1 spd=$SCRATCH/jobs/$1/sp
    [ -d "$spd" ] || { echo "no sp dir"; return 1; }
    cd "$spd" || return 1
    local beh s; beh=$(next_outcome "$job" sp)
    for s in frag1_dist frag2_dist frag1_rel frag2_rel eda; do
        if [ -f $s.out ] && grep -q "ORCA TERMINATED NORMALLY" $s.out; then continue; fi
        echo "$s" >> "$FAKE_SCRATCH/sp_runs.$job"
        echo tmp > $s.G0.tmp; echo tmp > $s.densities; echo running > $s.out
        [ "$beh" = slow ] && [ $s = eda ] && sleep 30
        if [ "$beh" = spfail ] && [ $s = eda ]; then echo "ORCA finished by error termination" >> $s.out; continue; fi
        echo "****ORCA TERMINATED NORMALLY****" >> $s.out; echo gbw > $s.gbw
    done
    for s in eda_frag1 eda_frag2; do echo "****ORCA TERMINATED NORMALLY****" > $s.out; done
    if ! grep -q "ORCA TERMINATED NORMALLY" eda.out; then echo "ORCA did not terminate normally: eda" > ../.fail_sp; return; fi
    rm -f ./*.tmp ./*.densities*
    date -Is > ../.done_sp
}
SH

run_case() {   # $1 job, $2 node (TMPDIR name), [$3 = bg] → $RC (or the background PID in $BGPID)
    local job=$1 node=$2; mkdir -p "$T/$node"
    local cmd=(env FAKE_SCRATCH="$T/scratch" FAKE_PLAN="$T/plan" RUN_ENV="$T/fake_env.sh" RUN_DIR="$RUN_DIR"
               D1P_CONFIG="$T/config.yaml" SCRATCH_DIR="$T/scratch" RETRIES_LOG="$T/RETRIES.md" D1_PY=python3
               SLURM_CPUS_PER_TASK=8 TMPDIR="$T/$node" CKPT_S=1 bash "$RUN_TASK" "$job" "$RUN_DIR/d1_manifest.csv" "ts;stereo;ref;inputs;sp;label")
    if [ "${3:-}" = bg ]; then
        setsid "${cmd[@]}" > "$T/$job.$node.log" 2>&1 & BGPID=$!
    else
        ( cd "$T" && "${cmd[@]}" > "$T/$job.$node.log" 2>&1 ); RC=$?
    fi
}
kill_bg() { local p; for p in $(ps -s "$1" -o pid= 2>/dev/null); do kill -9 "$p" 2>/dev/null; done; sleep 0.5; }
plan() { local job=$1 st=$2; shift 2; printf '%s\n' "$@" > "$T/plan/$job.$st"; }
JDOF() { echo "$T/scratch/jobs/$1"; }
tarlist() { tar -tf "$1" 2>/dev/null | sort; }

echo "=== L1 정상"
run_case L1 node1; J=$(JDOF L1)
chk "rc=0 · 사슬 완료" "[ $RC -eq 0 ] && [ -f $J/.done_label ]"
chk "\$JD/ts 없음(링크도 없음) · ts.tar 에 TS 출력 6개" "[ ! -e $J/ts ] && [ ! -L $J/ts ] && [ \$(tarlist $J/ts.tar | grep -c 'conf_[0-9].out') -eq 6 ]"
chk "autodE 는 노드 로컬에서 돌았다 (cwd)" "grep -q 'cwd=$T/node1/d1loc/L1/ts' $J/ts_resume.log"
chk "SP 결과: /scratch 의 진짜 폴더 · 출력 7개 · 입력 5개" "[ -d $J/sp ] && [ ! -L $J/sp ] && [ \$(ls $J/sp/*.out | wc -l) -eq 7 ] && [ \$(ls $J/sp/*.inp | wc -l) -eq 5 ]"
chk "SP 임시 파일 없음 · sp.tar 지움" "[ -z \"\$(ls $J/sp | grep -E '\\.tmp|densities')\" ] && [ ! -e $J/sp.tar ]"
chk ".done_sp 는 \$JD 에 · 노드 쪽에 남은 표시 없음" "[ -f $J/.done_sp ] && [ ! -e $T/node1/d1loc/L1/.done_sp ]"
chk "노드 메모리에 남은 트리 없음" "[ -z \"\$(ls $T/node1/d1loc/L1 2>/dev/null | grep -v '^\\.')\" ] && [ ! -d $T/node1/d1loc/L1/ts ] && [ ! -d $T/node1/d1loc/L1/sp ]"
chk "timing.tsv 에 sp 줄" "grep -q '^sp' $J/timing.tsv"

echo "=== L2 TS 도중 잘림 → 다른 노드에서 체크포인트로 이어 감"
plan L2 ts slow; run_case L2 node1 bg; J=$(JDOF L2)
t0=$SECONDS; until [ -f $J/ts.tar ] && [ "$(tarlist $J/ts.tar | grep -c 'conf_[0-9].out')" -ge 2 ]; do sleep 0.3; [ $((SECONDS-t0)) -gt 30 ] && break; done
kill_bg $BGPID; ncp=$(tarlist $J/ts.tar | grep -c 'conf_[0-9].out')
rm -rf "$T/node1"                                     # node memory (tmpfs) is gone
chk "잘린 뒤: 끊긴 링크 + 체크포인트 ($ncp 개 출력)" "[ -L $J/ts ] && [ ! -e $J/ts ] && [ $ncp -ge 2 ]"
plan L2 ts ok; rm -f "$T/plan/L2.ts.n"
run_case L2 node2
chk "다른 노드에서 rc=0" "[ $RC -eq 0 ] && [ -f $J/.done_label ]"
chk "체크포인트에서 이어 감 (resume_from ≥ $ncp)" "[ \$(tail -1 $J/ts_resume.log | awk '{print \$2}') -ge $ncp ] && grep -q '체크포인트에서 이어 감' $T/L2.node2.log"
chk "최종 ts.tar 에 출력 6개" "[ \$(tarlist $J/ts.tar | grep -c 'conf_[0-9].out') -eq 6 ]"

echo "=== L3 SP 도중 잘림 → 다른 노드 → 끝난 SP 출력은 다시 돌리지 않음"
plan L3 sp slow; run_case L3 node1 bg; J=$(JDOF L3)
t0=$SECONDS; until [ -f $J/sp.tar ] && [ "$(tarlist $J/sp.tar | grep -c 'frag.*\.out')" -ge 4 ] && grep -q eda "$T/scratch/sp_runs.L3" 2>/dev/null; do sleep 0.3; [ $((SECONDS-t0)) -gt 40 ] && break; done
sleep 1.5; kill_bg $BGPID; rm -rf "$T/node1"
chk "잘린 뒤: SP 링크가 끊기고 sp.tar 에 frag 출력 4개 · 임시 파일 없음" "[ -L $J/sp ] && [ \$(tarlist $J/sp.tar | grep -c 'frag.*\.out') -ge 4 ] && [ -z \"\$(tarlist $J/sp.tar | grep -E '\\.tmp|densities|\\.gbw')\" ]"
chk ".done_sp 없음 (결과가 /scratch 에 없으니 완료로 적지 않았다)" "[ ! -f $J/.done_sp ]"
plan L3 sp ok; rm -f "$T/plan/L3.sp.n"; : > "$T/scratch/sp_runs.L3"
run_case L3 node2
chk "다른 노드에서 rc=0 · .done_label" "[ $RC -eq 0 ] && [ -f $J/.done_label ]"
chk "끝난 frag 4개는 다시 돌리지 않고 eda 만" "[ \"\$(cat $T/scratch/sp_runs.L3)\" = eda ]"
chk "SP 결과 7개가 /scratch 에" "[ ! -L $J/sp ] && [ \$(ls $J/sp/*.out | wc -l) -eq 7 ]"

echo "=== L4 예전 방식의 /scratch ts 폴더 (TS 도중)"
J=$(JDOF L4); mkdir -p "$J/ts"; for i in 1 2; do printf 'opt\n****ORCA TERMINATED NORMALLY****\n' > "$J/ts/conf_$i.out"; done
echo "old" > "$J/ts/old_marker.txt"
run_case L4 node1
chk "rc=0 · 옛 출력 2개에서 이어 감" "[ $RC -eq 0 ] && grep -q 'resume_from 2' $J/ts_resume.log && grep -q '노드 로컬로 옮김' $T/L4.node1.log"
chk "옛 파일도 ts.tar 에 보존" "tarlist $J/ts.tar | grep -q 'ts/old_marker.txt'"

echo "=== L5 §9.3 재실행 (노드 로컬 트리의 증거로)"
plan L5 ts exc_err ok; run_case L5 node1; J=$(JDOF L5)
chk "rc=0 · .retry1_ts · .done_ts" "[ $RC -eq 0 ] && [ -f $J/.retry1_ts ] && [ -f $J/.done_ts ] && [ ! -f $J/.fail_ts ]"
chk "ts 를 정확히 2번 · RETRIES.md" "[ \$(grep -c '^ts$' $J/calls) -eq 2 ] && grep -q 'L5 ts' $T/RETRIES.md"

echo "=== L6 TS 없음 → engine_scan.json"
plan L6 ts noTS; run_case L6 node1; J=$(JDOF L6)
chk "rc=0 · .fail_ts · engine_scan.json(tree=true, 비정상 1)" "[ $RC -eq 0 ] && [ -f $J/.fail_ts ] && python3 -c \"import json,sys; d=json.load(open('$J/engine_scan.json')); sys.exit(0 if d['tree'] and len(d['orca_abnormal'])==1 else 1)\""
chk "ts.tar 있음 · 링크 없음" "[ -f $J/ts.tar ] && [ ! -L $J/ts ]"
( cd "$RUN_DIR" && python3 -c "
import sys; sys.path.insert(0,'.')
from pathlib import Path; import aggregate_run as ar
print(ar.classify(Path('$J'), 'done')[0])" ) > "$T/L6.cls"
chk "분류 engine_abnormal (트리 없이 engine_scan.json 으로)" "[ \"\$(cat $T/L6.cls)\" = engine_abnormal ]"

echo "=== L7 SP 두 번 실패"
plan L7 sp spfail spfail; run_case L7 node1; J=$(JDOF L7)
chk "rc=1 · .retry1_sp + .fail_sp" "[ $RC -eq 1 ] && [ -f $J/.retry1_sp ] && [ -f $J/.fail_sp ]"
chk "실패한 SP 출력도 /scratch 의 진짜 폴더로" "[ -d $J/sp ] && [ ! -L $J/sp ] && [ -f $J/sp/eda.out ] && [ ! -d $T/node1/d1loc/L7/sp ]"

echo "=== L8 TS 가 도는 동안 /scratch 파일 수"
plan L8 ts slow; run_case L8 node1 bg; J=$(JDOF L8)
t0=$SECONDS; until [ "$(ls $T/node1/d1loc/L8/ts/conf_*.out 2>/dev/null | wc -l)" -ge 3 ]; do sleep 0.3; [ $((SECONDS-t0)) -gt 30 ] && break; done
nloc=$(find "$T/node1/d1loc/L8/ts" -type f | wc -l); nscr=$(find "$J" -type f | wc -l)
chk "노드 로컬 트리 $nloc 파일 · /scratch 반응 폴더 $nscr 파일 (≤ 8)" "[ $nloc -ge 6 ] && [ $nscr -le 8 ]"
kill_bg $BGPID

echo "=== L9 노드 로컬을 끄면 예전과 같다"
J=$(JDOF L9)
( cd "$T" && env FAKE_SCRATCH="$T/scratch" FAKE_PLAN="$T/plan" RUN_ENV="$T/fake_env.sh" RUN_DIR="$RUN_DIR" D1P_CONFIG="$T/config.yaml" SLURM_CPUS_PER_TASK=8 \
    SCRATCH_DIR="$T/scratch" RETRIES_LOG="$T/RETRIES.md" D1_PY=python3 TMPDIR="$T/node1" LOCAL_TREES="" \
    bash "$RUN_TASK" L9 "$RUN_DIR/d1_manifest.csv" "ts;stereo;ref;inputs;sp;label" > "$T/L9.log" 2>&1 ); RC=$?
chk "rc=0 · /scratch 의 진짜 ts 폴더 · ts.tar 없음" "[ $RC -eq 0 ] && [ -d $J/ts ] && [ ! -L $J/ts ] && [ ! -e $J/ts.tar ] && [ \$(ls $J/ts/conf_*.out | wc -l) -eq 6 ]"

echo "=== L10 노드 로컬 폴더를 쓸 수 없으면 /scratch 로 몰래 돌리지 않는다"
J=$(JDOF L10)
( cd "$T" && env FAKE_SCRATCH="$T/scratch" FAKE_PLAN="$T/plan" RUN_ENV="$T/fake_env.sh" RUN_DIR="$RUN_DIR" D1P_CONFIG="$T/config.yaml" SLURM_CPUS_PER_TASK=8 \
    SCRATCH_DIR="$T/scratch" RETRIES_LOG="$T/RETRIES.md" D1_PY=python3 TMPDIR="$T/no/such/dir" \
    bash "$RUN_TASK" L10 "$RUN_DIR/d1_manifest.csv" "ts;stereo;ref;inputs;sp;label" > "$T/L10.log" 2>&1 ); RC=$?
chk "rc=3 (환경 오류) · 반응 폴더를 만들지 않음 · 사유를 남김" "[ $RC -eq 3 ] && [ ! -e $J ] && grep -q '노드 로컬 폴더를 쓸 수 없다' $T/L10.log"

echo; echo "=== 결과: 통과 $PASS · 실패 $FAIL ==="
[ "$FAIL" -eq 0 ] && rm -rf "$T" || echo "시험 폴더: $T"
exit $(( FAIL > 0 ))
