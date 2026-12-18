#!/bin/bash
# =====================================================================
# test_run_task_retry.sh — tests the retry-once rule for infrastructure failures and the exit codes of
# run_task.sh, and the classification done by aggregate_run.
# Runs with a fake pilot_env.sh (run_stage/run_sp). No QM; the real queue, reactions and RETRIES.md are not touched.
#
#   bash tests/test_run_task_retry.sh
# =====================================================================
set -uo pipefail
RUN_DIR=$(cd "$(dirname "$0")/.." && pwd)
RUN_TASK=${1:-$RUN_DIR/run_task.sh}
T=${TMPDIR:-/tmp}/d1_retrytest.$$
rm -rf "$T"; mkdir -p "$T/scratch/jobs"
PASS=0; FAIL=0
ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }

python3 - "$RUN_DIR/config_run.yaml" "$T/config.yaml" "$T/scratch" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); c["scratch"] = sys.argv[3]
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, allow_unicode=True)
PY

# Fake pilot_env.sh: each stage returns the outcomes listed in $T/plan/<job>.<stage>, one per call, in order
#   ok · noTS · exc_err (autodE exception + ORCA error termination)
#   · exc_clean (autodE exception, ORCA output normal) · spfail
cat > "$T/fake_env.sh" <<'SH'
SCRATCH=$FAKE_SCRATCH
next_outcome() {   # $1 job $2 stage → 계획 파일의 다음 줄 (없으면 ok)
    local f="$FAKE_PLAN/$1.$2" n
    n=$(( $(cat "$f.n" 2>/dev/null || echo 0) + 1 )); echo $n > "$f.n"
    sed -n "${n}p" "$f" 2>/dev/null | grep . || echo ok
}
run_stage() {
    local job=$1 st=$2; shift 2
    local jd=$SCRATCH/jobs/$job; mkdir -p "$jd/$st"
    [ -f "$jd/.done_$st" ] && return 0
    [ -f "$jd/.fail_$st" ] && return 1
    if [ "$st" = sp ]; then   # 저장소 run_stage 처럼: 명령(run_sp)을 돌리고 timing.tsv 에 한 줄 (run_task.sh 는 sp 도 run_stage 로 부른다)
        local t0; t0=$(date +%s); ( "$@" ); local rc=$?
        printf "sp\t%s\t%s\t%s\t%s\t%s\n" "$t0" "$(date +%s)" "$rc" "${SLURM_CPUS_PER_TASK:-1}" "$(hostname)" >> "$jd/timing.tsv"
        [ -f "$jd/.done_sp" ]; return
    fi
    echo "$st" >> "$jd/calls"
    case "$(next_outcome "$job" "$st")" in
        ok)        date -Is > "$jd/.done_$st" ;;
        noTS)      echo "autodE found no transition state" > "$jd/.fail_$st" ;;
        exc_err)   echo "autodE exception: CouldNotGetProperty: Could not get energy" > "$jd/.fail_$st"
                   printf 'some output\n...\nORCA finished by error termination in LEANSCF\n' > "$jd/$st/x_hess_orca.out" ;;
        exc_clean) echo "autodE exception: KeyError: 'x'" > "$jd/.fail_$st"
                   printf 'stuff\n****ORCA TERMINATED NORMALLY****\n' > "$jd/$st/y_opt_orca.out" ;;
    esac
    return 0
}
run_sp() {
    local job=$1 jd=$SCRATCH/jobs/$1
    echo "sp" >> "$jd/calls"
    case "$(next_outcome "$job" sp)" in
        spfail) echo "ORCA did not terminate normally: eda" > "$jd/.fail_sp" ;;
        *)      date -Is > "$jd/.done_sp" ;;
    esac
}
SH

run_case() {   # $1 name $2 job  → exit code of run_task.sh in $RC
    local job=$2
    ( cd "$T" && FAKE_SCRATCH="$T/scratch" FAKE_PLAN="$T/plan" RUN_ENV="$T/fake_env.sh" RUN_DIR="$RUN_DIR" \
        D1P_CONFIG="$T/config.yaml" SCRATCH_DIR="$T/scratch" RETRIES_LOG="$T/RETRIES.md" D1_PY=python3 Q="${CASE_Q:-}" \
        SLURM_CPUS_PER_TASK="${CASE_CPUS-8}" \
        bash "$RUN_TASK" "$job" "$RUN_DIR/d1_manifest.csv" "ts;stereo;ref;inputs;sp;label" > "$T/$job.log" 2>&1 )
    RC=$?
}
classify() {   # $1 job $2 queue state → class
    ( cd "$RUN_DIR" && python3 -c "
import sys; sys.path.insert(0, '.')
from pathlib import Path
import aggregate_run as ar
print(ar.classify(Path('$T/scratch/jobs/$1'), '$2' or None)[0])" )
}
mkdir -p "$T/plan"
plan() { local job=$1 st=$2; shift 2; printf '%s\n' "$@" > "$T/plan/$job.$st"; }

echo "=== 1. ts: autodE 예외 + ORCA error termination → 1회 재실행 → 성공"
plan J1 ts exc_err ok
run_case 1 J1
[ $RC -eq 0 ] && [ -f "$T/scratch/jobs/J1/.done_label" ] && ok "사슬 완료 (rc=0)" || bad "rc=$RC"
[ -f "$T/scratch/jobs/J1/.retry1_ts" ] && [ ! -f "$T/scratch/jobs/J1/.fail_ts" ] && ok ".fail_ts → .retry1_ts" || bad "표시"
[ "$(grep -c '^ts$' "$T/scratch/jobs/J1/calls")" -eq 2 ] && ok "ts 를 정확히 2번 돌림" || bad "ts 호출 $(grep -c '^ts$' "$T/scratch/jobs/J1/calls")"
grep -q 'J1 ts' "$T/RETRIES.md" && grep -q '조치' "$T/RETRIES.md" && ok "RETRIES.md 에 기록 (작업·사유·노드·조치)" || bad "RETRIES.md"
[ "$(classify J1 done)" = ok ] && ok "분류 ok" || bad "분류 $(classify J1 done)"

echo "=== 2. ts: autodE 예외인데 ORCA 출력은 정상 → 재실행 안 함 → pipeline"
plan J2 ts exc_clean
run_case 2 J2
[ $RC -eq 0 ] && ok "rc=0 (기록된 실패 — 사슬 끝)" || bad "rc=$RC"
[ ! -f "$T/scratch/jobs/J2/.retry1_ts" ] && [ "$(grep -c '^ts$' "$T/scratch/jobs/J2/calls")" -eq 1 ] && ok "재실행 없음" || bad "재실행됨"
[ "$(classify J2 done)" = pipeline ] && ok "분류 pipeline" || bad "분류 $(classify J2 done)"

echo "=== 3. ts: 재실행도 실패 → infra_fail, rc=1"
plan J3 ts exc_err exc_err
run_case 3 J3
[ $RC -eq 1 ] && ok "rc=1 (worker 가 failed 로 센다)" || bad "rc=$RC"
[ -f "$T/scratch/jobs/J3/.retry1_ts" ] && [ -f "$T/scratch/jobs/J3/.fail_ts" ] && ok ".retry1_ts + .fail_ts" || bad "표시"
[ "$(classify J3 failed)" = infra_fail ] && ok "분류 infra_fail" || bad "분류 $(classify J3 failed)"

echo "=== 4. sp: 실패 → 1회 재실행 → 성공"
plan J4 sp spfail ok
run_case 4 J4
[ $RC -eq 0 ] && [ -f "$T/scratch/jobs/J4/.done_label" ] && ok "사슬 완료" || bad "rc=$RC"
[ -f "$T/scratch/jobs/J4/.retry1_sp" ] && [ "$(grep -c '^sp$' "$T/scratch/jobs/J4/calls")" -eq 2 ] && ok "sp 2번 · .retry1_sp" || bad "sp 호출"

echo "=== 5. sp: 두 번 실패 → infra_fail, rc=1"
plan J5 sp spfail spfail
run_case 5 J5
[ $RC -eq 1 ] && ok "rc=1" || bad "rc=$RC"
[ "$(classify J5 failed)" = infra_fail ] && ok "분류 infra_fail" || bad "분류 $(classify J5 failed)"

echo "=== 6. ts: TS 없음 → 재실행 안 함, rc=0, no_ts"
plan J6 ts noTS
run_case 6 J6
[ $RC -eq 0 ] && [ ! -f "$T/scratch/jobs/J6/.retry1_ts" ] && ok "rc=0 · 재실행 없음" || bad "rc=$RC"
[ "$(classify J6 done)" = no_ts ] && ok "분류 no_ts (TS 트리에 비정상 ORCA 없음)" || bad "분류 $(classify J6 done)"

echo "=== 7. ts: TS 없음 + TS 트리에 비정상 ORCA → engine_abnormal"
mkdir -p "$T/scratch/jobs/J7/ts/sub"; echo "autodE found no transition state" > "$T/scratch/jobs/J7/.fail_ts"
printf 'x\nORCA finished by error termination in SCF\n' > "$T/scratch/jobs/J7/ts/sub/a_sp_orca.out"
[ "$(classify J7 done)" = engine_abnormal ] && ok "분류 engine_abnormal" || bad "분류 $(classify J7 done)"

echo "=== 8. 이미 끝난 사슬 다시 부르기 → 아무것도 안 돌리고 rc=0"
n0=$(wc -l < "$T/scratch/jobs/J1/calls"); run_case 8 J1
[ $RC -eq 0 ] && [ "$(wc -l < "$T/scratch/jobs/J1/calls")" -eq "$n0" ] && ok "재호출 0" || bad "rc=$RC 또는 다시 돌림"

echo "=== 9. 아직 안 끝난 행의 분류"
mkdir -p "$T/scratch/jobs/J9"; date -Is > "$T/scratch/jobs/J9/.done_ts"
[ "$(classify J9 claimed)" = running ] && ok "claim 있음 → running" || bad "$(classify J9 claimed)"
[ "$(classify J9 '')" = running ] && ok "큐 정보 없음(파일럿) → running" || bad "$(classify J9 '')"
[ "$(classify NOPE '')" = pending ] && ok "폴더 없음 → pending" || bad "$(classify NOPE '')"
[ "$(classify J9 failed)" = pipeline ] && ok "rc≠0 + 표시 없음 → pipeline" || bad "$(classify J9 failed)"

echo "=== 10. ts: 재실행이 과학적 실패(TS 없음)로 끝남 → rc=0 (§9.3: 기록된 실패)"
plan J10 ts exc_err noTS
run_case 10 J10
[ $RC -eq 0 ] && ok "rc=0 (worker 가 done 으로 적고 정리한다)" || bad "rc=$RC"
[ -f "$T/scratch/jobs/J10/.retry1_ts" ] && [ -f "$T/scratch/jobs/J10/.fail_ts" ] && ok ".retry1_ts + .fail_ts(TS 없음)" || bad "표시"
[ "$(classify J10 done)" = engine_abnormal ] && ok "분류 engine_abnormal (첫 시도의 비정상 ORCA 출력이 TS 트리에 남아 있다 — §10.2)" || bad "분류 $(classify J10 done)"

echo "=== 11. 실패를 쓰고 §9.3 판정 전에 끊김 → 다시 들어오면 재실행한다"
mkdir -p "$T/scratch/jobs/J11/ts"
echo "autodE exception: CouldNotGetProperty: Could not get energy" > "$T/scratch/jobs/J11/.fail_ts"
printf 'x\nORCA finished by error termination in LEANSCF\n' > "$T/scratch/jobs/J11/ts/z_hess_orca.out"
plan J11 ts ok
run_case 11 J11
[ $RC -eq 0 ] && [ -f "$T/scratch/jobs/J11/.done_label" ] && [ -f "$T/scratch/jobs/J11/.retry1_ts" ] && ok "재진입에서 재실행 → 사슬 완료" || bad "rc=$RC"
grep -q 'J11 ts' "$T/RETRIES.md" && ok "RETRIES.md 기록" || bad "RETRIES.md"

echo "=== 12. 재실행 도중 끊김(.retry1 만 있음) → 다시 돌린 결과가 또 인프라 실패면 rc=1"
mkdir -p "$T/scratch/jobs/J12/ts"; echo "autodE exception: X" > "$T/scratch/jobs/J12/.retry1_ts"
plan J12 ts exc_err
run_case 12 J12
[ $RC -eq 1 ] && ok "rc=1 (infra_fail)" || bad "rc=$RC"
[ "$(grep -c '^ts$' "$T/scratch/jobs/J12/calls")" -eq 1 ] && ok "세 번째 시도 없음" || bad "ts 호출 $(grep -c '^ts$' "$T/scratch/jobs/J12/calls")"

echo "=== 13. sp 시간이 timing.tsv 에 남는다"
grep -qP '^sp\t[0-9]+\t[0-9]+\t' "$T/scratch/jobs/J1/timing.tsv" 2>/dev/null && ok "sp 줄 있음" || bad "sp 줄 없음"
[ "$(grep -c '^sp' "$T/scratch/jobs/J4/timing.tsv")" -eq 2 ] && ok "재실행한 sp 는 두 줄" || bad "J4 sp 줄 $(grep -c '^sp' "$T/scratch/jobs/J4/timing.tsv")"

echo "=== 14. 거두어 간 반응(harvested.list) → rc=4, 아무것도 안 돌림"
mkdir -p "$T/q"; echo J14 > "$T/q/harvested.list"
CASE_Q="$T/q" run_case 14 J14
[ $RC -eq 4 ] && [ ! -e "$T/scratch/jobs/J14" ] && ok "rc=4 · 폴더도 만들지 않음" || bad "rc=$RC"

echo "=== 15. 정리된 반응인데 단계 표시가 빠짐 → rc=4, 돌리지 않음"
mkdir -p "$T/scratch/jobs/J15"; echo '{}' > "$T/scratch/jobs/J15/.packed"
run_case 15 J15
[ $RC -eq 4 ] && [ ! -f "$T/scratch/jobs/J15/calls" ] && ok "rc=4 · ts 를 돌리지 않음" || bad "rc=$RC"

echo "=== 16. 코어 수가 cpus_per_task 와 다르면 → rc=1, 표식 없음 (§2)"
CASE_CPUS=4 run_case 16 J16
[ $RC -eq 1 ] && grep -q 'cores mismatch: SLURM_CPUS_PER_TASK=4' "$T/J16.log" && ok "rc=1 · cores mismatch" || bad "rc=$RC"
[ -z "$(ls -A "$T/scratch/jobs/J16" 2>/dev/null)" ] && ok "표식·파일 없음" || bad "남은 것: $(ls -A "$T/scratch/jobs/J16")"
CASE_CPUS= run_case 16b J16b
[ $RC -eq 1 ] && grep -q 'cores mismatch: SLURM_CPUS_PER_TASK=unset' "$T/J16b.log" && ok "값이 없어도 rc=1" || bad "rc=$RC"

echo; echo "=== 결과: 통과 $PASS · 실패 $FAIL ==="
[ "$FAIL" -eq 0 ] && rm -rf "$T" || echo "시험 폴더: $T"
exit $(( FAIL > 0 ))
