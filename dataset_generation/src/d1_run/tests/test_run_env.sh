#!/bin/bash
# =====================================================================
# test_run_env.sh: tests run_stage and run_sp of run_env.sh with a fake ORCA.
# The repository's pilot_env.sh is sourced unchanged (read only). The config is a test copy, so scratch and
# orca_bin are inside $T.
#
#   bash tests/test_run_env.sh           (a few seconds)
#
#   1  run_stage: on start, one line in attempts.tsv (stage, epoch, host, cores, job ID); the command runs after it
#   2  sp called through run_stage: an sp row in timing.tsv (6 columns, 8 cores)
#   3  run_sp order: the 4 standalone fragments run concurrently, and eda starts only after all have finished
#   4  if all 7 outputs terminated normally, .done_sp; calling again does not rerun ORCA (idempotent)
#   5  if eda terminates abnormally, .fail_sp has the same message as in pilot_env.sh; calling again reruns only eda
# =====================================================================
set -uo pipefail
RUN_DIR=$(cd "$(dirname "$0")/.." && pwd)
T=${TMPDIR:-/tmp}/d1_runenv.$$
rm -rf "$T"; mkdir -p "$T/bin" "$T/scratch/jobs"
case "$T" in /path/to/scratch/d1_scratch*|/home01/*) echo "시험 폴더가 실제 경로 안이다: $T"; exit 2;; esac
PASS=0; FAIL=0
ok()  { echo "  [OK]   $*"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL+1)); }

cat > "$T/bin/orca" <<'SH'
#!/bin/bash
# 가짜 ORCA: 시작·끝 시각을 남기고, $FAIL_ON 이름이면 비정상 종료
inp=$1; s=${inp%.inp}
echo "$(date +%s.%N) start $s" >> "$ORCA_LOG"
sleep 1
if [ "$s" = "${FAIL_ON:-}" ]; then echo "ORCA finished by error termination in SCF"; echo "$(date +%s.%N) end $s" >> "$ORCA_LOG"; exit 1; fi
echo "****ORCA TERMINATED NORMALLY****"
if [ "$s" = eda ]; then for f in eda_frag1 eda_frag2; do echo "****ORCA TERMINATED NORMALLY****" > $f.out; done; echo tmp > eda.tmp; fi
echo "$(date +%s.%N) end $s" >> "$ORCA_LOG"
SH
printf '#!/bin/bash\necho testnode\n' > "$T/bin/hostname"     # this container has no hostname command (the PBS cluster has one)
chmod +x "$T/bin/orca" "$T/bin/hostname"
python3 - "$RUN_DIR/config_run.yaml" "$T/config.yaml" "$T" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); t = sys.argv[3]
c.update(scratch=f"{t}/scratch", orca_bin=f"{t}/bin/orca", venv=None, conda_sh=None, conda_env=None)
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False, allow_unicode=True)
PY
PILOT=$(python3 -c "import yaml;print(yaml.safe_load(open('$RUN_DIR/config_run.yaml'))['repo_root'])")/D1_build/d1_autode_pilot
mkinputs() { mkdir -p "$T/scratch/jobs/$1/sp"; for s in eda frag1_dist frag2_dist frag1_rel frag2_rel; do echo "! x" > "$T/scratch/jobs/$1/sp/$s.inp"; done; }
call() {   # $1 = log name, the rest = run_stage arguments -> rc
    local n=$1; shift
    ( export PILOT_DIR="$PILOT" D1P_CONFIG="$T/config.yaml" SLURM_CPUS_PER_TASK=8 PBS_JOBID=777.pbs ORCA_LOG="$T/orca.$n.log"
      source "$RUN_DIR/run_env.sh" >/dev/null 2>&1
      [ "$SCRATCH" = "$T/scratch" ] || { echo "SCRATCH=$SCRATCH (시험 폴더가 아니다)"; exit 9; }
      run_stage "$@" ) > "$T/call.$n.log" 2>&1
}
JA=$T/scratch/jobs/A

echo "=== 1. run_stage 의 attempts.tsv"
mkdir -p "$JA"
call A A ts bash -c "tail -1 '$JA/attempts.tsv' | cut -f1 > '$JA/seen_at_start'"
[ "$(cat "$JA/seen_at_start" 2>/dev/null)" = ts ] && ok "명령이 돌 때 이미 attempts.tsv 에 ts 줄" || bad "attempts 가 명령보다 늦다 ($(cat "$JA/seen_at_start" 2>/dev/null))"
IFS=$'\t' read -r a1 a2 a3 a4 a5 < "$JA/attempts.tsv"
[ "$a1" = ts ] && [[ "$a2" =~ ^[0-9]+$ ]] && [ "$a3" = testnode ] && [ "$a4" = 8 ] && [ "$a5" = 777.pbs ] \
    && ok "열: 단계 · epoch · 호스트 · 코어 8 · 잡 ID" || bad "attempts 줄: $(head -1 "$JA/attempts.tsv")"
[ "$(cut -f1 "$JA/timing.tsv")" = ts ] && [ "$(awk -F'\t' '{print NF}' "$JA/timing.tsv")" = 6 ] && ok "timing.tsv 6열 그대로" || bad "timing: $(cat "$JA/timing.tsv")"

echo "=== 2·3·4. sp 를 run_stage 로: 순서 · 기록 · 멱등"
mkinputs A
call A A sp run_sp A; rc=$?
[ -f "$JA/.done_sp" ] && [ $rc -eq 0 ] && ok ".done_sp (rc=0)" || bad "rc=$rc, 표시: $(ls -a "$JA" | tr '\n' ' ')"
grep -qP '^sp\t[0-9]+\t[0-9]+\t0\t8\t' "$JA/timing.tsv" && ok "timing.tsv 에 sp 행 (rc 0, 코어 8)" || bad "sp 행 없음"
[ "$(grep -c '^sp' "$JA/attempts.tsv")" -eq 1 ] && ok "attempts.tsv 에 sp 줄" || bad "attempts sp 줄 $(grep -c '^sp' "$JA/attempts.tsv")"
python3 - "$T/orca.A.log" <<'PY' && ok "조각 4개가 동시에 돌고, 모두 끝난 뒤에 eda 시작" || bad "순서: $(cat "$T/orca.A.log" | tr '\n' ';')"
import sys
ev = [l.split() for l in open(sys.argv[1])]
st = {n: float(t) for t, k, n in ev if k == "start"}; en = {n: float(t) for t, k, n in ev if k == "end"}
fr = ["frag1_dist", "frag2_dist", "frag1_rel", "frag2_rel"]
assert set(st) == set(fr) | {"eda"}, st
assert max(st[f] for f in fr) < min(en[f] for f in fr), "조각이 동시에 돌지 않았다"
assert st["eda"] >= max(en[f] for f in fr), "eda 가 조각보다 먼저 시작했다"
PY
[ ! -e "$JA/sp/eda.tmp" ] && ok "임시 파일 정리 (원본 그대로)" || bad "*.tmp 남음"
n0=$(wc -l < "$T/orca.A.log"); rm -f "$JA/.done_sp"
call A A sp run_sp A
[ "$(wc -l < "$T/orca.A.log")" -eq "$n0" ] && [ -f "$JA/.done_sp" ] && ok "다시 부르면 ORCA 를 돌리지 않고 .done_sp" || bad "다시 돌렸다"

echo "=== 5. eda 비정상 종료"
JB=$T/scratch/jobs/B; mkinputs B
( export FAIL_ON=eda; call B B sp run_sp B ); rc=$?
[ $rc -ne 0 ] && [ -f "$JB/.fail_sp" ] && grep -q '^ORCA did not terminate normally: eda eda_frag1 eda_frag2$' "$JB/.fail_sp" \
    && ok ".fail_sp: $(cat "$JB/.fail_sp")" || bad "rc=$rc · $(cat "$JB/.fail_sp" 2>/dev/null)"
rm -f "$JB/.fail_sp"; n0=$(wc -l < "$T/orca.B.log")
call B B sp run_sp B
[ "$(tail -n +$((n0+1)) "$T/orca.B.log" | awk '$2=="start"{print $3}')" = eda ] && [ -f "$JB/.done_sp" ] \
    && ok "다시 부르면 eda 만 다시 돌고 .done_sp" || bad "다시 돈 것: $(tail -n +$((n0+1)) "$T/orca.B.log" | awk '$2=="start"{print $3}' | tr '\n' ' ')"

echo; echo "=== 결과: 통과 $PASS · 실패 $FAIL ==="
[ $FAIL -eq 0 ] && rm -rf "$T" || echo "시험 폴더를 남겨 둔다: $T"
exit $FAIL
