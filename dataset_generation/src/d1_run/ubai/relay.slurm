#!/bin/bash
#SBATCH --job-name=d1r
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --partition=cpu1,cpu2
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --output=/path/to/work/d1/d1_scratch/queue/relaylog/relay_%j.out
# =====================================================================
# ubai/relay.slurm — generation relay of the DFT run (stage 1) on the Slurm cluster. On the PBS cluster the command
#     /bin/bash nurion/main_submit.sh cycle
# was run on the login node every 48 h; here a job on a compute node runs it instead. Closing · re-tidying ·
# interim check · harvest · quota · code backup · preflight · submission are the PBS-cluster code unchanged
# (main_submit.sh cycle --no-submit, main_submit.sh submit, cycle_tools.py plan). What the relay adds:
#   - It queues the next relay first (afterany: this job, singleton on the same name), so the chain continues
#     wherever this job dies. After the workers are submitted, the next relay is moved behind them
#     (a new one is submitted and the old one removed).
#   - Fingerprint check: HALT if it differs from the previous generation. cmd_stale is not called (a single
#     unreadable fingerprint would move all 190 unfinished rows to jobs_stale/ and restart them from the start).
#     If equal, gen/<n>/fingerprint.json is written in the same form as cmd_stale writes it.
#   - Generation size: the worker count of cycle_tools plan is cut to min(rows left, W_MAX=10, submit room)
#     (10 in parallel). The original value is kept in plan_rule.tsv.
#   - Generation report (gen/<k>/report.txt) and stop rules.
# Stops (no next relay): RELAY_DONE (no rows left) · STOPPED (STOP · STOP_NOW — same meaning as on the PBS cluster)
#   · RELAY_HALT (needs a human).
#   HALT blocks only new submissions. If workers are running, the next relay closes and harvests that
#   generation, then stops.
# First run (migration from the PBS cluster to the Slurm cluster):
#     sbatch --export=ALL,MODE=bootstrap,DRY_RUN=1 ubai/relay.slurm      preview only (changes nothing)
#     sbatch --export=ALL,MODE=bootstrap ubai/relay.slurm                 migrate + submit generation 2
# By hand:  status: cat $Q/RELAY_STATUS; tail $Q/log/relay.log; squeue -u $USER
#           restart after HALT: fix the cause, rm $Q/RELAY_HALT; sbatch ubai/relay.slurm
# Logs: $Q/relaylog/relay_<job>.out, $Q/relaylog/{cycle,plan,submit}_g<gen>_<job>.log,
#       $Q/log/relay.log (one line per event)
# =====================================================================
if [ -z "${D1_CLEAN:-}" ]; then            # do not carry over the submitting shell's environment (the PBS cluster gave each job a fresh login shell)
    mapfile -t keep < <(env | grep -E '^(SLURM_[A-Za-z0-9_]+|MODE|DRY_RUN)=')
    exec env -i HOME="$HOME" USER="${USER:-$(id -un)}" LOGNAME="${USER:-$(id -un)}" PATH=/usr/bin:/bin LANG=C D1_CLEAN=1 \
        "${keep[@]}" /bin/bash "$0" "$@"
fi
set -uo pipefail
B=/path/to/work/d1; R=$B/d1_run; U=$R/ubai; S=$B/d1_scratch; Q=$S/queue
MODE=${MODE:-relay}; DRY_RUN=${DRY_RUN:-0}
ME=${SLURM_JOB_ID:?SLURM_JOB_ID}
SELF=$U/relay.slurm
cd "$R" || exit 2
source "$R/nurion/env.sh" || exit 2
source "$U/relay.conf" || exit 2
PY=$D1_PY; CONFIG=$R/config_run.yaml; export D1P_CONFIG=$CONFIG
TASKS_FILE=$R/tasks_all.csv
RL=$Q/relaylog; mkdir -p "$RL" "$Q/log"
LOG=$Q/log/relay.log
SUCC=""          # the next relay already queued
LIVE=""          # worker jobs now in squeue (excluding those completing)
MS() { D1_RUN_DIR=$R bash "$R/nurion/main_submit.sh" "$@"; }

note() { local m="[$(date '+%F %T')] $*"; echo "$m"; echo "$m (relay $ME)" >> "$LOG"; }
setstatus() {
    printf '%s %s relay=%s gen=%s next=%s — %s\n' "$(date '+%F %T')" "$1" "$ME" "$(cat "$Q/gen/current" 2>/dev/null)" "${SUCC:-none}" "$2" \
        > "$Q/RELAY_STATUS.tmp" && mv -f "$Q/RELAY_STATUS.tmp" "$Q/RELAY_STATUS"
}
sb() { env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" PATH=/usr/bin:/bin LANG=C sbatch --parsable "$@"; }
rearm() {   # $1 = job ids to wait for (space-separated), $2 = delay in minutes (optional).
    # If a next relay is already queued, only its dependency is changed (no extra submit slot needed).
    # Otherwise a new next relay is submitted and the old one removed (this briefly uses one more slot —
    # the generation size leaves one slot free for it).
    local ids=$1 later=${2:-} dep="afterany:$ME" j new tries=0
    for j in $ids; do dep="$dep:$j"; done
    if [ "$DRY_RUN" = 1 ]; then note "(보기만) 다음 relay: $dep${later:+ · +${later}분}"; return 0; fi
    if [ -n "$SUCC" ] && squeue -h -j "$SUCC" -o %t 2>/dev/null | grep -qx PD \
       && scontrol update JobId="$SUCC" Dependency="$dep,singleton" ${later:+StartTime=now+${later}minutes} >/dev/null 2>&1; then
        printf '%s\tafter=%s\t%s\t%s\tupdated\n' "$SUCC" "$ME" "$dep${later:+ begin+${later}m}" "$(date -Is)" >> "$Q/gen/relay_chain.tsv"
        return 0
    fi
    while :; do
        new=$(sb -J d1r --dependency="$dep,singleton" ${later:+--begin=now+${later}minutes} "$SELF" 2>&1)
        [[ "$new" =~ ^[0-9]+$ ]] && break
        tries=$((tries+1)); note "다음 relay 제출 실패 ($tries): $(echo "$new" | tr '\n' ' ')"
        [ $tries -ge 5 ] && return 1
        sleep 30
        dep="afterany:$ME"                         # ids that vanished meanwhile break the dependency — keep live ones
        for j in $ids; do squeue -h -j "$j" -o %A 2>/dev/null | grep -qx "$j" && dep="$dep:$j"; done
    done
    [ -n "$SUCC" ] && scancel "$SUCC" 2>/dev/null
    SUCC=$new
    printf '%s\tafter=%s\t%s\t%s\n' "$SUCC" "$ME" "$dep${later:+ begin+${later}m}" "$(date -Is)" >> "$Q/gen/relay_chain.tsv"
    return 0
}
cancel_next() { [ -n "$SUCC" ] && [ "$DRY_RUN" != 1 ] && scancel "$SUCC" 2>/dev/null; SUCC=""; }
halt() {    # block new submissions; with running workers the next relay stays behind them (close, harvest, stop)
    if [ "$DRY_RUN" != 1 ]; then echo "$(date -Is) relay $ME (gen $(cat "$Q/gen/current" 2>/dev/null)): $*" > "$Q/RELAY_HALT"; fi
    if [ -n "$LIVE" ]; then rearm "$LIVE" || true; else cancel_next; fi
    setstatus HALT "$*"; note "HALT: $*"
    exit 1
}

# ---------------------------------------------------------------- 0. lock · queue the next relay
note "=== relay 시작 MODE=$MODE DRY_RUN=$DRY_RUN · $(hostname -s) · gen/current=$(cat "$Q/gen/current" 2>/dev/null)"
if [ -f "$Q/RELAY_DONE" ]; then note "RELAY_DONE 이 있다 — 아무것도 하지 않는다"; exit 0; fi
LK=$Q/relay.lock
SQ=$(squeue -h -u "$USER" -o '%A %j %t' </dev/null 2>/dev/null) && echo "$SQ" | awk '{print $1}' | grep -qx "$ME" || SQ=""
# There must be only one chain: the last line of gen/relay_chain.tsv is the "official next relay". If that job is
# still in squeue and is not this job, this job is a duplicate (one more submitted by hand while a relay was running).
# A relay submitted by hand after HALT continues, because the official next relay was removed.
last=$(tail -1 "$Q/gen/relay_chain.tsv" 2>/dev/null | cut -f1)
for i in $(seq 1 60); do                      # wait inside the job if the controller briefly does not answer (up to 60 min)
    [ -n "$SQ" ] && break
    [ "$i" = 1 ] && note "squeue 를 믿을 수 없다 — 1분마다 다시 (최대 60분)"
    sleep 60
    SQ=$(squeue -h -u "$USER" -o '%A %j %t' </dev/null 2>/dev/null) && echo "$SQ" | awk '{print $1}' | grep -qx "$ME" || SQ=""
done
fail_nonext() {   # the official next relay could not be queued — do not end silently
    echo "$(date -Is) relay $ME: $* — 다음 relay 없음" > "$Q/RELAY_HALT"; setstatus HALT "$* — 다음 relay 없음"; note "HALT: $*"; exit 1
}
if [ -z "$SQ" ]; then
    note "squeue 를 60분 동안 믿을 수 없다 — 10분 뒤 다시"
    if [ "$DRY_RUN" != 1 ] && { [ -z "$last" ] || [ "$last" = "$ME" ]; }; then rearm "" 10 || fail_nonext "squeue · sbatch 가 되지 않는다"; fi
    exit 0
fi
if [ -n "$last" ] && [ "$last" != "$ME" ] && echo "$SQ" | awk '$2=="d1r" {print $1}' | grep -qx "$last"; then
    note "공식 다음 relay 는 $last 다 — 이 잡($ME)은 중복이라 아무것도 하지 않는다"; exit 0
fi
if [ -n "$last" ] && [ "$last" != "$ME" ] && [ "$DRY_RUN" != 1 ]; then   # manual restart (after HALT): reset this generation's run count and report rule once
    c0=$(cat "$Q/gen/current" 2>/dev/null)
    if [[ "$c0" =~ ^[0-9]+$ ]]; then
        for f in relay_runs fill_tries; do [ -f "$Q/gen/$c0/$f" ] && mv "$Q/gen/$c0/$f" "$Q/gen/$c0/$f.before_$ME"; done
        [ -f "$Q/gen/$c0/report.txt" ] && echo "$(date -Is) 손으로 다시 시작한 relay $ME — 이 보고의 멈춤 규칙은 한 번 넘긴다" > "$Q/gen/$c0/report.ack"
    fi
    note "손으로 다시 시작한 relay (공식 다음 relay ${last} 가 squeue 에 없다) — 세대 ${c0:-?} 의 relay 횟수를 새로 센다"
fi
if ! mkdir "$LK" 2>/dev/null; then
    o=$(cat "$LK/owner" 2>/dev/null)
    if [ -n "$o" ] && [ "$o" != "$ME" ] && echo "$SQ" | awk -v o="$o" '$1==o && $3!="CG"' | grep -q .; then
        note "잠금 $LK 의 주인 $o 가 아직 돈다 — 10분 뒤 다시"
        if [ "$DRY_RUN" != 1 ] && [ "$last" = "$ME" ]; then rearm "" 10 || fail_nonext "잠금 주인이 도는 중이고 sbatch 가 되지 않는다"; fi
        exit 0
    fi
    note "주인 없는 잠금을 넘겨받는다 (옛 주인 ${o:-?})"
fi
echo "$ME" > "$LK/owner"
trap '[ "$(cat "$LK/owner" 2>/dev/null)" = "$ME" ] && rm -rf "$LK"' EXIT
rearm "" || { note "다음 relay 를 예약하지 못했다 — 아무것도 내지 않고 멈춘다"; setstatus HALT "다음 relay 를 예약하지 못했다"; exit 1; }
cur=$(cat "$Q/gen/current" 2>/dev/null)
[[ "$cur" =~ ^[0-9]+$ ]] || halt "gen/current 를 읽을 수 없다: '$cur'"
# ---------------------------------------------------------------- 1. are worker jobs still present?
wk() { echo "$SQ" | awk '$2=="d1w" || $2=="d1c" || $2=="d1v" || $2=="d1S"'; }
LIVE=$(wk | awk '$3!="CG" {print $1}' | tr '\n' ' ')
if [ "$DRY_RUN" != 1 ]; then                  # (after LIVE is known: HALT leaves the next relay behind running workers)
    echo "$ME $(date -Is)" >> "$Q/gen/$cur/relay_runs"
    [ "$(wc -l < "$Q/gen/$cur/relay_runs")" -le 8 ] || halt "세대 $cur 에서 relay 가 8번 넘게 돌았다 ($Q/gen/$cur/relay_runs)"
fi
adopt() {   # $1 = generation. Adds to jobs.tsv the submissions cut off before their job id was recorded
            # (found via the --comment of the qsub shim). If cap entries are already listed, extra jobs are
            # cancelled while pending (PD), so workers never exceed cap
    local g=$1 id c st capg
    touch "$Q/gen/$g/jobs.tsv"; capg=$(cat "$Q/gen/$g/cap" 2>/dev/null || echo 999)
    while IFS="|" read -r id c st; do
        [[ "$c" == "d1 gen=$g" || "$c" == "d1 gen=$g "* ]] || continue          # qsub shim: "d1 gen=<generation> <tag>"
        cut -f1 "$Q/gen/$g/jobs.tsv" | grep -qx "$id" && continue
        if [ "$(wc -l < "$Q/gen/$g/jobs.tsv")" -ge "$capg" ] && [ "$st" = PD ]; then
            scancel "$id" 2>/dev/null && { echo "$(date -Is) gen=$g d1w 남는 잡 취소 (relay $ME, cap $capg) $id.pbs" >> "$Q/submissions.log"; note "cap $capg 을 넘는 대기 worker $id 를 지웠다"; }
            continue
        fi
        printf '%s\t0\t99\t%s\n' "$id" "$(date -Is)" >> "$Q/gen/$g/jobs.tsv"
        echo "$(date -Is) gen=$g d1w size=0-99 slots=1 adopted (relay $ME) $id.pbs" >> "$Q/submissions.log"
        note "jobs.tsv 에 없던 worker $id 를 세대 $g 에 적었다"
    done < <(squeue -h -u "$USER" -n d1w -o '%A|%k|%t' 2>/dev/null)
}
if [ -n "$LIVE" ]; then
    cap=$(cat "$Q/gen/$cur/cap" 2>/dev/null || echo 0)
    [ "$DRY_RUN" != 1 ] && [ "$cap" -gt 0 ] && adopt "$cur"
    have=$(wc -l < "$Q/gen/$cur/jobs.tsv" 2>/dev/null || echo 0)
    if [ "$DRY_RUN" != 1 ] && [ "$have" -lt "$cap" ] && [ ! -f "$Q/RELAY_HALT" ] && [ ! -f "$Q/STOP" ] && [ ! -f "$Q/STOP_NOW" ]; then
        n_fill=$(( $(cat "$Q/gen/$cur/fill_tries" 2>/dev/null || echo 0) + 1 )); echo "$n_fill" > "$Q/gen/$cur/fill_tries"
        [ "$n_fill" -le 5 ] || halt "세대 $cur 의 worker 를 $cap 개까지 채우지 못했다 (5번)"
        cnt=$(squeue -h -u "$USER" -r 2>/dev/null | wc -l); room=$(( SUBMIT_CAP - cnt - 1 ))
        add=$(( cap - have )); [ "$add" -gt "$room" ] && add=$room
        if [ "$add" -ge 1 ]; then
            awk -F'\t' -v OFS='\t' -v w="$(( have + add ))" 'NR==1{print; next} {$6 = w; print}' "$Q/gen/$cur/plan.tsv" > "$Q/gen/$cur/plan.tsv.tmp" \
                && mv "$Q/gen/$cur/plan.tsv.tmp" "$Q/gen/$cur/plan.tsv"
            note "세대 $cur: worker $have / $cap — $add 개 더 낸다 (main_submit.sh submit · 제출 자리 $room)"
            MS submit >> "$RL/submit_g${cur}_$ME.log" 2>&1 || note "  submit rc≠0 — $RL/submit_g${cur}_$ME.log"
            adopt "$cur"
        else
            note "세대 $cur: worker $have / $cap — 제출 자리가 없어 이번에는 채우지 않는다 (squeue $cnt)"
        fi
        if SQ2=$(squeue -h -u "$USER" -o '%A %j %t' </dev/null 2>/dev/null) && echo "$SQ2" | awk '{print $1}' | grep -qx "$ME"; then
            SQ=$SQ2; LIVE=$(wk | awk '$3!="CG" {print $1}' | tr '\n' ' ')
        fi                                     # if squeue fails keep the earlier LIVE (so the next relay does not miss workers)
    fi
    rearm "$LIVE" || halt "다음 relay 를 worker 뒤로 옮기지 못했다"
    setstatus RUNNING "세대 $cur worker $(echo $LIVE | wc -w)개가 돈다 · 다음 relay $SUCC 는 그 뒤"
    note "worker 잡이 아직 있다 ($(echo $LIVE | wc -w)개) — 다음 relay $SUCC 를 그 뒤로 미루고 끝"
    exit 0
fi
for i in $(seq 1 60); do                      # until completing (CG) jobs are gone (up to 60 min)
    [ -z "$(wk | awk '$3=="CG"')" ] && break
    [ "$i" = 1 ] && note "끝나는 중인 worker 잡을 기다린다: $(wk | awk '$3=="CG"{print $1}' | tr '\n' ' ')"
    sleep 60; SQ=$(squeue -h -u "$USER" -o '%A %j %t' </dev/null 2>/dev/null) || SQ="$ME d1r R"
done
[ -z "$(wk | awk '$3=="CG"')" ] || { note "60분이 지나도 끝나는 중인 잡이 있다 — 15분 뒤 다시"; rearm "" 15; exit 0; }
for i in $(seq 1 6); do                       # cmd_close stops if a heartbeat was updated within the last 5 min
    nw=$(find "$Q/workers" -maxdepth 1 -name '*.alive' -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
    [ -z "$nw" ] && break
    age=$(( $(date +%s) - ${nw%.*} )); [ "$age" -ge 310 ] && break
    sleep $(( 310 - age + 5 ))
done

# ---------------------------------------------------------------- 2. migration from the PBS cluster (MODE=bootstrap, once)
migrate() {
    local stamp; stamp=$(date +%Y%m%d_%H%M%S)
    note "--- 누리온 → UBAI 이전 (DRY_RUN=$DRY_RUN)"
    [ "$cur" = 1 ] && [ -f "$Q/gen/1/closed" ] || halt "이전 전제가 아니다: gen/current=$cur · gen/1/closed $( [ -f "$Q/gen/1/closed" ] && echo 있음 || echo 없음)"
    [ -s "$U/quota_base.txt" ] || halt "lfs shim 기준(ubai/quota_base.txt)이 없다 — ubai/check.slurm 을 먼저"
    # 2a. park preview (read-only): rows the migration close would park under the default park rule (D1_PARK_MIN_H=24)
    "$PY" - "$Q" "$CONFIG" "$TASKS_FILE" > "$RL/migrate_park_preview_$ME.tsv" <<'PY' || halt "park 미리 보기 실패"
import os, sys, tempfile, csv
from pathlib import Path
sys.path.insert(0, os.getcwd())
import yaml, cycle_tools as C
q = Path(sys.argv[1]); cfg = yaml.safe_load(open(sys.argv[2]))
tasks = {t["task_id"]: t for t in csv.DictReader(open(sys.argv[3]))}
jobs = Path(cfg["scratch"]) / "jobs"
print("task\towner\tdefault_rule_would_park\twhy")
for c in sorted(p for p in (q / "claims").iterdir() if ".takeover." not in p.name):
    o = (c / "owner").read_text().split() if (c / "owner").is_file() else []
    own = o[0].split(".")[0] if o else ""
    t_end = int((c / "owner").stat().st_mtime) if (c / "owner").is_file() else int(c.stat().st_mtime)
    att = q / "attempts" / c.name
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(att.read_text() if att.is_file() else "")
        f.write(f"end gen=1 job={own} t={t_end} reason=killed closed_by=cycle\n")
    why = C.park_decision(C.parse_attempts(Path(f.name)), C.progress_log(jobs / tasks.get(c.name, {}).get("job_id", c.name)))
    os.unlink(f.name)
    print(f"{c.name}\t{own}\t{'yes' if why else 'no'}\t{why or ''}")
PY
    note "  claim $(($(wc -l < "$RL/migrate_park_preview_$ME.tsv") - 1))개 · 기본 규칙이면 park: $(awk -F'\t' '$3=="yes"{printf "%s ", $1}' "$RL/migrate_park_preview_$ME.tsv")(→ $RL/migrate_park_preview_$ME.tsv; 이전 닫기는 park 판정 없이)"
    # 2b. are exactly 190 rows left after migration? (simulated: park the 34 dimethylcyclooctyne rows, release the long list, keep skl)
    "$PY" - "$Q" "$CONFIG" "$TASKS_FILE" "$U/rows190.txt" "$U/rows34_dpp.txt" <<'PY' || halt "이전 뒤 남을 행이 190 이 아니다"
import os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
import yaml, cycle_tools as C, ledger as LG
q = Path(sys.argv[1]); cfg = yaml.safe_load(open(sys.argv[2]))
r190 = set(Path(sys.argv[4]).read_text().split()); dpp = set(Path(sys.argv[5]).read_text().split())
rem = {t["task_id"] for t in C.remaining(cfg, q, Path(sys.argv[3]), LG.ledger_dir(cfg), include_long=True)}
after = rem - dpp - C.read_list(q / "skl.list")
print(f"  지금 남은 행 (long 포함) {len(rem)} · D'' {len(rem & dpp)} · 이전 뒤 {len(after)} · 190 과 같음: {after == r190}")
sys.exit(0 if after == r190 else 1)
PY
    # 2c. fingerprint: did only environment files change?
    "$PY" - "$R" "$Q" "$DRY_RUN" <<'PY' || halt "지문: 환경 파일 밖의 것이 바뀌었다"
import sys, json, time
from pathlib import Path
R, Q, dry = sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "1"
sys.path.insert(0, R)
import yaml, cycle_tools as C
fp = C.fingerprint(yaml.safe_load(open(f"{R}/config_run.yaml")))
prev = json.loads((Q / "gen" / "1" / "fingerprint.json").read_text())
bad = [k for k, v in fp["parts"].items() if str(v).startswith("읽지 못함") or v in ("없음", "?")]
changed = [k for k in fp["parts"] if prev["parts"].get(k) != fp["parts"][k]]
allowed = {"config_run.yaml", "nurion/env.sh", "nurion/worker.pbs", "venv_pip_freeze", "python"}
print(f"  지문 {prev['sha']} → {fp['sha']} · 바뀐 것 {', '.join(changed) or '없음'}" + (f" · 못 읽음 {bad}" if bad else ""))
if bad or not set(changed) <= allowed:
    sys.exit(3)
if not dry:
    g2 = Q / "gen" / "2"; g2.mkdir(parents=True, exist_ok=True)
    (g2 / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False))
    with open(Q / "log" / "stale.log", "a") as f:
        f.write(f"{time.strftime('%F %T')} gen=2 지문 {prev['sha']} → {fp['sha']} 바뀐 것 {','.join(changed)} · 옮김 0 · 남김 190"
                f" — 누리온 → UBAI 이전의 기준 (cmd_stale 대신 ubai/relay.slurm; 사용자 2026-10-13: 환경만 바꿔 이어 계산)\n")
PY
    if [ "$DRY_RUN" = 1 ]; then
        note "  (보기만) 할 일: quota.txt → quota.txt.nurion · 장부 code_backup → code_backup_nurion · gen 1 의 claim 80개 닫기"
        note "         (D1_PARK_MIN_H=1e9 — park 판정 없이; closed 는 누리온 줄을 남김) · 남은 workers/ → gen/1/workers_nurion_leftover/"
        note "         · D'' 34행 parked/ · cycle_tools longrelease · gen/2/fingerprint.json · 동일성 목록"
        return 0
    fi
    # 2d. apply the changes
    [ -f "$Q/quota.txt" ] && [ ! -e "$Q/quota.txt.nurion" ] && mv "$Q/quota.txt" "$Q/quota.txt.nurion"
    LDG=$B/home01/d1_ledger
    [ -d "$LDG/code_backup" ] && [ ! -e "$LDG/code_backup_nurion" ] && cp -a "$LDG/code_backup" "$LDG/code_backup_nurion"
    [ -e "$Q/gen/1/closed.nurion" ] || cp -p "$Q/gen/1/closed" "$Q/gen/1/closed.nurion"
    echo "$SQ" | awk '{print $1}' > "$Q/gen/alive.tmp"
    D1_PARK_MIN_H=1000000000 "$PY" cycle_tools.py close --config "$CONFIG" --gen 1 --alive "$Q/gen/alive.tmp" --tasks "$TASKS_FILE" \
        > "$RL/migrate_close_$ME.log" 2>&1 || halt "이전 닫기 실패 ($RL/migrate_close_$ME.log)"
    note "  $(tail -2 "$RL/migrate_close_$ME.log" | head -1)"
    { cat "$Q/gen/1/closed.nurion"; echo "UBAI 이전 $(cat "$Q/gen/1/closed") (relay $ME, park 판정 없이)"; } > "$Q/gen/1/closed.tmp" && mv "$Q/gen/1/closed.tmp" "$Q/gen/1/closed"
    wl=$(cd "$Q" && ls log/worker.*.log pbslog/* 2>/dev/null)
    if [ -n "$wl" ]; then
        W=$S/outbox/d1_gL_workerlogs.tar
        if ( cd "$Q" && tar -cf "$W.partial" $wl ) && [ "$(tar -tf "$W.partial" | wc -l)" -eq "$(echo "$wl" | wc -l)" ]; then
            mv "$W.partial" "$W" && ( cd "$Q" && rm -f $wl ) && note "  이전 전 worker 로그 (누리온 long 풀 + UBAI D0 대조) $(echo "$wl" | wc -l)개 → $W"
        else rm -f "$W.partial"; note "  ⚠ 누리온 worker 로그를 묶지 못했다 — 그대로 둔다"; fi
    fi
    mkdir -p "$Q/gen/1/workers_nurion_leftover"
    find "$Q/workers" -mindepth 1 -maxdepth 1 -exec mv -t "$Q/gen/1/workers_nurion_leftover/" {} + 2>/dev/null
    note "  남은 누리온 worker 기록 $(ls "$Q/gen/1/workers_nurion_leftover" | wc -l)개 → gen/1/workers_nurion_leftover/"
    local pf=$Q/log/dpp_parked_$stamp.txt np=0 t
    { echo "# D'' 잘린 행 park (사용자 결정 2026-10-13: UBAI 이어 계산은 잘린 224행 − D'' 34행 = 190행). 행 $(wc -l < "$U/rows34_dpp.txt")개"
      echo "# 되돌리기: 아래 행의 \$Q/parked/<id> 삭제"; } > "$pf"
    while read -r t; do
        [ -e "$Q/done/$t" ] || [ -e "$Q/failed/$t" ] || [ -e "$Q/parked/$t" ] && continue
        echo "D'' 입체 뒤섞임 — 사용자 결정 2026-10-13 KST: UBAI 이어 계산(190행)에서 뺌, 고친 뒤 다시 계산" > "$Q/parked/$t"
        echo "$t" >> "$pf"; np=$((np+1))
    done < "$U/rows34_dpp.txt"
    note "  D'' $np 행 parked (목록 $pf)"
    "$PY" cycle_tools.py longrelease --config "$CONFIG" > "$RL/migrate_longrelease_$ME.log" 2>&1 || halt "longrelease 실패"
    note "  $(tail -1 "$RL/migrate_longrelease_$ME.log")"
    [ -z "$(sort "$Q/long.list" | comm -12 - <(sort "$U/rows190.txt"))" ] || halt "190행 중 long 목록에 남은 것이 있다"
    ( cd / && { find "$D1_ENV_ROOT/autodE" -type f ! -path '*/transition_states/lib/*' ! -path '*/.git/*' ! -name '*.pyc' -print0
                find "$D1_REPO/D1_build/d1_autode_pilot" "$D1_REPO/label_true/scripts" "$D1_REPO/analysis/espley_xtb_repro" \
                     "$D1_REPO/analysis/b3lyp_full/build_strategy" -type f \( -name '*.py' -o -name '*.sh' \) -print0
                printf '%s\0' "$D1_REPO/labels_all.json" "$XTB_BIN"; } | sort -z | xargs -0 sha256sum ) > "$U/premigration/identity.sha256"
    find /path/to/home/orca_6_1_1_avx2 -type f -printf '%P %s %T@\n' | sort > "$U/premigration/orca_stat.txt"
    note "  동일성 목록: 파일 $(wc -l < "$U/premigration/identity.sha256")개 sha256 + ORCA $(wc -l < "$U/premigration/orca_stat.txt")개 크기·시각"
    echo "$(date -Is) relay $ME: 누리온 → UBAI 이전 끝" > "$Q/.ubai_migrated"
    note "--- 이전 끝"
}
if [ "$MODE" = bootstrap ] && [ ! -f "$Q/.ubai_migrated" ]; then
    migrate
    if [ "$DRY_RUN" = 1 ]; then
        note "(보기만) preflight:"
        "$PY" preflight.py > "$RL/preflight_dry_$ME.log" 2>&1; note "  preflight rc=$? · 실패 줄: $(grep -c '\[FAIL\]' "$RL/preflight_dry_$ME.log") ($RL/preflight_dry_$ME.log)"
        setstatus DRY "이전 미리 보기 끝 — $RL/relay_$ME.out"; note "=== 보기만 끝 (아무것도 바꾸지 않았다)"; exit 0
    fi
elif [ ! -f "$Q/.ubai_migrated" ]; then
    halt "누리온 → UBAI 이전을 아직 하지 않았다 (MODE=bootstrap 으로 한 번 낼 것)"
fi
[ "$DRY_RUN" = 1 ] && { note "DRY_RUN 은 bootstrap 에서만 — 끝"; exit 0; }

# ---------------------------------------------------------------- 3. close · harvest the generation (main_submit.sh cycle --no-submit of the PBS cluster)
k=$cur
CL=$RL/cycle_g${k}_$ME.log
for try in 1 2 3 4 5; do
    MS cycle --no-submit > "$CL" 2>&1; rc=$?
    [ $rc -eq 0 ] && break
    if grep -q '하트비트가' "$CL"; then note "cycle: 하트비트가 아직 새롭다 — 2분 뒤 다시 ($try)"; sleep 120; continue; fi
    halt "main_submit.sh cycle --no-submit rc=$rc ($CL)"
done
[ $rc -eq 0 ] || halt "cycle 이 5번 모두 하트비트 때문에 멈췄다 ($CL)"
note "cycle 끝: $(grep -E '닫기|거두기|harvest|묶음|쿼터|⚠' "$CL" | head -6 | tr '\n' ' ' | cut -c1-400)"
grep -qE '⚠ (초기 점검|중간 점검)' "$CL" && QA=1 || QA=0
read -r qf qfl qkb qkbl qt < "$Q/quota.txt" 2>/dev/null
[[ "${qkbl:-}" =~ ^[0-9]+$ && "${qt:-}" =~ ^[0-9]+$ ]] && [ $(( $(date +%s) - qt )) -lt 3600 ] || halt "쿼터를 읽지 못했다 (save_quota → $Q/quota.txt: '$(cat "$Q/quota.txt" 2>/dev/null)')"
free_gb=$(( (qkbl - qkb) / 1048576 ))
note "쿼터 (lfs shim): $(( qkb / 1048576 )) / $(( qkbl / 1048576 )) GiB · 파일 $qf / $qfl"
if [ -f "$Q/STOP" ] || [ -f "$Q/STOP_NOW" ]; then
    cancel_next; setstatus STOPPED "$(head -1 "$Q/STOP" 2>/dev/null)"; note "STOP 이 있다 — 닫고 거둔 뒤 멈춘다 (다음 relay 없음)"; exit 0
fi
[ -f "$Q/RELAY_HALT" ] && { cancel_next; setstatus HALT "(닫고 거둠) $(cat "$Q/RELAY_HALT")"; note "RELAY_HALT 가 있다 — 닫고 거둔 뒤 멈춘다"; exit 1; }
[ "$QA" = 0 ] || halt "중간 점검이 실패했다 — 누리온 cycle 이면 제출하지 않는다 ($CL)"
[ "$free_gb" -ge "$MIN_FREE_GB" ] || halt "쿼터 여유 ${free_gb} GiB < ${MIN_FREE_GB} GiB"

# ---------------------------------------------------------------- 4. generation report (Slurm-cluster generations only)
if [ "$k" -ge 2 ] && [ -s "$Q/gen/$k/jobs.tsv" ] && [ ! -f "$Q/gen/$k/report.txt" ]; then
    ids=$(cut -f1 "$Q/gen/$k/jobs.tsv" | sort -u)
    inids() { awk -v L="$(echo $ids)" 'BEGIN{n=split(L,a," "); for(i=1;i<=n;i++) w[a[i]]=1} ($1 in w){c++} END{print c+0}'; }
    starts=$(awk -v L="$(echo $ids)" 'BEGIN{n=split(L,a," "); for(i=1;i<=n;i++) w[a[i]]=1}
             {for(i=1;i<=NF;i++){split($i,kv,"="); v[kv[1]]=kv[2]}} (v["job"] in w){s+=v["n_claims"]} END{print s+0}' "$Q/gen/$k/workers.tsv" 2>/dev/null)
    nd=$(cat "$Q"/done/* 2>/dev/null | inids); nfl=$(cat "$Q"/failed/* 2>/dev/null | inids); nb=$(cat "$Q"/log/badnode.* 2>/dev/null | inids)
    npk=$(grep -l "(세대 $k," "$Q"/parked/* 2>/dev/null | wc -l)
    echo "gen=$k workers=$(echo $ids | wc -w) starts=$starts done=$nd failed=$nfl badnode=$nb parked=$npk closed=$(date -Is)" > "$Q/gen/$k/report.txt"
    note "세대 $k 보고: $(cat "$Q/gen/$k/report.txt")"
fi
rep() { awk -v key="$2" '{for(i=1;i<=NF;i++){split($i,kv,"="); if(kv[1]==key) print kv[2]}}' "$Q/gen/$1/report.txt" 2>/dev/null; }

# ---------------------------------------------------------------- 5. fingerprint · identity
n=$(( k + 1 ))
"$PY" - "$R" "$Q" "$k" "$n" <<'PY' > "$RL/fp_g${n}_$ME.log" 2>&1 || halt "지문이 지난 세대와 다르다 — 돌리지 않는다 ($RL/fp_g${n}_$ME.log)"
import sys, json
from pathlib import Path
R, Q, k, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, R)
import yaml, cycle_tools as C
fp = C.fingerprint(yaml.safe_load(open(f"{R}/config_run.yaml")))
ref_f = Q / "gen" / str(n) / "fingerprint.json"
if not ref_f.is_file():
    ref_f = Q / "gen" / str(k) / "fingerprint.json"
ref = json.loads(ref_f.read_text())
bad = [p for p, v in fp["parts"].items() if str(v).startswith("읽지 못함") or v in ("없음", "?")]
changed = [p for p in fp["parts"] if ref["parts"].get(p) != fp["parts"][p]]
print(f"지문 {fp['sha']} · 기준 {ref_f} {ref['sha']} · 바뀐 것 {changed or '없음'} · 못 읽음 {bad or '없음'}")
if bad or fp["sha"] != ref["sha"]:
    sys.exit(3)
out = Q / "gen" / str(n) / "fingerprint.json"
if not out.is_file():
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fp, indent=1, ensure_ascii=False))
    print(f"잔재 규칙: 설정·스크립트·환경이 지난 세대와 같다 (지문 {fp['sha']}) — 옮길 것 없음, 이어 간다")
PY
note "$(head -1 "$RL/fp_g${n}_$ME.log")"
( cd / && sha256sum -c --quiet "$U/premigration/identity.sha256" ) > "$RL/ident_g${n}_$ME.log" 2>&1 \
    || halt "autodE · 저장소 · xtb 파일이 이전 때와 다르다 ($RL/ident_g${n}_$ME.log)"
diff <(find /path/to/home/orca_6_1_1_avx2 -type f -printf '%P %s %T@\n' | sort) "$U/premigration/orca_stat.txt" >> "$RL/ident_g${n}_$ME.log" 2>&1 \
    || halt "ORCA 설치가 이전 때와 다르다 ($RL/ident_g${n}_$ME.log)"

# ---------------------------------------------------------------- 6. plan · stop rules
other=$("$QSTAT" -u "$USER" 2>/dev/null | grep -c . || true)
"$PY" cycle_tools.py plan --config "$CONFIG" --gen "$n" --tasks "$TASKS_FILE" --other-jobs "$other" > "$RL/plan_g${n}_$ME.log" 2>&1 \
    || halt "cycle_tools plan 실패 ($RL/plan_g${n}_$ME.log)"
left=$(awk -F'\t' 'NR>1{s+=$5} END{print s+0}' "$Q/gen/$n/plan.tsv")
note "$(head -1 "$RL/plan_g${n}_$ME.log")"
summary190() {
    local d=0 f=0 p=0 o=0 t
    while read -r t; do
        if [ -e "$Q/done/$t" ]; then d=$((d+1)); elif [ -e "$Q/failed/$t" ]; then f=$((f+1)); elif [ -e "$Q/parked/$t" ]; then p=$((p+1)); else o=$((o+1)); fi
    done < "$U/rows190.txt"
    echo "190행: done $d · failed $f · parked $p · 그 밖 $o"
}
if [ "$left" -eq 0 ]; then
    s=$(summary190)
    { echo "$(date -Is) relay $ME: 남은 행이 없다 (세대 $k 까지). $s"
      [ -n "$(cd "$Q/parked" && ls | grep -xFf "$U/rows190.txt")" ] && echo "parked (누리온이면 long 풀 120시간이 맡았다 — 사용자 결정 필요): $(cd "$Q/parked" && ls | grep -xFf "$U/rows190.txt" | tr '\n' ' ')"
      echo "다음: \$D1_PY aggregate_run.py --final (sbatch 로)"; } > "$Q/RELAY_DONE"
    cancel_next; setstatus DONE "$s"; note "DONE: $s"; exit 0
fi
if [ "$k" -ge 2 ] && [ -f "$Q/gen/$k/report.txt" ] && [ ! -f "$Q/gen/$k/report.ack" ]; then   # report.ack: a manually restarted relay skips this once
    r_st=$(rep "$k" starts); r_dn=$(rep "$k" done); r_fl=$(rep "$k" failed); r_bn=$(rep "$k" badnode)
    [ "${r_st:-0}" -gt 0 ] || halt "세대 $k 에서 worker 가 한 행도 잡지 않았다 ($Q/gen/$k/report.txt)"
    [ "${r_fl:-0}" -lt 5 ] || halt "세대 $k 에서 rc≠0 실패가 ${r_fl}건 (≥ 5)"
    [ "${r_bn:-0}" -lt 3 ] || halt "세대 $k 에서 차단된 노드가 ${r_bn}개 (≥ 3)"
    if [ "$k" -ge 3 ] && [ -f "$Q/gen/$((k-1))/report.txt" ]; then
        p_dn=$(rep $((k-1)) done); p_fl=$(rep $((k-1)) failed)
        [ $(( ${r_dn:-0} + ${r_fl:-0} + ${p_dn:-0} + ${p_fl:-0} )) -gt 0 ] || halt "두 세대 연달아 끝난 행이 없다 (세대 $((k-1)) · $k)"
    fi
fi
[ "$n" -le "$MAX_GEN" ] || halt "세대 $n > MAX_GEN $MAX_GEN"

# ---------------------------------------------------------------- 7. generation size · submission (main_submit.sh submit of the PBS cluster)
cnt=$(squeue -h -u "$USER" -r 2>/dev/null | wc -l)          # per job element (including this relay and the queued next relay)
room=$(( SUBMIT_CAP - cnt - 1 ))                           # keep one slot for resubmitting the next relay
W=$left; [ "$W" -gt "$W_MAX" ] && W=$W_MAX; [ "$W" -gt "$room" ] && W=$room
if [ "$W" -lt 1 ]; then
    note "제출 자리가 없다 (squeue $cnt / $SUBMIT_CAP) — 30분 뒤 다시"; rearm "" 30 || fail_nonext "제출 자리가 없고 다음 relay 도 예약하지 못했다"; setstatus WAIT "제출 자리 없음"; exit 0
fi
cp -p "$Q/gen/$n/plan.tsv" "$Q/gen/$n/plan_rule.tsv"
awk -F'\t' -v OFS='\t' -v w="$W" 'NR==1{print; next} {$6 = w; print}' "$Q/gen/$n/plan_rule.tsv" > "$Q/gen/$n/plan.tsv.tmp" \
    && mv "$Q/gen/$n/plan.tsv.tmp" "$Q/gen/$n/plan.tsv"
echo "$W" > "$Q/gen/$n/cap.tmp" && mv "$Q/gen/$n/cap.tmp" "$Q/gen/$n/cap"
note "세대 $n: 남은 $left 행 · worker $W 개 (plan $(awk -F'\t' 'NR>1{s+=$6} END{print s+0}' "$Q/gen/$n/plan_rule.tsv") → min(남은 행, W_MAX $W_MAX, 제출 자리 $room)) · SPEED=$SPEED"
echo "$n" > "$Q/gen/current.tmp" && mv "$Q/gen/current.tmp" "$Q/gen/current"
MS submit > "$RL/submit_g${n}_$ME.log" 2>&1; src=$?
adopt "$n"
ids=$(cut -f1 "$Q/gen/$n/jobs.tsv" 2>/dev/null | tr '\n' ' ')
SQ=$(squeue -h -u "$USER" -o '%A %j %t' </dev/null 2>/dev/null)
LIVE=$(for j in $ids; do echo "$SQ" | awk -v j="$j" '$1==j {print j}'; done | tr '\n' ' ')
note "$(grep -E '제출|실패|FAIL' "$RL/submit_g${n}_$ME.log" | tail -3 | tr '\n' ' ' | cut -c1-300)"
if [ $src -ne 0 ]; then
    [ -n "$LIVE" ] || halt "main_submit.sh submit rc=$src, 낸 worker 없음 ($RL/submit_g${n}_$ME.log)"
    note "submit rc=$src — worker $(echo $LIVE | wc -w) / $W 개만 나갔다. 15분 뒤 다음 relay 가 채운다"
    rearm "" 15 || halt "다음 relay 를 예약하지 못했다"
    setstatus RUNNING "세대 $n worker $(echo $LIVE | wc -w)/$W (채우는 중)"; exit 0
fi
rearm "$LIVE" || halt "다음 relay 를 worker 뒤로 옮기지 못했다"
setstatus RUNNING "세대 $n worker $(echo $LIVE | wc -w)개 제출 · 다음 relay $SUCC 는 그 뒤"
note "=== 세대 $n 제출 끝: worker $(echo $LIVE | wc -w)개 ($ids) · 다음 relay $SUCC"
exit 0
