#!/bin/bash
# =====================================================================
# pack_job.sh <job_id>: check and pack a finished reaction folder. Called by worker_pool.sh and main_submit.sh cycle.
#
#   1. Check that the reaction is finished (.done_label or .fail_* must exist). Otherwise do nothing, rc=2.
#   2. If there is a label, run the independent check (verify_job.py) -> verify.json
#        gates.evaluate()       energy identity and closures (g1-g3), bond reference, geometry identity,
#                               SMD uniformity
#        method_lines.check_job SMD(water) 3 times, no %cpcm, smd true in the 4 standalone inputs, charge sum
#        label.json comparison  the 12 numbers the repository wrote = numbers re-read directly from the outputs
#                               (|Δ| <= 1e-6 kcal/mol)
#      (This must happen before packing: these checks read the inputs and outputs in sp/.)
#   3. Delete *.gbw (not needed once the label is done)
#   4. Pack all subfolders (ts/ ref/ sp/ stereo/ inputs/ label/ audit_view/ ...) and the node-local stage tars
#      ts.tar, sp.tar into a single archive.tgz.
#      Only if the listing inside the archive equals the originals exactly is .archive_ok written, and only after
#      that are the originals deleted.
#   5. Record in .packed. The small result files at the top level (label.json, *_result.json, *.xyz, timing.tsv,
#      .done_*/.fail_* markers) stay as they are; aggregate_run.py reads only these.
#
#   Only one process packs a given reaction (.packlock). Wherever it is interrupted, calling it again finishes it.
#   archive.tgz is never deleted: if it holds less than the originals, it is moved aside (archive.stale.*) and
#   the folder is packed again.
#   Undo: tar -xzf archive.tgz
#   rc: 0 packed (or already packed), 1 error (originals not deleted), 2 reaction not finished yet,
#       3 another packing process is running
# =====================================================================
set -uo pipefail
export LC_ALL=C                 # sort the find and tar listings in the same order
JOB=${1:?job_id 필요}
RUN_DIR=${RUN_DIR:-/path/to/scratch/d1_run}
CONFIG=${D1P_CONFIG:-$RUN_DIR/config_run.yaml}
PY=${D1_PY:-python3}
SCRATCH=${SCRATCH_OVERRIDE:-$("$PY" -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['scratch'])")}
JD=$SCRATCH/jobs/$JOB
LOCK_STALE_S=${PACK_LOCK_STALE_S:-7200}
say() { echo "[pack $JOB] $*"; }

[ -d "$JD" ] || { say "폴더 없음: $JD"; exit 1; }
[ -f "$JD/.packed" ] && { say "이미 정리됨"; exit 0; }
if [ ! -f "$JD/.done_label" ] && ! compgen -G "$JD/.fail_*" > /dev/null; then
    say "아직 끝나지 않았다 — 손대지 않음"; exit 2
fi

# ---- 0. Lock: only one process packs this reaction.
#      A stale lock (at least LOCK_STALE_S old) is taken over by renaming it (atomic), so two processes cannot
#      take it over at the same time.
LOCK=$JD/.packlock
lock_note() { echo "${PBS_JOBID:-pid$$} $(hostname -s 2>/dev/null || uname -n) $$ $(date +%s)" > "$LOCK/owner"; }
if mkdir "$LOCK" 2>/dev/null; then
    lock_note
else
    age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || date +%s) ))
    if [ "$age" -ge "$LOCK_STALE_S" ] && mv "$LOCK" "$LOCK.stale.$$" 2>/dev/null && mkdir "$LOCK" 2>/dev/null; then
        say "오래된 잠금 ${age}s 를 넘겨받음: $(cat "$LOCK.stale.$$/owner" 2>/dev/null)"; rm -rf "$LOCK.stale.$$"; lock_note
    else
        rm -rf "$LOCK.stale.$$" 2>/dev/null       # renamed the lock, but another process took the new lock first
        say "다른 정리가 진행 중 — 손대지 않음 ($(cat "$LOCK/owner" 2>/dev/null))"; exit 3
    fi
fi
trap 'rm -rf "$LOCK"' EXIT
[ -f "$JD/.packed" ] && { say "이미 정리됨"; exit 0; }     # another packing may have finished while we took the lock

# ---- 2. Independent check (only when there is a label, and only while sp/ is still unpacked)
if [ -f "$JD/.done_label" ] && [ ! -f "$JD/verify.json" ]; then
    if [ -d "$JD/sp" ]; then
        ( cd "$RUN_DIR" && "$PY" "${VERIFY_PY:-verify_job.py}" "$JD" > "$JD/verify.json.part" 2>"$JD/verify.err" )
        if [ -s "$JD/verify.json.part" ]; then
            mv "$JD/verify.json.part" "$JD/verify.json" || { say "verify.json 을 쓰지 못했다"; exit 1; }
            rm -f "$JD/verify.err"
            say "독립 검사: $(cd "$RUN_DIR" && "$PY" -c "import json,sys,verify_job as v; print(v.summary(json.load(open(sys.argv[1]))))" "$JD/verify.json")"
        else
            rm -f "$JD/verify.json.part"
            say "독립 검사 스크립트가 실패했다 — 묶지 않는다 (verify.err 참조)"; exit 1
        fi
    else
        say "sp/ 가 없다 (이미 묶였나?) — 독립 검사를 건너뛴다"
    fi
fi

# ---- 2b. On a TS failure, keep the ORCA output scan of the TS tree (for the engine_abnormal classification;
#      the tree is gone after packing)
if [ -f "$JD/.fail_ts" ] && [ ! -f "$JD/engine_scan.json" ]; then
    if [ -d "$JD/ts" ]; then
        if ( cd "$RUN_DIR" && "$PY" -c "import json,sys; import orca_parse as op; print(json.dumps(op.engine_scan(sys.argv[1])))" "$JD/ts" ) \
             > "$JD/engine_scan.json.part" 2>/dev/null && [ -s "$JD/engine_scan.json.part" ]; then
            mv "$JD/engine_scan.json.part" "$JD/engine_scan.json"
            say "TS 트리 ORCA 점검: $(cut -c1-120 "$JD/engine_scan.json")"
        else
            rm -f "$JD/engine_scan.json.part"; say "TS 트리 점검 실패 — 묶지 않는다"; exit 1
        fi
    fi
fi

# ---- 3. Delete gbw files
n_gbw=$(find "$JD" -name '*.gbw' -type f | wc -l)
find "$JD" -name '*.gbw' -type f -delete
[ "$n_gbw" -gt 0 ] && say "gbw $n_gbw 개 삭제"

# ---- 4. Pack
cd "$JD" || exit 1
rm -f .archive.partial.*.tgz .archive.partial.tgz          # leftovers of an interrupted attempt, not the real archive
# Leftovers of the node-local work folder (run_task.sh): delete the ts/sp links (their contents are in ts.tar, sp.tar).
# If a link is still alive and there is no tar (rare), first follow the link and keep its contents as a tar.
for st in ts sp; do
    if [ -L "$st" ]; then
        if [ -d "$st/" ] && [ ! -f "$st.tar" ]; then
            tar -chf ".$st.tar.part.$$" "$st" && mv ".$st.tar.part.$$" "$st.tar" || { rm -f ".$st.tar.part.$$"; say "$st 링크를 tar 로 남기지 못했다"; exit 1; }
        fi
        rm -f "$st"
    fi
done
# Top-level folders whose name starts with a dot (.packlock etc.) are not packed. The node-local stage tars
# (ts.tar, sp.tar) are packed together with the folders.
mapfile -t DIRS < <(find . -mindepth 1 -maxdepth 1 -type d ! -name '.*' -printf '%f\n' | sort)
for f in ts.tar sp.tar; do [ -f "$f" ] && DIRS+=("$f"); done
list_disk() { find "${DIRS[@]}" \( -type f -o -type l \) | sort; }
list_arc()  { tar -tzf "$1" | grep -v '/$' | sed 's|^\./||' | sort; }
note_ok()   {   # $1 = number of files, $2 = md5 of the listing
    printf '{"date": "%s", "n_files": %s, "listing_md5": "%s"}\n' "$(date -Is)" "$1" "$2" > .archive_ok.part \
        && mv .archive_ok.part .archive_ok
}

if [ "${#DIRS[@]}" -gt 0 ]; then
    if [ -f archive.tgz ] && [ ! -f .archive_ok ]; then
        # The archive exists but has no verification marker: (a) interrupted between mv and verification, or
        # (b) an earlier run was interrupted while deleting the originals.
        # If every file left in the originals is inside the archive, the archive is complete. If any is missing,
        # the archive is moved aside.
        if gzip -t archive.tgz 2>/dev/null && arc=$(list_arc archive.tgz) && disk=$(list_disk); then
            extra=$(comm -23 <(echo "$disk") <(echo "$arc") | grep -c . || true)
            if [ "$extra" -eq 0 ]; then
                note_ok "$(echo "$arc" | grep -c .)" "$(echo "$arc" | md5sum | cut -d' ' -f1)" \
                    || { say ".archive_ok 를 쓰지 못했다"; exit 1; }
                say "지난번 압축이 남은 원본을 모두 담고 있다 — 이어서 정리"
            else
                s="archive.stale.$(date +%s).tgz"; mv archive.tgz "$s" || { say "mv 실패"; exit 1; }
                say "지난번 압축에 원본 $extra 개가 없다 — $s 로 치우고 새로 묶는다"
            fi
        else
            s="archive.bad.$(date +%s).tgz"; mv archive.tgz "$s" || { say "mv 실패"; exit 1; }
            say "지난번 압축을 읽을 수 없다 — $s 로 치우고 새로 묶는다"
        fi
    fi
    if [ ! -f archive.tgz ]; then
        P=.archive.partial.$$.tgz
        tar -czf "$P" "${DIRS[@]}" || { rm -f "$P"; say "tar 실패"; exit 1; }
        gzip -t "$P" || { rm -f "$P"; say "새 압축이 깨졌다"; exit 1; }
        mv "$P" archive.tgz || { rm -f "$P"; say "mv 실패"; exit 1; }
        disk=$(list_disk); arc=$(list_arc archive.tgz) || { say "압축 목록을 읽지 못했다 — 원본을 지우지 않는다"; exit 1; }
        if [ "$disk" != "$arc" ]; then
            s="archive.mismatch.$(date +%s).tgz"; mv archive.tgz "$s"
            say "압축 목록이 원본과 다르다 — 원본을 지우지 않는다 ($s)"; exit 1
        fi
        note_ok "$(echo "$arc" | grep -c .)" "$(echo "$arc" | md5sum | cut -d' ' -f1)" \
            || { say ".archive_ok 를 쓰지 못했다 — 원본을 지우지 않는다"; exit 1; }
    fi
    # .archive_ok must exist here: the archive was confirmed to hold all of the (remaining) originals
    [ -f .archive_ok ] || { say "내부 오류: .archive_ok 없음 — 원본을 지우지 않는다"; exit 1; }
    rm -rf "${DIRS[@]}" || { say "원본 삭제 실패 — 다음에 이어서"; exit 1; }
    say "묶음: 폴더·tar ${#DIRS[@]}개 (${DIRS[*]}) → archive.tgz ($(du -h archive.tgz | cut -f1))"
elif [ -f archive.tgz ] && [ ! -f .archive_ok ]; then
    # The folders are gone and there is no verification marker: only possible when an earlier run finished
    # verification and deletion of the originals and was interrupted just before writing .packed
    gzip -t archive.tgz 2>/dev/null || { say "archive.tgz 를 읽을 수 없고 원본도 없다 — 손으로 볼 것"; exit 1; }
    arc=$(list_arc archive.tgz) || { say "압축 목록을 읽지 못했다"; exit 1; }
    note_ok "$(echo "$arc" | grep -c .)" "$(echo "$arc" | md5sum | cut -d' ' -f1)" || exit 1
fi
nfiles=0; md5=""
if [ -f .archive_ok ]; then
    nfiles=$("$PY" -c "import json; print(json.load(open('.archive_ok'))['n_files'])" 2>/dev/null || echo 0)
    md5=$("$PY" -c "import json; print(json.load(open('.archive_ok'))['listing_md5'])" 2>/dev/null || echo "")
fi
printf '{"date": "%s", "n_files_packed": %s, "listing_md5": "%s", "n_gbw_deleted": %s, "archive": %s}\n' \
    "$(date -Is)" "$nfiles" "$md5" "$n_gbw" "$( [ -f archive.tgz ] && echo '"archive.tgz"' || echo null)" > .packed.part \
    && mv .packed.part .packed || { say ".packed 를 쓰지 못했다"; exit 1; }
rm -f .archive_ok
say "완료 — 남은 파일 $(find . -type f ! -path './.packlock/*' | wc -l) 개"
exit 0
