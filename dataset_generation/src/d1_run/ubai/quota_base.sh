#!/bin/bash
# ubai/quota_base.sh: writes the reference point of the lfs shim (ubai/bin/lfs) to ubai/quota_base.txt:
# ubai/quota_login.txt (one mmlsquota reading taken on the login node) + the current size of the run tree B.
# The reference is right only if no job wrote to B after that reading, so it is called first thing in the first job
# submitted right after the reading.
# Does nothing when the reference exists (to rebuild it: take a new reading into quota_login.txt and delete
# quota_base.txt while no job runs).
set -uo pipefail
B=/path/to/work/d1; U=$B/d1_run/ubai
[ -s "$U/quota_base.txt" ] && { echo "기준 있음: $(cat "$U/quota_base.txt")"; exit 0; }
[ -s "$U/quota_login.txt" ] || { echo "quota_login.txt 가 없다"; exit 1; }
t=$(date +%s)
m=$(find "$B" -xdev -printf '%b\n' 2>/dev/null | awk '{s += $1; n++} END {printf "du_kb=%d du_f=%d", s / 2, n}')
echo "$(cat "$U/quota_login.txt") $m t_du=$t" > "$U/quota_base.txt.tmp" && mv "$U/quota_base.txt.tmp" "$U/quota_base.txt"
echo "기준: $(cat "$U/quota_base.txt")"
