#!/bin/bash
# nopack.sh -- called by the worker instead of pack_job.sh in the cross-check rerun with the earlier dataset (d1v job).
# The cross-check rows (C0020, C0105) are not part of the dataset, and d0_recheck.py must read the ORCA outputs in sp/
# as they are, so they are not packed.
echo "[$(date +%H:%M:%S)] ${1:-?} 정리하지 않음 (D0 대조 재계산 — d0_recheck.py 가 sp/ 를 읽는다)"
exit 0
