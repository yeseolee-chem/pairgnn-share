#!/bin/bash
#SBATCH --job-name=unit_tests
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=dataset_generation/checks/results/logs/%x_%j.out
# The QM-free unit tests of dataset_generation/src/d1_run/tests (every test_* file there) in the environment of
# dataset_generation/envs/d1_env.txt, on a copy of the two trees under $D1PATH_WORK/f4 so that nothing is written
# into the repository; test_stereo_check.py runs with --n 400. Submit from the repository root.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
ROOT=$PWD; R=$ROOT/dataset_generation/checks/results
source /path/to/work/d1/d1_run/nurion/env.sh
PY="${D1_PY:?}"
W=${D1PATH_WORK:-/path/to/work/checks}/f4
export PYTHONDONTWRITEBYTECODE=1
rm -rf "$W" && mkdir -p "$W/logs" "$W/tmp" && cp -a dataset_generation/src/d1_run dataset_generation/src/eda_asm_d1env "$W/" || exit 2
echo "[tests] $(hostname) $(date '+%F %T') $($PY -V 2>&1) $(command -v python3)"
cd "$W/d1_run" || exit 2
: > "$W/rc.tsv"
for t in tests/test_*.py tests/test_*.sh; do
  n=$(basename "$t"); s=$(date +%s)
  case $n in
    test_stereo_check.py) cmd=("$PY" "$t" --manifest d1_manifest.csv --repo "$W/eda_asm_d1env" --n 400) ;;
    *.py) cmd=("$PY" "$t") ;;
    *.sh) cmd=(bash "$t") ;;
  esac
  # the tests were written for the PBS shell of the first cluster inside the run tree: no SLURM_JOB_ID (run_env.sh
  # prefers it over PBS_JOBID) and RUN_DIR = D1_RUN_DIR = the tree under test (the env.sh above points both at the
  # live run tree)
  env -u SLURM_JOB_ID RUN_DIR="$W/d1_run" D1_RUN_DIR="$W/d1_run" TMPDIR="$W/tmp" timeout 3h "${cmd[@]}" > "$W/logs/$n.log" 2>&1; rc=$?
  printf '%s\t%s\t%s\n' "$n" "$rc" "$(( $(date +%s) - s ))" | tee -a "$W/rc.tsv"
done
"$PY" - "$W" "$R/unit_tests.json" <<'PY'
import json, sys
from pathlib import Path
w = Path(sys.argv[1]); out = {}
for ln in (w / "rc.tsv").read_text().splitlines():
    n, rc, sec = ln.split("\t")
    tail = (w / "logs" / f"{n}.log").read_text(errors="replace").splitlines()[-15:]
    out[n] = dict(rc=int(rc), seconds=int(sec), tail=tail)
json.dump(dict(tests=out, n=len(out), n_fail=sum(v["rc"] != 0 for v in out.values())), open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print("tests", len(out), "fail", sum(v["rc"] != 0 for v in out.values()))
PY
