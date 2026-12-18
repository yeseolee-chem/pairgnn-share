#!/bin/bash
#SBATCH --job-name=d1s0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.log
# ─────────────────────────────────────────────────────────────────────
# s0_host.sh: the pre-run host check on the compute node (report S0_REPORT.md).
#   On the PBS cluster: cd /path/to/scratch/d1_run && qsub nurion/s0.pbs   (compute node, 8 cores per reaction)
#   (the #SBATCH lines are for SLURM; PBS does not read them)
#   Same environment as the worker: nurion/env.sh -> run_env.sh (repository pilot_env.sh + redefined run_stage, run_sp)
#
# A copy of the preflight script of the stage-1 TS search code (not part of this repository), trimmed for this server.
# The two steps that need the raw data of the earlier development dataset (config tags on all of its TS geometries,
# input parity)
# are skipped when this server does not have that data, and the reason is written to ENV_REPORT.md.
#
# If any check FAILs, the trial run is not started.
# ─────────────────────────────────────────────────────────────────────
set -uo pipefail
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG="${D1P_CONFIG:-$RUN_DIR/config_run.yaml}"
cfg() { python3 -c "import yaml;print(yaml.safe_load(open('$CONFIG'))$1)"; }
SCRATCH="$(cfg "['scratch']")"
REPO="$(cfg "['repo_root']")"
PILOT="$REPO/D1_build/d1_autode_pilot"
export PILOT_DIR="${PILOT_DIR:-$PILOT}" D1P_CONFIG="$CONFIG"
# shellcheck disable=SC1091
source "$RUN_DIR/run_env.sh"          # the same file as run_task.sh uses
REPORT="$RUN_DIR/S0_REPORT.md"
FAILED=0
step() { echo; echo "===== $* ====="; }
ok()   { echo "[OK]   $*"; }
bad()  { echo "[FAIL] $*"; FAILED=$((FAILED+1)); }

{
echo "# S0_REPORT — $(date -Is)  host $(uname -n)"
echo

step "1. 버전"
bash "$RUN_DIR/install_env_host.sh" --verify && ok "환경 검증" || bad "환경 검증"
python3 -c "import matplotlib, PIL, loky; print('  matplotlib', matplotlib.__version__, '· backend', matplotlib.get_backend())" \
    && ok "import matplotlib (autodE 가 경로 그림을 그릴 때 쓴다)" || bad "import matplotlib"
[ "${SLURM_CPUS_PER_TASK:-0}" -eq "$(cfgget cpus_per_task)" ] && ok "코어 수 SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK} = cpus_per_task" \
    || bad "cores mismatch: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset} (cpus_per_task=$(cfgget cpus_per_task))"
echo "  python $(command -v python3) · 노드 $(uname -n) · TMPDIR ${TMPDIR:-없음}"

step "2. 번들 무결성 (스펙 §3.2)"
( cd "$RUN_DIR" && sha256sum -c sha256sums.txt ) && ok "sha256" || bad "sha256 (sha256sums.txt 를 먼저 만들 것)"

step "3. 매니페스트 검산 (스펙 §3.3)"
python3 "$RUN_DIR/audit_manifest.py" && ok "매니페스트" || bad "매니페스트"

step "4. 단위 테스트 (QM 없음)"
python3 "$RUN_DIR/tests/test_method_lines_gates.py" && ok "method_lines/gates" || bad "method_lines/gates"
python3 "$RUN_DIR/tests/test_stereo_check.py" --manifest "$RUN_DIR/d1_manifest.csv" --repo "$REPO" --n 400 \
    && ok "stereo_check 400행" || bad "stereo_check"
python3 "$PILOT/tests/xtb_scan_format.py" && ok "xtb 출력 형식" || bad "xtb 출력 형식"

step "5. Si 원소 표 (스펙 §4.4)"
python3 - "$REPO" <<'PY'
import re, sys, pathlib
from pathlib import Path
repo = pathlib.Path(sys.argv[1]); bad = []
# 원 spec §4.4 의 세 곳. fragmenter.py 두 개는 COV 와 Z 표가 있고, _common.py 에는 COV 표만 있다 (Z 표가 없다).
targets = {"analysis/espley_xtb_repro/fragmenter.py": ("COV", "Z"),
           "analysis/b3lyp_full/build_strategy/graph/fragmenter.py": ("COV", "Z"),
           "label_true/scripts/_common.py": ("COV",)}
for t, tables in targets.items():
    p = repo / t
    if not p.is_file(): bad.append(f"{t}: 파일 없음"); continue
    s = p.read_text()
    if "COV" in tables and not re.search(r'"Si"\s*:\s*1\.11', s): bad.append(f"{t}: COV 에 Si 1.11 없음")
    if "Z" in tables and not re.search(r'"Si"\s*:\s*14', s):        bad.append(f"{t}: Z 에 Si 14 없음")
# 빠뜨린 곳이 더 있는지: D1 사슬이 쓰는 폴더 안이면 실패, 밖(다른 분석 코드)이면 참고로만 적는다
import subprocess
chain = ("D1_build/d1_autode_pilot/", "label_true/scripts/", "analysis/espley_xtb_repro/", "analysis/b3lyp_full/build_strategy/")
hits = subprocess.run(["grep", "-rl", '"Br": 1.20', str(repo)], capture_output=True, text=True).stdout.split()
for h in hits:
    s = open(h).read()
    if '"Si"' in s:
        continue
    rel = str(Path(h).relative_to(repo))
    if rel.startswith(chain): bad.append(f"{rel}: COV 표에 Si 없음 (D1 사슬이 쓰는 폴더)")
    else: print(f"참고: {rel} 의 COV 표에 Si 없음 — D1 사슬이 쓰지 않는 코드라 실패로 세지 않는다")
print("\n".join(bad) if bad else "Si 표 OK (원 spec §4.4 의 세 곳)")
sys.exit(1 if bad else 0)
PY
[ $? -eq 0 ] && ok "Si 원소 표" || bad "Si 원소 표"

step "6. smoke chain (가장 작은 반응 하나, 빈 폴더에서)"
export RUN_DIR D1P_CONFIG="$CONFIG"
JD="$SCRATCH/jobs/S0"
if [ -e "$JD" ]; then                  # an existing jobs/S0 is moved to jobs_stale/ (never deleted)
    mkdir -p "$SCRATCH/jobs_stale" && mv "$JD" "$SCRATCH/jobs_stale/S0_$(date +%Y%m%dT%H%M%S)" && echo "  기존 S0 → jobs_stale/"
fi
bash "$RUN_DIR/run_task.sh" S0 "$RUN_DIR/manifest_s0.csv" "ts;stereo;ref;inputs;sp;label"
[ -f "$JD/.done_label" ] && ok "smoke 사슬 완주" || bad "smoke 사슬 ( $(ls "$JD"/.fail_* 2>/dev/null) )"

step "7. OptTS 입력 머리부 (스펙 §5)"
python3 - "$JD" "$RUN_DIR" <<'PY'
import glob, sys, re
want = ["! OptTS Freq B3LYP RIJCOSX D3BJ def2-SVP def2/J  CPCM(Water)",
        "%geom", "Calc_Hess true", "Recalc_Hess 30", "Trust -0.1", "MaxIter 100", "end",
        "%cpcm", "smd true", 'SMDsolvent "water"', "end"]
sys.path.insert(0, sys.argv[2])
import fix1_checks as fx                       # ts/ 가 노드 로컬이었으면 $JD/ts.tar 안에 있다
fs = sorted(n for n in fx.orca_inputs(sys.argv[1]) if "/transition_states/" in n and n.endswith("_optts_orca.inp"))
if not fs: print("OptTS 입력을 찾지 못함"); sys.exit(1)
txt = fx.orca_inputs(sys.argv[1])[fs[0]].decode()
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
head = norm("\n".join(txt.splitlines()[:14]))
miss = [w for w in want if norm(w) not in head]
print(f"{fs[0]}\n" + ("머리부 일치" if not miss else f"빠진 줄: {miss}"))
sys.exit(1 if miss else 0)
PY
[ $? -eq 0 ] && ok "OptTS 머리부" || bad "OptTS 머리부"

step "8. smoke 결과 검사"
python3 "$RUN_DIR/gates.py" "$JD" && ok "게이트" || bad "게이트"
python3 "$RUN_DIR/method_lines.py" "$JD" && ok "입력 문구(SMD 3회)" || bad "입력 문구"

step "9. 코어 수와 기록 (§6)"
python3 - "$JD" "$RUN_DIR" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
import fix1_checks as fx
pc = fx.pal_check(sys.argv[1])
want = {"sp/frag1_dist.inp", "sp/frag2_dist.inp", "sp/frag1_rel.inp", "sp/frag2_rel.inp"}
print(f"  ORCA 입력 {pc['n_inputs']}개 · %pal 없는 것 {pc['no_pal']} · nprocs 값 {pc['nprocs']}")
print(f"  (참고) ORCA 가 EDA 안에서 쓴 조각 입력의 %pal: {pc['eda_sub_has_pal']}")
sys.exit(0 if set(pc["no_pal"]) == want else 1)
PY
[ $? -eq 0 ] && ok "%pal 이 없는 ORCA 입력은 sp/frag*.inp 4개뿐" || bad "%pal 없는 입력이 sp/frag*.inp 4개와 다르다 (반응물·생성물 최적화가 8코어로 돌지 않았다)"
miss=""; for s in ts stereo ref inputs sp label; do cut -f1 "$JD/timing.tsv" 2>/dev/null | grep -qx "$s" || miss="$miss $s"; done
[ -z "$miss" ] && ok "timing.tsv 에 여섯 단계 행 (ts stereo ref inputs sp label)" || bad "timing.tsv 에 없는 단계:$miss"
[ -s "$JD/attempts.tsv" ] && ok "attempts.tsv $(wc -l < "$JD/attempts.tsv")줄" || bad "attempts.tsv 없음"

echo
if [ $FAILED -eq 0 ]; then echo "## S0 PASS"; else echo "## S0 FAIL — 실패 $FAILED 건. 파일럿을 시작하지 않는다."; fi
} 2>&1 | tee "$REPORT"

# The { ... } block above runs in a pipe (subshell), so FAILED does not reach here; exit on the report's verdict line
grep -q '^## S0 PASS' "$REPORT"
