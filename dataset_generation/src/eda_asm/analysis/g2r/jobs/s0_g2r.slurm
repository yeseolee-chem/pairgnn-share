#!/bin/bash
#SBATCH --job-name=g2r_s0
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=/path/to/work/g2r/logs/%x_%j.out
# analysis/g2r/jobs/s0_g2r.slurm: start checks of stage 6 (xTB rerun and repair): the git fetch of the code line
# below, the free disk space, then analysis/g2r/s0_start.py in env_d1fu2. Submit from the repository root:
#   sbatch -p cpu1|cpu2 --time=48:00:00 analysis/g2r/jobs/s0_g2r.slurm
# Free disk: mmlsquota when the node has it, else the 300 GB user quota (shared by the home and the scratch tree)
# minus du of the two user trees.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
source /path/to/home/miniconda3/etc/profile.d/conda.sh
conda activate reactot
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
echo "[g2r_s0] host=$(hostname) job=${SLURM_JOB_ID:-?} git=$(git rev-parse --short HEAD) $(date '+%F %T')"
git fetch -q origin gnn3-clean && echo "origin/gnn3-clean $(git rev-parse origin/gnn3-clean)"
free=""; method=""
if [ -x /usr/lpp/mmfs/bin/mmlsquota ]; then
  q=$(/usr/lpp/mmfs/bin/mmlsquota --block-size G 2>&1); echo "$q"
  free=$(echo "$q" | awk '$2=="USR" && $4+0>0 {f=$4-$3; if (m=="" || f<m) m=f} END {print m}')
  [ -n "$free" ] && method="mmlsquota (quota - used, GB)"
fi
if [ -z "$free" ]; then
  used=$(timeout 7200 du -s -BG "$(realpath /path/to/home)" /path/to/work 2>/dev/null | awk '{s+=$1} END {print s}')
  echo "du used GB: $used"
  free=$((300 - ${used:-300})); method="300 GB quota - du -s -BG of /path/to/home + /path/to/work"
fi
echo "free GB: $free ($method)"
/path/to/work/d1_pair/fu2/env_d1fu2/bin/python analysis/g2r/s0_start.py "$free" "$method"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
