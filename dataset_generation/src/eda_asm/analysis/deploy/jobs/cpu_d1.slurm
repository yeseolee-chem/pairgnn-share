#!/bin/bash
#SBATCH --job-name=dep_d1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/path/to/work/deploy/logs/%x_%j.out
# Stage 5 frequency and metadata steps (finalize_lf.py, meta_lf.py) in the DFT-run environment = G2ENV=d1 of
# analysis/d1_g2/jobs/g2.slurm: d1_run/nurion/env.sh -> venv python 3.9.5 + autodE 1.4.5 + rdkit, xtb 6.7.1, ORCA 6.1.1
# and the self-built OpenMPI 4.1.8f (no XPMEM / UCX; the cluster's system OpenMPI 4.1.7a1, an XPMEM build, makes ORCA
# *_mpi fail with SIGBUS at MPI_Finalize), with OMPI_MCA_pml=ob1, OMPI_MCA_btl=self,vader,tcp,
# OMPI_MCA_coll_hcoll_enable=0, UCX_TLS=tcp,self,sm, oversubscribe, default (core) binding: the environment the
# stage-4 frequency step ran in.
# submit from analysis/deploy/:
#   sbatch [-p cpu1|cpu2 --cpus-per-task=N --mem=M -J name --array=... --dependency=...] jobs/cpu_d1.slurm <script.py> <args...>
# "@I" -> $SLURM_ARRAY_TASK_ID (left as "@I" outside an array: dep_common.array_task then exits 2).
# D1G2_SCRATCH (read by g2_common at import) = the stage-4 root (read only for these steps); DEP_D1G2_SCRATCH
# overrides it.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}" || exit 2
source /path/to/work/d1/d1_run/nurion/env.sh
PY="${D1_PY:?}"
export D1G2_SCRATCH="${DEP_D1G2_SCRATCH:-/path/to/work/d1_g2}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
       DEP_JOB_T0=$(date +%s)
echo "[dep_d1] host=$(hostname) job=${SLURM_JOB_ID:-?} task=${SLURM_ARRAY_TASK_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-?}" \
     "git=$(git rev-parse --short HEAD 2>/dev/null) D1G2_SCRATCH=$D1G2_SCRATCH mpirun=$(command -v mpirun)" \
     "$($PY -V 2>&1) $(date '+%F %T')"
args=(); for a in "$@"; do args+=("${a//@I/${SLURM_ARRAY_TASK_ID:-@I}}"); done
echo "=== ${args[*]}"
"$PY" "${args[@]}"; rc=$?
echo "=== exit $rc $(date '+%F %T')"
exit $rc
