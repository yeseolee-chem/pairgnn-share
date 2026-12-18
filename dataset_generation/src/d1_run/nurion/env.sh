# env.sh for the Slurm cluster (GPFS). The PBS-cluster version is nurion/orig_nurion/env.sh (written by install2.pbs).
# Sets the same variables to this server's values. Only the paths, the Python used in place of modules, the MPI
# install location and the job-control commands (shims) differ.
#   python : venv on conda-forge python 3.9.5 ($D1_ENV_ROOT/python-3.9.5, in place of the PBS cluster's module
#            python/3.9.5) -- the versions of its 26 packages equal those of the PBS-cluster venv
#   ORCA   : /path/to/home/orca_6_1_1_avx2 = the same shared_openmpi418_avx2 build as on the PBS cluster
#            (sha256 of 3,030 files match)
#   MPI    : the same OpenMPI 4.1.8f as on the PBS cluster -- built here from the same source with the same configure line
#            (built without XPMEM and UCX, with CMA).
#            With the system's 4.1.7a1 (MLNX, XPMEM), ORCA *_mpi often dies with a Bus error in MPI_Finalize
#            (ubai/mpitest, ompi#9868, #11463)
#   qstat, qsub, lfs : shims in ubai/bin (squeue, sbatch, quota values readable on compute nodes)
# On the PBS cluster every job started in a fresh login shell. Here the override variables that the code reads are unset, so
# that the environment of the submitting job is not inherited.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP LOCAL_TREES CKPT_S RETRY_INFRA_ONCE RETRIES_LOG REPO_ROOT RUN_ENV \
      PACK_LOCK_STALE_S SAFETY_H ROW_GROWTH_FILES STALE_AGE_S ALIVE_AGE_S D1_PARK_MIN_H
# worker_pool.sh, pack_job.sh and main_submit.sh default to the PBS-cluster path (/path/to/scratch/d1_run)
# when RUN_DIR is unset
export RUN_DIR=/path/to/work/d1/d1_run D1_RUN_DIR=/path/to/work/d1/d1_run
export D1_ENV_ROOT=/path/to/work/d1/home01/d1_env
export D1_REPO=/path/to/work/d1/home01/d1_env/EDA-ASM
export D1_PY=/path/to/work/d1/home01/d1_env/venv/bin/python
export PILOT_DIR=/path/to/work/d1/home01/d1_env/EDA-ASM/D1_build/d1_autode_pilot
export XTB_BIN=/path/to/work/d1/home01/d1_env/xtb-6.7.1/bin/xtb
export XTBHOME=/path/to/work/d1/home01/d1_env/xtb-6.7.1
export XTBPATH=/path/to/work/d1/home01/d1_env/xtb-6.7.1/share/xtb
export ORCA_BIN=/path/to/home/orca_6_1_1_avx2/orca
export MPI_ROOT=/path/to/work/d1/home01/d1_env/openmpi-4.1.8f
export PATH=/path/to/work/d1/d1_run/ubai/bin:/path/to/work/d1/home01/d1_env/venv/bin:/path/to/work/d1/home01/d1_env/openmpi-4.1.8f/bin:/path/to/work/d1/home01/d1_env/xtb-6.7.1/bin:/path/to/home/orca_6_1_1_avx2:$PATH
export LD_LIBRARY_PATH=/path/to/work/d1/home01/d1_env/openmpi-4.1.8f/lib:/path/to/home/orca_6_1_1_avx2:${LD_LIBRARY_PATH:-}
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_pml=ob1
export OMPI_MCA_coll_hcoll_enable=0
export UCX_TLS=tcp,self,sm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_STACKSIZE=4G
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export AUTODE_LOG_LEVEL=WARNING
ulimit -s unlimited 2>/dev/null || true
export MPLBACKEND=Agg   # compute nodes have no display
export QSTAT=/path/to/work/d1/d1_run/ubai/bin/qstat
export QSUB=/path/to/work/d1/d1_run/ubai/bin/qsub
export LFS=/path/to/work/d1/d1_run/ubai/bin/lfs
