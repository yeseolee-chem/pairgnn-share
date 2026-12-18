# Job environment of the HF single points: conda reactot for python, ORCA 6.1.1 (the label build) run serially
# (nprocs 1, so no MPI settings are needed; jobs/g_env.sh is the environment of the xTB-from-DFT run and is not used).
source /path/to/home/miniconda3/etc/profile.d/conda.sh
conda activate reactot
export ORCA_DIR=/path/to/home/orca_6_1_1_avx2
export ORCA_BIN=$ORCA_DIR/orca
export PATH=$ORCA_DIR:$PATH
export LD_LIBRARY_PATH=$ORCA_DIR:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_STACKSIZE=4G
ulimit -s unlimited 2>/dev/null || true
export D1HF_SCRATCH=/path/to/work/d1_hf
export PYTHONUNBUFFERED=1
