# Generated automatically by install2.pbs. Do not edit by hand.
# The venv python uses libpython3.9.so from module python/3.9.5; it does not start without the module.
module load gcc/10.2.0 2>/dev/null || module load gcc/8.3.0 2>/dev/null || true
module load python/3.9.5 2>/dev/null || true
export D1_ENV_ROOT=/path/to/home/d1_env
export D1_REPO=/path/to/home/d1_env/EDA-ASM
export D1_PY=/path/to/home/d1_env/venv/bin/python
export PILOT_DIR=/path/to/home/d1_env/EDA-ASM/D1_build/d1_autode_pilot
export XTB_BIN=/path/to/home/d1_env/xtb-6.7.1/bin/xtb
export XTBHOME=/path/to/home/d1_env/xtb-6.7.1
export XTBPATH=/path/to/home/d1_env/xtb-6.7.1/share/xtb
export ORCA_BIN=/path/to/home/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2/orca
export MPI_ROOT=/path/to/home/d1_env/openmpi-4.1.8f
export PATH=/path/to/home/d1_env/venv/bin:/path/to/home/d1_env/openmpi-4.1.8f/bin:/path/to/home/d1_env/xtb-6.7.1/bin:/path/to/home/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2:$PATH
export LD_LIBRARY_PATH=/path/to/home/d1_env/openmpi-4.1.8f/lib:/path/to/home/orca_6_1_1_linux_x86-64_shared_openmpi418_avx2:${LD_LIBRARY_PATH:-}
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_pml=ob1
export OMPI_MCA_coll_hcoll_enable=0
export UCX_TLS=tcp,self,sm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_STACKSIZE=4G
export PYTHONUNBUFFERED=1
export AUTODE_LOG_LEVEL=WARNING
ulimit -s unlimited 2>/dev/null || true
export MPLBACKEND=Agg   # compute nodes have no display
