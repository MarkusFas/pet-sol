#!/bin/bash
#SBATCH --job-name=FeClseries
#SBATCH --account=lp133
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Processors per task:
#SBATCH --cpus-per-task=5
# Number of GPUs
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --uenv=pytorch/v2.9.1:v1:/user-environment
#SBATCH --view=default

set -euo pipefail

source "/capstor/store/cscs/userlab/lp133/cmalosso/lammps_D3/lammpsenv/bin/activate"

export OMP_NUM_THREADS=1
export MPICH_GPU_SUPPORT_ENABLED=1
export LMP="/capstor/store/cscs/userlab/lp133/cmalosso/lammps_D3/lammps/build/lmp"

export OMP_PROC_BIND=spread
export OMP_PLACES=threads
srun -u   --cpu-bind=socket $LMP   -in lammps-restart.in >> lammps.out -sf kk -pk kokkos neigh half comm host newton on   -k on g 1
