#!/bin/bash
#SBATCH --account=lp133
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --partition=debug
#SBATCH --job-name=Na-PETMAD

set -euo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
conda activate /capstor/store/cscs/userlab/lp133/mfaschin/mt-env
export OMP_NUM_THREADS=1
export MPICH_GPU_SUPPORT_ENABLED=1
export LMP="/capstor/store/cscs/userlab/lp133/cmalosso/lammps_D3/lammps/build/lmp"
#pip install packmol
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

for num in {0..4};do
  mkdir -p FeCl${num}
  cd FeCl${num}
  cp ../production.py .
  python production.py $num
  cd ..
done
