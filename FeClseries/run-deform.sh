#!/bin/bash
#SBATCH --account=lp133
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --partition=normal
#SBATCH --job-name=deform

set -euo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate /capstor/store/cscs/userlab/lp133/mfaschin/mtt-env

python /capstor/store/cscs/userlab/lp133/mfaschin/petmad/deform.py
mkdir -p prod-correct
cp lammps-restart.in restart.prod.final ../../run-restart.sh prod-correct 
