#!/bin/bash
#SBATCH -A lp196
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --job-name=solv-overlap
#SBATCH --output=slurm-%j.out
# Read-only check of how restart overlaps were joined in the cleaned NVT stress series (check_overlaps_cscs.py).
set -euo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
srun -u /capstor/store/cscs/userlab/lp133/mfaschin/mt-env/bin/python check_overlaps_cscs.py "$@"
