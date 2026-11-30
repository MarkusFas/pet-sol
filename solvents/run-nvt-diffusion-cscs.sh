#!/bin/bash
#SBATCH -A lp196
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:30:00
#SBATCH --job-name=solv-nvt-D
#SBATCH --output=slurm-%j.out
# Self-diffusion of the PET-SOL-S (+ D3) solvents from their 5 ns NVT runs (nvt_diffusion_cscs.py), CPU only.
# Submit from the work dir that holds nvt_diffusion_cscs.py, self_diffusion.py, self_diffusion_nvt.py:
#   sbatch run-nvt-diffusion-cscs.sh [--runs <dir> ...]
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=/capstor/store/cscs/userlab/lp133/mfaschin/mt-env/bin/python
srun -u $PY nvt_diffusion_cscs.py --workers 18 "$@"
