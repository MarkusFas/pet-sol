#!/bin/bash
# RDFs of the ion scan with scan.py (default 200 bins, 10 blocks) -> result/<model>/<Ion>/ (<Ion>O.csv, block RDFs,
# system_info.txt), read by export_paper_data.py. Trajectories live outside the repo.
cd "$(dirname "$0")" || exit 1
RUNS=${PETSOL_SCAN_RUNS:-/home/fasching/PET-SOL/scan}   # run dirs with the trajectories (outside the repo since 2026-11-30)
D3RUNS=${PETSOL_D3_RUNS:-/scratch/fasching}
python scan.py $RUNS/PET-MAD-40nn/petmad --file positions_nvt.lammpstrj --results-dir result/PET-MAD-40nn-nostress
python scan.py $RUNS/PET-SOL-S-nostress --file prod-correct/positions_nvt.lammpstrj --results-dir result/PET-SOL-S-nostress
python scan.py $D3RUNS/PET-SOL-S-D3-nostress --file prod-correct/positions_nvt.lammpstrj --results-dir result/PET-SOL-S-D3-nostress
