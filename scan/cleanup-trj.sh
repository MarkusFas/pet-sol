#!/bin/bash
cd "$(dirname "$0")" || exit 1
RUNS=${PETSOL_SCAN_RUNS:-/home/fasching/PET-SOL/scan}   # run dirs with the trajectories (outside the repo since 2026-11-30)
model=PET-SOL-S-nostress

for dir in $RUNS/$model/*/;do
  python ./cleanup-trj.py $dir/prod-correct/positions_nvt.lammpstrj $dir/cleaned-trj.xyz --skip-existing &
  #python ./cleanup-trj.py $dir/prod-correct/positions_nvt.lammpstrj $dir/cleaned-trj.xyz &
done
wait
