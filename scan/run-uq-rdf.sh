#!/bin/bash
# LLPR step 1 of the ion scan (llpr-env, GPU): per-frame energies and LLPR committee of every cleaned trajectory,
# written next to the trajectory as <Ion>/cleaned-trj_energies.npz (read by rdf_cov_reweight_F.py via
# run-simple-reweight-F.sh). Same call as the original ~/PET-SOL/run-uq.sh / run-uq-petsol.sh, for all ions.
# PET-SOL-S + D3 runs: run-llpr-sol-d3.sh. Usage: ./run-uq-rdf.sh [mad|sol] (default both)
cd "$(dirname "$0")" || exit 1
RUNS=${PETSOL_SCAN_RUNS:-/home/fasching/PET-SOL/scan}   # run dirs with the trajectories (outside the repo)
LLPR=${PETSOL_LLPR:-/home/fasching/PET-SOL/llpr}
eval "$(mamba shell hook --shell bash)"
mamba activate llpr-env
declare -A SRC=([mad]=$RUNS/PET-MAD-40nn/petmad [sol]=$RUNS/PET-SOL-S-nostress)
declare -A MODEL=([mad]=$LLPR/pet-mad-1.5-s_40nn_nostress/pet-mad-1.5-s_40nn_nostress-llpr.pt
                  [sol]=$LLPR/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt)
SECONDS=0
for m in ${@:-mad sol}; do
  for dir in "${SRC[$m]}"/*/; do
    [[ -f $dir/cleaned-trj.xyz ]] || continue
    python uq-rdf.py "$dir/cleaned-trj.xyz" "${MODEL[$m]}" --ensemble --uncertainty --batch-size=20
    echo "$dir done ($((SECONDS / 60)) min $((SECONDS % 60)) s)"
  done
done
