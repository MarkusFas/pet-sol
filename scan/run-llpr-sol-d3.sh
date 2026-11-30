#!/bin/bash
# LLPR committee for the PET-SOL-S + D3 ion-scan runs, same two steps as the other models:
#   1. (llpr-env, GPU) scan/uq-rdf.py on <Ion>/cleaned-trj.xyz with the no-D3 PET-SOL LLPR model
#      -> <Ion>/cleaned-trj_energies.npz next to the trajectory (skipped if it exists).
#      There is no D3 LLPR model: the reweighting only uses h = E_member - E_ref of the LLPR model,
#      in which D3 cancels (as in high-conc/1M/run-uq.sh; assumes D3 carries no uncertainty).
#   2. (numpy/scipy) rdf_cov_reweight_F.py with the arguments of run-simple-reweight-F.sh
#      -> llpr-result/simpleF/PET-SOL-S-D3-nostress/<Ion>-reweight-rdf.npz
# Usage:  ./run-llpr-sol-d3.sh            (both steps)
#         STEP=2 NPAR=8 ./run-llpr-sol-d3.sh
set -uo pipefail
cd "$(dirname "$0")"

TRJ_ROOT=${TRJ_ROOT:-/scratch/fasching/PET-SOL-S-D3-nostress}
LLPR=/home/fasching/PET-SOL/llpr/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt
UQ="$(pwd)/uq-rdf.py"   # repo copy of ~/PET-SOL/uq-rdf.py
OUT=${PETSOL_SCAN_RUNS:-/home/fasching/PET-SOL/scan}/llpr-result/simpleF/PET-SOL-S-D3-nostress   # next to the trajectories
IONS=${IONS:-"Ba Be Br Ca Ce Cl Cs Dy Er Eu F Gd Ho I K La Li Lu Mg Na Nd Pm Pr Ra Rb Sm Sr Tb Tm Yb Fr At"}
BATCH=${BATCH:-20}
STEP=${STEP:-all}
NPAR=${NPAR:-8}
TEMP=330

eval "$(mamba shell hook --shell bash)"

if [[ $STEP == all || $STEP == 1 ]]; then
  mamba activate llpr-env
  SECONDS=0
  for ion in $IONS; do
    trj=$TRJ_ROOT/$ion/cleaned-trj.xyz
    if [[ -f $TRJ_ROOT/$ion/cleaned-trj_energies.npz ]]; then echo "--- $ion: energies exist"; continue; fi
    echo "=== $ion"
    python "$UQ" "$trj" "$LLPR" --ensemble --uncertainty --batch-size=$BATCH || echo "!!! $ion failed" >&2
    echo "$((SECONDS / 60)) min $((SECONDS % 60)) s elapsed"
  done
  mamba deactivate
fi

if [[ $STEP == all || $STEP == 2 ]]; then
  mamba activate highconc-env
  mkdir -p $OUT/logs
  for ion in $IONS; do
    d=$TRJ_ROOT/$ion
    [[ -f $d/cleaned-trj_energies.npz ]] || { echo "!!! $ion: no energies, skipping" >&2; continue; }
    echo "python -W ignore rdf_cov_reweight_F.py --dump $d/cleaned-trj.xyz --npz $d/cleaned-trj_energies.npz --ion $ion --partner O --temperature $TEMP --nbins 200 --n-blocks 10 --out $OUT/$ion-reweight-rdf.npz > $OUT/logs/$ion.log 2>&1 || echo '!!! reweight failed: $ion' >&2"
  done | xargs -P "$NPAR" -I{} bash -c "{}"
  echo "done: $(ls $OUT/*-reweight-rdf.npz 2>/dev/null | wc -l) files in $OUT"
fi
