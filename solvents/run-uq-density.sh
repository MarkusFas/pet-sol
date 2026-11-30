#!/bin/bash
# LLPR density uncertainty (Eq. 24 / Eq. 22 reweighting) for all NPT solvent runs.
# Step 1 (llpr-env, GPU): evaluate the LLPR and model+D3 energies on every STRIDE-th
#   frame -> <solvent dir>/npt_energies_llpr.npz (reused on reruns).
# Step 2 (project-emma, has pymbar): equilibration cutoff + block SEM as in
#   density_equilibration_min_retained.py, then Eq. 24 / Eq. 22 reweighting
#   -> <solvent dir>/density_reweight.npz. See uq-density.py -h.
eval "$(mamba shell hook --shell bash)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STRIDE=20   # 1 ps at 50 fs/frame
BATCH=10
TEMP=330

ROOT=/home/fasching/PET-SOL
REPO=/home/fasching/pet-sol            # scripts and the per-run npz outputs (density_reweight.npz, npt_energies_llpr.npz)
SCRIPT=$REPO/solvents/uq-density.py    # trajectories: $ROOT/solvents/<model>/<run>/ (outside the repo)
outdir() { local o="$REPO/solvents/${1#$ROOT/solvents/}"; mkdir -p "$o"; echo "${o%/}"; }
POST_PY=/home/fasching/miniforge3/envs/project-emma/bin/python

SOL_LLPR=$ROOT/llpr/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt
SOL_REF=$ROOT/models/pet_sol-s-best_D3_r20.pt
SOL_REF_NOD3=$ROOT/models/pet_sol-s-best.pt
MAD_LLPR=$ROOT/llpr/pet-mad-1.5-s_40nn_nostress/pet-mad-1.5-s_40nn_nostress-llpr.pt
MAD_REF=$ROOT/pet-mad-1.5-s_40nn_nostress_D3_r20.pt

# ---- step 1: model evaluation ----------------------------------------------
mamba activate llpr-env
SECONDS=0
for dir in "$ROOT"/solvents/PET-SOL-S-D3/*_bulk/; do
  ref=$SOL_REF
  [[ "$dir" == *oxidane_nond3_bulk/ ]] && ref=$SOL_REF_NOD3
  python "$SCRIPT" "$dir/npt_production_clean_box_nostress.xyz" \
    --llpr-model "$SOL_LLPR" --ref-model "$ref" --energies-npz "$(outdir "$dir")/npt_energies_llpr.npz" \
    --stride $STRIDE --batch-size $BATCH --eval-only
  echo "$dir done"
  echo "$((SECONDS / 60)) minutes and $((SECONDS % 60)) seconds elapsed."
done

for dir in "$ROOT"/solvents/PET-MAD-D3/*_bulk/; do
  python "$SCRIPT" "$dir/npt_production_clean_box.xyz" \
    --llpr-model "$MAD_LLPR" --ref-model "$MAD_REF" --energies-npz "$(outdir "$dir")/npt_energies_llpr.npz" \
    --stride $STRIDE --batch-size $BATCH --eval-only
  echo "$dir done"
  echo "$((SECONDS / 60)) minutes and $((SECONDS % 60)) seconds elapsed."
done

# ---- step 2: equilibration + reweighting -----------------------------------
for traj in "$ROOT"/solvents/PET-SOL-S-D3/*_bulk/npt_production_clean_box_nostress.xyz \
            "$ROOT"/solvents/PET-MAD-D3/*_bulk/npt_production_clean_box.xyz; do
  echo "=== $(basename "$(dirname "$traj")") ==="
  o=$(outdir "$(dirname "$traj")")
  "$POST_PY" -W ignore "$SCRIPT" "$traj" --stride $STRIDE --temperature $TEMP \
    --energies-npz "$o/npt_energies_llpr.npz" --output "$o/density_reweight.npz" 2>&1 \
    | grep -v -e "JAX" -e "pip install" -e "conda install" -e "But will work" \
              -e "Either install" -e "^ *OR *$" -e "timeseries module" -e "^\*\+$" -e "^ *$"
done
