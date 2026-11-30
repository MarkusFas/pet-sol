#!/bin/bash
# Simple numpy-only committee reweighting of the ion-O RDF (Eq. 24): per-frame pair histograms
# (cached in <out>_hist.npz, slow part ~4 min per 100k frames) + covariance with the committee
# energies. Edit the arguments below; all options: python rdf_cov_reweight.py -h
#   --method exact           Eq. 22 instead of Eq. 24
#   --ref mean               reference = per-frame ensemble mean (i-PI convention) instead of stored `energy`
#   --smooth 0.08            Gaussian smoothing of the counts in Angstrom (linear -> same as smoothing g_i)
#   --n-blocks 10            save contiguous block sums (for llpr_block_uq.py jackknife errors)
#   --verify-model <.pt>     re-evaluate --n-verify random frames and compare with the stored energies
cd /home/fasching/PET-SOL/scan || exit 1

python rdf_cov_reweight.py \
  --dump PET-SOL-S-nostress/Na/cleaned-trj.xyz \
  --npz PET-SOL-S-nostress/Na/cleaned-trj_energies.npz \
  --ion Na --partner O \
  --temperature 330 \
  --nbins 200 \
  --n-blocks 10 \
  --verify-model /home/fasching/PET-SOL/models/llpr/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt --n-verify 30 \
  --out llpr-result/simple/PET-SOL-S-nostress/Na-reweight-rdf.npz
