#!/bin/bash
# Model uncertainty (LLPR committee, Eq. 24) vs sampling uncertainty (10 scan.py blocks per
# ion, jackknife), both models in one plot per observable. Two variants of the committee sigma:
#   members : each member's OWN minimum / peak detection (old method)
#   fixed   : every member read at the baseline's fixed bins (ratios: first-order propagation)
cd /home/fasching/PET-SOL/scan || exit 1

for method in members fixed; do
  python plot_model_vs_sampling.py \
    --dir-a result/PET-MAD-40nn-nostress --llpr-dir-a llpr-result/PET-MAD-40nn --label-a PET-MAD-1.5 \
    --dir-b result/PET-SOL-S-nostress    --llpr-dir-b llpr-result/PET-SOL-S-nostress --label-b PET-SOL \
    --suffix=-reweight-rdf.npz --committee-method $method \
    --outdir result/plots-model-vs-sampling/eq24-$method
done
