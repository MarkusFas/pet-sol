#!/bin/bash
# PET-MAD vs PET-SOL ion-O RDF overlays (per ion + grid) for both reweighting
# schemes. Output dirs are separate so existing llpr-result/plots is untouched.
cd /home/fasching/PET-SOL/scan || exit 1

# Eq. 24 (linear / first-order cumulant)
python plot_rdf_compare.py \
  --dir-a llpr-result/PET-MAD-40nn --label-a PET-MAD-1.5 \
  --dir-b llpr-result/PET-SOL-S-nostress --label-b PET-SOL \
  --suffix=-reweight-rdf.npz \
  --outdir llpr-result/plots-rdf-compare/eq24

# Eq. 22 (exact importance sampling)
python plot_rdf_compare.py \
  --dir-a llpr-result/PET-MAD-40nn --label-a PET-MAD-1.5 \
  --dir-b llpr-result/PET-SOL-S-nostress --label-b PET-SOL \
  --suffix=-reweight-rdf-eq22.npz \
  --outdir llpr-result/plots-rdf-compare/eq22
