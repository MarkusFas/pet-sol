#!/bin/bash
# PET-MAD vs PET-SOL ion-O PMF W(r) = -ln g(r) per ion (+ grid) from the simpleF files; light band =
# committee +- std of the member PMFs, dark band = sampling SE/g from the scan.py blocks.
# Output: llpr-result/plots-pmf-compare-simpleF/
cd /home/fasching/PET-SOL/scan || exit 1

python plot_pmf_compare.py \
  --dir-a llpr-result/simpleF/PET-MAD-40nn --label-a PET-MAD-1.5 --blocks-dir-a result/PET-MAD-40nn-nostress \
  --dir-b llpr-result/simpleF/PET-SOL-S-nostress --label-b PET-SOL --blocks-dir-b result/PET-SOL-S-nostress \
  --suffix=-reweight-rdf.npz --xlim 2 8 --y-span 14 --min-counts 1 \
  --outdir llpr-result/plots-pmf-compare-simpleF
