#!/bin/bash
# Single committee-member PMF plots (simpleF files), one folder per model
cd /home/fasching/PET-SOL/scan || exit 1

python plot_pmf_members.py --dir llpr-result/simpleF/PET-MAD-40nn --label PET-MAD-1.5 --blocks-dir result/PET-MAD-40nn-nostress \
  --suffix=-reweight-rdf.npz --r-lo 1.0 --r-max 6.0 --zoom-width 1.8 --y-span 14 --min-counts 1 \
  --outdir llpr-result/plots-pmf-members-simpleF/PET-MAD-1.5
python plot_pmf_members.py --dir llpr-result/simpleF/PET-SOL-S-nostress --label PET-SOL --blocks-dir result/PET-SOL-S-nostress \
  --suffix=-reweight-rdf.npz --r-lo 1.0 --r-max 6.0 --zoom-width 1.8 --y-span 14 --min-counts 1 \
  --outdir llpr-result/plots-pmf-members-simpleF/PET-SOL
