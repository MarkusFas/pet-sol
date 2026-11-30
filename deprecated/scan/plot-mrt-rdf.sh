#!/bin/bash
# MRT vs first-shell RDF sharpness.
#   RATIO=gmin    sharpness = g_max / g_min                (files mrt_vs_ratio*.png)
#   RATIO=ginfl   sharpness = g_max / g(r_infl), the MRT shell-cutoff inflection point
#                                                          (files mrt_vs_ratio_ginfl*.png)
# Models without an MRT folder in result-mrt-2ps-BA/ are skipped (currently only
# PET-SOL-S-nostress has one).
RATIO=ginfl

for model in PET-SOL-S-nostress PET-SOL-S-D3-nostress PET-MAD-40nn-nostress; do
  [ -d result-mrt-2ps-BA/$model ] || { echo "skip $model: no result-mrt-2ps-BA/$model"; continue; }
  python plot-mrt-rdf.py \
      --rdf-dir result/$model \
      --mrt-dir result-mrt-2ps-BA/$model \
      --outdir result/$model \
      --rdf-n-blocks 10 \
      --ratio-def $RATIO
done
