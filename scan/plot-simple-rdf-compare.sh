#!/bin/bash
# PET-MAD vs PET-SOL ion-O RDF per ion (+ grid) from the simple pipeline files; shaded band =
# committee mean +- std (fill_between).  Output: llpr-result/plots-rdf-compare-simple/eq24/
cd /home/fasching/PET-SOL/scan || exit 1

python plot_rdf_compare.py \
  --dir-a llpr-result/simple/PET-MAD-40nn --label-a PET-MAD-1.5 \
  --dir-b llpr-result/simple/PET-SOL-S-nostress --label-b PET-SOL \
  --suffix=-reweight-rdf.npz \
  --outdir llpr-result/plots-rdf-compare-simple/eq24
