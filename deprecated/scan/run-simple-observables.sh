#!/bin/bash
# g_max, g_min, g(r_infl) of the ion-O RDF (simple pipeline files, Eq. 24) with the committee (model)
# uncertainty at fixed bins and the sampling uncertainty (leave-one-block-out jackknife).
# Needs the files from run-simple-reweight-all.sh (written with --n-blocks).
cd /home/fasching/PET-SOL/scan || exit 1

python simple_observables.py \
  --model PET-MAD-1.5=llpr-result/simple/PET-MAD-40nn \
  --model PET-SOL=llpr-result/simple/PET-SOL-S-nostress \
  --suffix=-reweight-rdf.npz \
  --out llpr-result/simple/observables_eq24.csv
