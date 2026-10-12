#!/bin/bash
# Ion-O RDF per ion, both models overlaid: committee +-std band (model uncertainty), jackknife sampling
# band, and g_max / g_min / g(r_infl) marked with their committee error bars.
# Needs llpr-result/simple/observables_eq24.csv (run-simple-observables.sh).
cd /home/fasching/PET-SOL/scan || exit 1

python plot_rdf_observables.py \
  --model PET-MAD-1.5=llpr-result/simple/PET-MAD-40nn \
  --model PET-SOL=llpr-result/simple/PET-SOL-S-nostress \
  --observables llpr-result/simple/observables_eq24.csv \
  --suffix=-reweight-rdf.npz \
  --outdir llpr-result/plots-rdf-observables-simple/eq24
