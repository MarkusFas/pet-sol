#!/bin/bash
# O-O RDF reweighted over the committee: every member separately, Eq. 24 (top) and Eq. 22 (bottom),
# plus the Eq. 24 vs Eq. 22 member scatter and the half-split convergence numbers.
# Needs ./run-reweight-oo-test.sh to have finished (llpr-result/oo-test/*.npz).
cd /home/fasching/PET-SOL/scan || exit 1

python plot_oo_committee.py \
  --npz-eq24 llpr-result/oo-test/Na-OO-reweight-rdf.npz \
  --npz-eq22 llpr-result/oo-test/Na-OO-reweight-rdf-eq22.npz \
  --npz-blocks llpr-result/oo-test/Na-OO-reweight-rdf-blocks.npz \
  --compare-csv result/PET-SOL-S-nostress/Na/OO.csv \
  --name Na --label "PET-SOL, Na solution" \
  --outdir llpr-result/oo-test/plots
