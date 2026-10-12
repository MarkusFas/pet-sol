#!/bin/bash
# O-O RDF reweighted over the PET-MAD committee (Na trajectory): every member, Eq. 24 and Eq. 22,
# Eq. 24 vs Eq. 22 scatter and the half-split convergence numbers.
# Needs ./run-reweight-oo-test-petmad.sh to have finished.
cd /home/fasching/PET-SOL/scan || exit 1

python plot_oo_committee.py \
  --npz-eq24 llpr-result/oo-test/PET-MAD/Na-OO-reweight-rdf.npz \
  --npz-eq22 llpr-result/oo-test/PET-MAD/Na-OO-reweight-rdf-eq22.npz \
  --npz-blocks llpr-result/oo-test/PET-MAD/Na-OO-reweight-rdf-blocks.npz \
  --compare-csv result/PET-MAD-40nn-nostress/Na/OO.csv \
  --name Na --label "PET-MAD-1.5, Na solution" \
  --outdir llpr-result/oo-test/PET-MAD/plots
