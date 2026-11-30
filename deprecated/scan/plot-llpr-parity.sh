#!/bin/bash
# Scatter: PET-MAD LLPR uncertainty (x) vs |PET-SOL - PET-MAD| (y), both relative to
# the PET-SOL value, for g_max/g_min.
# --suffix reweight-rdf.npz -> Eq. 24 (linear) files;
# --suffix reweight-rdf-eq22.npz -> exact (Eq. 22) files.
# --sigma-method delta   fixed-bin first-order propagation with the g_max-g_min covariance
#                        (members: std of each member's own ratio, drops members with g_min <= 0)
cd /home/fasching/PET-SOL/scan || exit 1

python plot-llpr-uncertainty-parity.py \
  --dir-mad llpr-result/PET-MAD-40nn \
  --dir-sol llpr-result/PET-SOL-S-nostress \
  --label-mad PET-MAD-1.5 --label-sol PET-SOL \
  --suffix reweight-rdf.npz \
  --sigma-method delta \
  --label-points --outdir llpr-result/plots
