#!/bin/bash
# sigma-parity plots of the PMF observables (simpleF files): x = PET-MAD committee sigma, y = PET-SOL
# committee sigma, dashed y = x.  Output: llpr-result/sigma-parity-simpleF-pmf/<observable>/
#   w_max = W(r_max), w_min = W(r_min), dF = W(r_min) - W(r_max)   (k_B T)
cd /home/fasching/PET-SOL/scan || exit 1

MAD=llpr-result/simpleF/PET-MAD-40nn
SOL=llpr-result/simpleF/PET-SOL-S-nostress
OUT=llpr-result/sigma-parity-simpleF-pmf
SUFFIX=-reweight-rdf.npz

for pair in "wmax:w_max" "wmin:w_min" "df:dF"; do
  IFS=: read short key <<< "$pair"
  python plot-llpr-sigma-parity-$short.py \
    --dir-mad $MAD --dir-sol $SOL --suffix="$SUFFIX" --label-points \
    --outdir $OUT/$key
done
