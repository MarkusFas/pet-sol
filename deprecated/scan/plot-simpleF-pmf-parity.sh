#!/bin/bash
# PMF parity plots from the simpleF files: llpr-result/parity-simpleF-pmf/<source>/<observable>/
#   observables: w_max = W(r_max), w_min = W(r_min), dF = W(r_min) - W(r_max)   (k_B T, absolute axes)
#   mad_uncertainty : sigma from the PET-MAD committee
#   sol_uncertainty : sigma from the PET-SOL committee (--sigma-from sol), axis limits taken from the
#                     PET-MAD plot (--limits-from its csv)
# x = committee sigma at the fixed bins of the baseline, y = |W_SOL - W_MAD| of the baselines.
cd /home/fasching/PET-SOL/scan || exit 1

MAD=llpr-result/simpleF/PET-MAD-40nn
SOL=llpr-result/simpleF/PET-SOL-S-nostress
OUT=llpr-result/parity-simpleF-pmf
SUFFIX=-reweight-rdf.npz

for src in mad sol; do
  for pair in "wmax:w_max" "wmin:w_min" "df:dF"; do
    IFS=: read short key <<< "$pair"
    lim=(); [ $src = sol ] && lim=(--limits-from $OUT/mad_uncertainty/$key/llpr_parity_$key.csv)
    python plot-llpr-parity-$short.py \
      --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
      --suffix="$SUFFIX" --sigma-from $src --label-points \
      --outdir $OUT/${src}_uncertainty/$key "${lim[@]}"
  done
done
