#!/bin/bash
# Parity plots from the simpleF files (rdf_cov_reweight_F.py): llpr-result/parity-simpleF/<source>/<method>/<observable>/
#   mad_uncertainty : sigma from the PET-MAD committee
#   sol_uncertainty : the same plots with sigma from the PET-SOL committee (--sigma-from sol);
#                     everything else is identical, including the normalisation by the PET-MAD value,
#                     and the axis limits are taken from the PET-MAD plot (--limits-from its csv)
# method: fixedbin (fixed bins; ratio: first-order propagation with covariance) / members (own detection).
cd /home/fasching/PET-SOL/scan || exit 1

MAD=llpr-result/simpleF/PET-MAD-40nn
SOL=llpr-result/simpleF/PET-SOL-S-nostress
OUT=llpr-result/parity-simpleF
SUFFIX=-reweight-rdf.npz

for src in mad sol; do
  for spec in "fixedbin:fixed:delta" "members:members:members"; do
    IFS=: read name gmethod rmethod <<< "$spec"
    base=$OUT/${src}_uncertainty/$name
    ref=$OUT/mad_uncertainty/$name

    for pair in "gmax:g_max" "gmin:g_min" "ginfl:g_infl"; do
      IFS=: read short key <<< "$pair"
      lim=(); [ $src = sol ] && lim=(--limits-from $ref/$key/llpr_parity_$key.csv)
      python plot-llpr-parity-$short.py \
        --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
        --suffix="$SUFFIX" --sigma-from $src --sigma-method $gmethod --label-points \
        --outdir $base/$key "${lim[@]}"
    done

    lim=(); [ $src = sol ] && lim=(--limits-from $ref/ratio_gmax_gmin/llpr_uncertainty_scatter.csv)
    python plot-llpr-uncertainty-parity.py \
      --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
      --suffix="$SUFFIX" --sigma-from $src --sigma-method $rmethod --label-points \
      --outdir $base/ratio_gmax_gmin "${lim[@]}"
  done

  # first-peak position (each member's own detection)
  lim=(); [ $src = sol ] && lim=(--limits-from $OUT/mad_uncertainty/r_max/llpr_parity_r_peak.csv)
  python plot-llpr-parity-rmax.py \
    --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
    --suffix="$SUFFIX" --sigma-from $src --sigma-method members --label-points \
    --outdir $OUT/${src}_uncertainty/r_max "${lim[@]}"
done
