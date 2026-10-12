#!/bin/bash
# Parity plots (x = PET-MAD committee uncertainty / O_MAD, y = |PET-SOL - PET-MAD| / O_MAD, dashed y = x)
# from the simple-pipeline files (rdf_cov_reweight.py), Eq. 24, in a NEW folder:
#   llpr-result/parity-simple/eq24/<method>/<observable>/
# Two ways to get the committee uncertainty:
#   fixedbin : every member read at the baseline's FIXED bins (g_max: peak bin, g_min: minimum bin,
#              g_infl: smoothed g at r_infl); ratio g_max/g_min: first-order error propagation at the
#              fixed bins with the covariance of the two values over the members
#   members  : "per curve": every member runs its OWN peak / minimum / inflection detection, the
#              std (ddof=1) is taken over the members' values; ratio: std of the member ratios
#              (members with g_min <= 0 are dropped there)
# Observables: g_max, g_min, g_infl, and the ratio g_max/g_min.
cd /home/fasching/PET-SOL/scan || exit 1

MAD=llpr-result/simple/PET-MAD-40nn
SOL=llpr-result/simple/PET-SOL-S-nostress
OUT=llpr-result/parity-simple/eq24
SUFFIX=-reweight-rdf.npz

# method name (folder)  :  --sigma-method of the g_* scripts  :  --sigma-method of the ratio script
for spec in "fixedbin:fixed:delta" "members:members:members"; do
  IFS=: read name gmethod rmethod <<< "$spec"

  for pair in "gmax:g_max" "gmin:g_min" "ginfl:g_infl"; do
    IFS=: read short key <<< "$pair"
    python plot-llpr-parity-$short.py \
      --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
      --suffix="$SUFFIX" --sigma-from mad --sigma-method $gmethod --label-points \
      --outdir $OUT/$name/$key
  done

  python plot-llpr-uncertainty-parity.py \
    --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
    --suffix="$SUFFIX" --sigma-method $rmethod --label-points \
    --outdir $OUT/$name/ratio_gmax_gmin
done

# First-peak position r_max (sub-bin parabola vertex; absolute errors in Angstrom, each member's own detection)
python plot-llpr-parity-rmax.py \
  --dir-mad $MAD --dir-sol $SOL --label-mad PET-MAD-1.5 --label-sol PET-SOL \
  --suffix="$SUFFIX" --sigma-from mad --sigma-method members --label-points \
  --outdir $OUT/r_max
