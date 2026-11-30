#!/bin/bash
# dF = ln(g_max/g_min) (k_B T) vs r(argmin F), one plot per model, no error bars.
# RATIO=gmin  -> barrier top at the first minimum (default);  RATIO=ginfl -> at the first inflection point (MRT cutoff)
RATIO=gmin
for model in PET-MAD-40nn-nostress PET-SOL-S-nostress PET-SOL-S-D3-nostress; do
  python plot-dF-argminF.py $model --label-points --outdir plots-dF/$model --ratio-def $RATIO
done
