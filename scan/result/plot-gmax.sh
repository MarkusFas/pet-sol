#!/bin/bash
# RATIO=gmin   -> y = g_max/g_min,          files gmax_gmin_scatter*
# RATIO=ginfl  -> y = g_max/g(r_infl)       files gmax_ginfl_scatter*
RATIO=ginfl
for model in PET-MAD-40nn-nostress PET-SOL-S-nostress PET-SOL-S-D3-nostress; do
  python plot-gmaxgmin-argmax.py $model --label-points --outdir plots/$model --ratio-def $RATIO
done
