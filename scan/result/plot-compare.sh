#!/bin/bash
# RATIO=gmin   -> y = g_max/g_min,          files gmax_gmin_scatter_compare*
# RATIO=ginfl  -> y = g_max/g(r_infl)       files gmax_ginfl_scatter_compare*
RATIO=ginfl
model1="PET-MAD-40nn-nostress"
model2="PET-SOL-S-nostress"
python plot-gmaxgmin-argmax-compare.py $model1 $model2 --label-points --outdir plots --labels PET-MAD-1.5 PET-SOL --ratio-def $RATIO
