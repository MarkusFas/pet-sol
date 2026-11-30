#!/bin/bash
# dF = ln(g_max/g_min) (k_B T) vs r(argmin F), PET-MAD-1.5 vs PET-SOL in one plot (marker shape = model), no error bars.
RATIO=gmin
model1="PET-MAD-40nn-nostress"
model2="PET-SOL-S-nostress"
python plot-dF-argminF-compare.py $model1 $model2 --label-points --outdir plots-dF --labels PET-MAD-1.5 PET-SOL --ratio-def $RATIO
