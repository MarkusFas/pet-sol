#!/bin/bash
# dF = ln(g_max/g_min) (k_B T) vs ln(MRT/ps), per model. Error bars: y = LLPR committee sigma(dF) from the
# simpleF files (--dF-err-source committee), x = MRT error propagated to ln MRT (result-mrt-2ps-BA).
# RATIO=gmin -> barrier top at the first minimum; RATIO=ginfl -> at the MRT-cutoff inflection point (use --dF-err-source sampling then)
# Models without an MRT folder in result-mrt-2ps-BA/ are skipped. Output: result/plots-mrt-dF/<model>/
RATIO=gmin

for spec in "PET-SOL-S-nostress PET-SOL-S-nostress" "PET-SOL-S-D3-nostress none" "PET-MAD-40nn-nostress PET-MAD-40nn"; do
  set -- $spec; model=$1; llpr=$2
  [ -d result-mrt-2ps-BA/$model ] || { echo "skip $model: no result-mrt-2ps-BA/$model"; continue; }
  [ -d llpr-result/simpleF/$llpr ] || { echo "skip $model: no llpr-result/simpleF/$llpr"; continue; }
  python plot-mrt-dF.py \
      --rdf-dir result/$model \
      --mrt-dir result-mrt-2ps-BA/$model \
      --llpr-dir llpr-result/simpleF/$llpr --llpr-suffix=-reweight-rdf.npz \
      --dF-err-source committee \
      --outdir result/plots-mrt-dF/$model \
      --rdf-n-blocks 10 \
      --ratio-def $RATIO
done
