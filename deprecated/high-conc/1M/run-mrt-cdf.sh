#!/bin/bash
# 1.0M water-exchange MRT (IMM) around cation and anion with the n(r)-inflection shell cutoff (first minimum of
# r^2 g(r) on the raw RDF, prominence 0.05), as the dilute scan (scan/run-mrt-5ns-cdf-raw.sh). Same settings as
# the v3 run otherwise (cleaned trajectories, 15 instances per species, skip 10, geometric lag grid, seed 42).
# RDFs read from results-v3; output -> results-v3-mrt-cdf/<model>/<salt>/mrt_*.
set -euo pipefail
cd /home/fasching/PET-SOL/high-conc/1M
mkdir -p logs-v3-mrt-cdf
/home/fasching/miniforge3/envs/highconc-env/bin/python /home/fasching/pet-sol/high-conc/mrt_water_exchange.py runs \
    --results-root results-v3-mrt-cdf --rdf-cutoff-dir results-v3 \
    --shell-cutoff cdf_inflection --rdf-cutoff-smooth-sigma 0 \
    --salts NaCl1_1.0M CaCl2_1.0M CsCl1_1.0M --species cation anion \
    --file cleaned-trj.xyz --workers 6 2>&1 | tee logs-v3-mrt-cdf/mrt.log
