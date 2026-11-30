#!/bin/bash
# 1 M electrolyte analyses behind the paper's 1 M table, panel figure and SI H-bond table (same calls as the final
# pipeline ~/PET-SOL/high-conc/1M/rerun-MgCl2-2026-11-25/full7.sh, for all four salts). Run in highconc-env from this
# directory; results go to ./results-v3*, the paper generators (../make_high_conc_table.py, ../make_hbond_si_table.py,
# ../plot_electrolyte_1M_panels.py) read them from here.
#   RUNS: replica dirs <salt>_<model>_<rep>/ with cleaned-trj.xyz (../../scan/cleanup-trj.py of prod-correct/positions_nvt.lammpstrj),
#         outside the repo.
cd "$(dirname "$0")" || exit 1
RUNS=${PETSOL_HC_RUNS:-/home/fasching/PET-SOL/high-conc/1M/runs}
R=results-v3
S="--salts NaCl1 CaCl2 CsCl1 MgCl2 --molarities 1.0"
SM="NaCl1_1.0M CaCl2_1.0M CsCl1_1.0M MgCl2_1.0M"
set -e
python ../scan.py $RUNS $S --results-dir $R --file cleaned-trj.xyz                                   # RDFs, CN, r_max
python ../activity_coefficients.py $R --weight-type u0 u1 u2 geometric --outdir $R --no-normalize-tail  # KBI Gamma
python ../diffusivity.py $RUNS $S --results-dir $R --file cleaned-trj.xyz                             # D (MSD)
python ../hbond-final.py $RUNS $S --results-dir results-v3-shellmin-lc --rdf-cutoff-dir $R \
       --file cleaned-trj.xyz --acf-mode intermittent --hb-criterion luzar-chandler --shell-cutoff minimum \
       --step 2 --max-lag 1000 --no-convergence --workers 3                                          # tau_HB (SI table)
python water_reorientation.py $RUNS --results-dir results-v3-shellmin --rdf-cutoff-dir $R $S \
       --file cleaned-trj.xyz --shell-cutoff minimum                                                  # reorientation
python ../mrt_water_exchange.py $RUNS --results-root results-v3-mrt-cdf --rdf-cutoff-dir $R \
       --shell-cutoff cdf_inflection --rdf-cutoff-smooth-sigma 0 --salts $SM --species cation anion \
       --file cleaned-trj.xyz --workers 4                                                             # MRT (SI table)
python compile_comparison_1M.py --results $R                                                          # comparison_*.csv
