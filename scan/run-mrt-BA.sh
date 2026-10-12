#!/bin/bash
# Block-averaging (BA) MRT uncertainty run. Mirrors run-mrt.sh, but only the
# PET-SOL-S-nostress line is active for now, restricted to the non-lanthanide
# ions needed for mrt_vs_ratio_no_lanthanide_BA. Uncomment the other two
# models (and drop --ions for the full 30-ion set) for a full sweep later.

NON_LANTHANIDE="Li Na K Rb Cs Be Mg Ca Sr Ba Ra F Cl Br I"

model=PET-SOL-S-nostress
python mrt-scan-inflection-BA.py $model --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps-BA/$model --tstar-raw-frames 40 --rdf-cutoff-dir result/$model --blocks 5 --ions $NON_LANTHANIDE

# model=PET-MAD-40nn-nostress
# python mrt-scan-inflection-BA.py PET-MAD-40nn/petmad --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps-BA/$model --tstar-raw-frames 40 --rdf-cutoff-dir result/$model --blocks 5 --ions $NON_LANTHANIDE
# model=PET-SOL-S-D3-nostress
# python mrt-scan-inflection-BA.py $model --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps-BA/$model --tstar-raw-frames 40 --rdf-cutoff-dir result/$model --blocks 5 --ions $NON_LANTHANIDE
