#!/bin/bash
model=PET-MAD-40nn-nostress
python mrt-scan-inflection.py PET-MAD-40nn/petmad --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps/$model --tstar-raw-frames 40 --rdf-cutoff-dir result/$model
model=PET-SOL-S-nostress
python mrt-scan-inflection.py $model --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps/$model --tstar-raw-frames 40 --rdf-cutoff-dir result/$model
model=PET-SOL-S-D3-nostress
python mrt-scan-inflection.py $model --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps/$model --tstar-raw-frames 40 --rdf-cutoff-dir result/$model
