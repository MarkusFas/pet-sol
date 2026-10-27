#!/bin/bash
# Fe--X RDFs of the FeCl_n series, all PET-SOL-S (pet_sol-s-best_nostress):
#   n = 0, 2, 3, 4: Fe/prod-correct2 (~1.7 ns);
#   n = 1: FeCl1-backup/Fe/prod-correct (~0.32 ns, Cl- free in solution like n = 2-4).
#   FeCl1/Fe/prod-correct (~3 ns) holds Cl- in the Fe first shell for the whole run (inner-sphere
#   [FeCl(H2O)5]2+); its RDFs are kept in results/FeCl1-contactpair-3ns, not used in the figure.
# (Fe/prod-correct of n = 0, 2-4 is the PET-MAD-1.5-S run; the earlier mixed-model results are in
#  results-backup-mixedmodels/.)
python calc_rdf_parallel.py Fe --folders FeCl0 FeCl2 FeCl3 FeCl4 \
    --base . --traj-name Fe/prod-correct2/positions_nvt.lammpstrj \
    --outdir-root ./results
python calc_rdf_parallel.py Fe --folders FeCl1-backup \
    --base . --traj-name Fe/prod-correct/positions_nvt.lammpstrj \
    --outdir-root ./results
mv results/FeCl1-backup results/FeCl1
