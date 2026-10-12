#!/bin/bash
# O-O (water-water) RDF reweighted over the LLPR committee, Eq. 24 (linear) and Eq. 22 (exact),
# on the Na PET-SOL trajectory (256 waters + 1 Na). Self-RDF: the (1,1) exclusion block is applied
# automatically by reweight.py. Output: llpr-result/oo-test/Na-OO-reweight-rdf{,-eq22}.npz
cd /home/fasching/PET-SOL/scan || exit 1

ion=Na
traj=PET-SOL-S-nostress/$ion

for scheme in linear exact; do
  [ $scheme = exact ] && suffix=-eq22 || suffix=
  python -W ignore reweight.py \
    --temperature 330 --step 1 --nbins 200 --sel1 8 --sel2 8 \
    --reweighting $scheme \
    --dump $traj/cleaned-trj.xyz \
    --npz $traj/cleaned-trj_energies.npz \
    --output llpr-result/oo-test/$ion-OO-reweight-rdf$suffix.npz \
    > llpr-result/oo-test/run_$scheme.log 2>&1 &
done
# Eq. 24 again with per-block sums (10 contiguous blocks) for the half-split convergence test
python -W ignore reweight.py \
  --temperature 330 --step 1 --nbins 200 --sel1 8 --sel2 8 --reweighting linear --n-blocks 10 \
  --dump $traj/cleaned-trj.xyz --npz $traj/cleaned-trj_energies.npz \
  --output llpr-result/oo-test/$ion-OO-reweight-rdf-blocks.npz \
  > llpr-result/oo-test/run_linear_blocks.log 2>&1 &
wait
echo oo-test-done
