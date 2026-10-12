#!/bin/bash
# Same O-O test as run-reweight-oo-test.sh, for the Na PET-MAD trajectory:
# Eq. 24 (linear), Eq. 22 (exact), and Eq. 24 with 10 contiguous blocks (half-split test).
# Output: llpr-result/oo-test/PET-MAD/Na-OO-reweight-rdf{,-eq22,-blocks}.npz
cd /home/fasching/PET-SOL/scan || exit 1

ion=Na
traj=PET-MAD-40nn/petmad/$ion
out=llpr-result/oo-test/PET-MAD

python -W ignore reweight.py --temperature 330 --step 1 --nbins 200 --sel1 8 --sel2 8 --reweighting linear \
  --dump $traj/cleaned-trj.xyz --npz $traj/cleaned-trj_energies.npz \
  --output $out/$ion-OO-reweight-rdf.npz > $out/run_linear.log 2>&1 &
python -W ignore reweight.py --temperature 330 --step 1 --nbins 200 --sel1 8 --sel2 8 --reweighting exact \
  --dump $traj/cleaned-trj.xyz --npz $traj/cleaned-trj_energies.npz \
  --output $out/$ion-OO-reweight-rdf-eq22.npz > $out/run_exact.log 2>&1 &
python -W ignore reweight.py --temperature 330 --step 1 --nbins 200 --sel1 8 --sel2 8 --reweighting linear --n-blocks 10 \
  --dump $traj/cleaned-trj.xyz --npz $traj/cleaned-trj_energies.npz \
  --output $out/$ion-OO-reweight-rdf-blocks.npz > $out/run_linear_blocks.log 2>&1 &
wait
echo oo-test-petmad-done
