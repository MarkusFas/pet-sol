#!/bin/bash
# Reweight a trajectory to another model's potential. Edit the arguments below
# (all options: python reweight_to_model.py -h).
#   --model     target model (the potential to reweight TO)
#   --ref-npz   npz with the per-frame energy of the potential that generated the
#               trajectory (key `energy`; `frame_index` / `timestep` are used to
#               match and check the dump frames)
cd /home/fasching/PET-SOL/scan || exit 1

python reweight_to_model.py \
  --trajectory PET-MAD-40nn/petmad/Na/cleaned-trj.xyz \
  --model /home/fasching/PET-SOL/models/llpr/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt \
  --ref-npz PET-MAD-40nn/petmad/Na/cleaned-trj_energies.npz \
  --sel1 Na --sel2 O \
  --temperature 330 \
  --stride 200 \
  --device auto \
  --outdir reweight-out \
  --name Na_mad_to_sol
# --ref-model <model.pt>        instead of --ref-npz: evaluate the model that generated the trajectory (2x cost)
#                               (give both to cross-check the npz against the model on the first frame)
# --actual-trajectory <dump>    add the actual RDF of a run with the target model
