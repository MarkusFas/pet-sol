#!/bin/bash

model=PET-SOL-S-nostress

for dir in $model/*/;do
  python ./cleanup-trj.py $dir/prod-correct/positions_nvt.lammpstrj $dir/cleaned-trj.xyz --skip-existing &
  #python ./cleanup-trj.py $dir/prod-correct/positions_nvt.lammpstrj $dir/cleaned-trj.xyz &
done
wait
