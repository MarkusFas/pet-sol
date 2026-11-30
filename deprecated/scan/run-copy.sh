#!/bin/bash

for dir in */;do
  rsync -r daint:/scratch/fasching/project-rosa/PET-SOL-S-D3-nostress/$dir/prod-corr $dir
done


