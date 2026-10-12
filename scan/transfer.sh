#!/bin/bash

for d in PET-SOL-S-D3-nostress/*/; do     
  rsync -r lyra:/scratch/fasching/project-rosa/PET-SOL-S-D3-nostress/$d PET-SOL-S-D3-nostress &
  while [ "$(jobs -r | wc -l)" -ge 4 ]; do wait -n; done
done
