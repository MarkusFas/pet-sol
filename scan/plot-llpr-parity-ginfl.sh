#!/bin/bash
# Relative-error LLPR scatter for g_infl. Default: Eq. 24 ->
# llpr-result/plots-eq24/g_infl. For Eq. 22 / sigma from PET-SOL committee: ./plot-llpr-parity-ginfl.sh -reweight-rdf-eq22.npz [mad|sol]
cd /home/fasching/PET-SOL/scan || exit 1

SUFFIX=${1:--reweight-rdf.npz}
# 2nd arg: whose committee gives sigma, "mad" (default) or "sol" -> plots-eq24-petsol
SIGMA_FROM=${2:-mad}
# 3rd arg: how sigma is obtained: "fixed" (std over members at the baseline's fixed bin, default)
# or "members" (each member's own detection, old method) -> plots-eq24-fixedbin vs plots-eq24
SIGMA_METHOD=${3:-fixed}

python plot-llpr-parity-ginfl.py \
  --dir-mad llpr-result/PET-MAD-40nn \
  --dir-sol llpr-result/PET-SOL-S-nostress \
  --label-mad PET-MAD-1.5 --label-sol PET-SOL \
  --suffix="$SUFFIX" --sigma-from "$SIGMA_FROM" --sigma-method "$SIGMA_METHOD" --label-points
