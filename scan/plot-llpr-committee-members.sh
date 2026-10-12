#!/bin/bash
# Every committee member's g(r) (model uncertainty) in one plot per ion, together with the
# sampling uncertainty of the baseline g(r) from the 10 scan.py blocks (orange band), plus a
# third panel with both relative uncertainties vs r.
#   SCHEME=eq24  ->  <Ion>-reweight-rdf.npz        (Eq. 24, linear)
#   SCHEME=eq22  ->  <Ion>-reweight-rdf-eq22.npz   (Eq. 22, exact)
cd /home/fasching/PET-SOL/scan || exit 1

SCHEME=eq24
if [ "$SCHEME" = eq24 ]; then SUFFIX=-reweight-rdf-eq22.npz; else SUFFIX=-reweight-rdf.npz; fi

python plot_committee_members.py --dir llpr-result/simple/PET-MAD-40nn --label PET-MAD-1.5 \
  --blocks-dir result/PET-MAD-40nn-nostress \
  --suffix="$SUFFIX" --outdir llpr-result/plots-committee-members/$SCHEME/simple/PET-MAD-1.5
python plot_committee_members.py --dir llpr-result/simple/PET-SOL-S-nostress --label PET-SOL \
  --blocks-dir result/PET-SOL-S-nostress \
  --suffix="$SUFFIX" --outdir llpr-result/plots-committee-members/SCHEME/simple/PET-SOL
