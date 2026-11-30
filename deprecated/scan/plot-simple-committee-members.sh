#!/bin/bash
# Committee-member g(r) plots (+ sampling band from the scan.py blocks) for the files written by the
# simple numpy script rdf_cov_reweight.py (llpr-result/simple/<model>/<Ion>-reweight-rdf*.npz).
# One run per scheme:  eq24 -> -reweight-rdf.npz   eq22 -> -reweight-rdf-eq22.npz
#                      cumulant2 -> -reweight-rdf-cumulant2.npz
cd /home/fasching/PET-SOL/scan || exit 1

SCHEMES=${SCHEMES:-"eq24 eq22 cumulant2"}

for SCHEME in $SCHEMES; do
  case $SCHEME in
    eq24)      SUFFIX=-reweight-rdf.npz ;;
    eq22)      SUFFIX=-reweight-rdf-eq22.npz ;;
    cumulant2) SUFFIX=-reweight-rdf-cumulant2.npz ;;
  esac

  python plot_committee_members.py --dir llpr-result/simpleF/PET-MAD-40nn --label PET-MAD-1.5 \
    --blocks-dir result/PET-MAD-40nn-nostress \
    --suffix="$SUFFIX" --outdir llpr-result/plots-committee-members-simpleF/$SCHEME/PET-MAD-1.5
  python plot_committee_members.py --dir llpr-result/simpleF/PET-SOL-S-nostress --label PET-SOL \
    --blocks-dir result/PET-SOL-S-nostress \
    --suffix="$SUFFIX" --outdir llpr-result/plots-committee-members-simpleF/$SCHEME/PET-SOL
done
