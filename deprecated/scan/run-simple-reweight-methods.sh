#!/bin/bash
# Re-run the reweighting stage of the simple pipeline with two other estimators, all ions, both models.
# Reuses the cached per-frame histograms of run-simple-reweight-all.sh (--cache), so each job takes seconds.
#   exact     -> <Ion>-reweight-rdf-eq22.npz        Eq. 22, exponential importance weights
#   cumulant2 -> <Ion>-reweight-rdf-cumulant2.npz   second-order cumulant expansion (positive g)
cd /home/fasching/PET-SOL/scan || exit 1

IONS="Ba Be Br Ca Ce Cl Cs Dy Er Eu F Gd Ho I K La Li Lu Mg Na Nd Pm Pr Ra Rb Sm Sr Tb Tm Yb"

for ion in $IONS; do
  for spec in "PET-MAD-40nn PET-MAD-40nn/petmad" "PET-SOL-S-nostress PET-SOL-S-nostress"; do
    set -- $spec; model=$1; srcdir=$2
    for mm in "exact -eq22" "cumulant2 -cumulant2"; do
      set -- $mm; method=$1; tag=$2
      echo "python -W ignore rdf_cov_reweight.py --dump $srcdir/$ion/cleaned-trj.xyz --npz $srcdir/$ion/cleaned-trj_energies.npz --ion $ion --partner O --temperature 330 --n-blocks 10 --method $method --cache llpr-result/simple/$model/$ion-reweight-rdf_hist.npz --out llpr-result/simple/$model/$ion-reweight-rdf$tag.npz > llpr-result/simple/logs/$model-$ion$tag.log 2>&1"
    done
  done
done | xargs -P 16 -I{} bash -c "{}"

echo "done: $(ls llpr-result/simple/*/*-reweight-rdf-eq22.npz | wc -l) eq22 and $(ls llpr-result/simple/*/*-reweight-rdf-cumulant2.npz | wc -l) cumulant2 files"
