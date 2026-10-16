#!/bin/bash
# Bin-width / smoothing sensitivity (plan: bins 150/200/400 x Gaussian smoothing 0/0.05/0.08 A), NEW folders only:
#   llpr-result/sens/n<nbins>_s<smooth>/<model>/<Ion>-reweight-rdf.npz   (same keys as simpleF; g0 = raw full-trajectory RDF)
# One job per (ion, model, nbins): the per-frame histogram is made once (cached in llpr-result/sens/hist/) and the three
# smoothing values reuse it. nbins=200 reuses the existing simpleF cache (identical dump/binning key).
cd /home/fasching/PET-SOL/scan || exit 1

IONS=${IONS:-"Na Cl I Ca Dy Mg"}
NBINS=${NBINS:-"150 200 400"}
SMOOTHS=${SMOOTHS:-"0 0.05 0.08"}
NPAR=${NPAR:-30}
TEMP=330
OUT=llpr-result/sens

mkdir -p $OUT/logs $OUT/hist
for ion in $IONS; do
  for spec in "mad PET-MAD-40nn PET-MAD-40nn/petmad" "sol PET-SOL-S-nostress PET-SOL-S-nostress"; do
    set -- $spec; tag=$1; model=$2; srcdir=$3
    for nb in $NBINS; do
      cache=$OUT/hist/${model}_${ion}_n$nb.npz
      [ $nb = 200 ] && cache=llpr-result/simpleF/$model/$ion-reweight-rdf_hist.npz
      cmd=""
      for sm in $SMOOTHS; do
        o=$OUT/n${nb}_s$sm/$model; mkdir -p $o
        cmd+="python -W ignore rdf_cov_reweight_F.py --dump $srcdir/$ion/cleaned-trj.xyz --npz $srcdir/$ion/cleaned-trj_energies.npz --ion $ion --partner O --temperature $TEMP --nbins $nb --smooth $sm --n-blocks 10 --cache $cache --out $o/$ion-reweight-rdf.npz; "
      done
      echo "{ $cmd} > $OUT/logs/${tag}_${ion}_n$nb.log 2>&1"
    done
  done
done | xargs -P "$NPAR" -I{} bash -c "{}"
echo "done: $(ls $OUT/n*/*/*-reweight-rdf.npz | wc -l) files"
