#!/bin/bash
# Simple numpy pipeline (rdf_cov_reweight.py): per-frame ion-O histograms (cached in <out>_hist.npz)
# + committee covariance (Eq. 24), for all ions and both models, NPAR jobs in parallel.
# Output: llpr-result/simpleF/<model>/<Ion>-reweight-rdf.npz  (logs: llpr-result/simpleF/logs/)
# Add --method exact / --smooth 0.08 / --ref mean ... to the command below (python rdf_cov_reweight.py -h).
cd /home/fasching/PET-SOL/scan || exit 1

IONS="Ba Be Br Ca Ce Cl Cs Dy Er Eu F Gd Ho I K La Li Lu Mg Na Nd Pm Pr Ra Rb Sm Sr Tb Tm Yb"
NPAR=${NPAR:-30}
TEMP=330

mkdir -p llpr-result/simpleF/PET-MAD-40nn llpr-result/simpleF/PET-SOL-S-nostress llpr-result/simpleF/logs

for ion in $IONS; do
  for spec in "mad PET-MAD-40nn PET-MAD-40nn/petmad" "sol PET-SOL-S-nostress PET-SOL-S-nostress"; do
    set -- $spec
    tag=$1; outmodel=$2; srcdir=$3
    echo "python -W ignore rdf_cov_reweight_F.py --dump $srcdir/$ion/cleaned-trj.xyz --npz $srcdir/$ion/cleaned-trj_energies.npz --ion $ion --partner O --temperature $TEMP --nbins 200 --n-blocks 10 --out llpr-result/simpleF/$outmodel/$ion-reweight-rdf.npz > llpr-result/simpleF/logs/${tag}_$ion.log 2>&1"
  done
done | xargs -P "$NPAR" -I{} bash -c "{}"

echo "done: $(ls llpr-result/simpleF/PET-MAD-40nn/*-reweight-rdf.npz | wc -l) PET-MAD and $(ls llpr-result/simpleF/PET-SOL-S-nostress/*-reweight-rdf.npz | wc -l) PET-SOL files"
