#!/bin/bash
# Item 8: reweight the SRC model's trajectory to the TGT model's potential and compare the
# predicted RDF observables with the actual TGT RDF. Evaluates the TGT model on every
# STRIDE-th SRC frame on the CPU (~5 s/frame; the P2000 GPUs are not supported by this
# torch build). Resumable: re-running continues from the cached evaluations.
#
#   ./run-cross-model-reweight.sh                 # MAD traj -> SOL potential, Na Cl Li
#   ./run-cross-model-reweight.sh sol mad         # reverse direction
#   IONS="Na K" STRIDE=100 ./run-cross-model-reweight.sh
cd /home/fasching/PET-SOL/scan || exit 1

SRC=${1:-mad}
TGT=${2:-sol}
IONS=${IONS:-"Na Cl Li"}
STRIDE=${STRIDE:-200}
THREADS=${THREADS:-32}

for ion in $IONS; do
  echo "=== $ion: $SRC -> $TGT (stride $STRIDE) ==="
  python -W ignore cross_model_reweight.py --ion "$ion" --src "$SRC" --tgt "$TGT" \
    --stride "$STRIDE" --threads "$THREADS" 2>&1 | grep -v "Reader has no dt\|ts.data"
done
