#!/bin/bash
# Fr + At for PET-SOL-S-nostress and PET-MAD-40nn, run in tmux. Two chains in parallel:
#   A (GPU): LLPR energies (uq-rdf.py) -> committee reweighting (rdf_cov_reweight_F.py, as run-simple-reweight-F.sh)
#   B (CPU): RDFs bin 200 (scan.py)    -> MRT 2 ps t*, inflection cutoff (mrt-scan-inflection.py, as run-mrt.sh)
# Logs: logs-FrAt/
cd /home/fasching/pet-sol/scan || exit 1
eval "$(mamba shell hook --shell bash)"

HC=/home/fasching/miniforge3/envs/highconc-env/bin/python   # MDAnalysis, vesin, pandas
BASE=/home/fasching/miniforge3/bin/python                   # numpy/scipy for the reweighting
LOG=logs-FrAt
IONS="Fr At"
mkdir -p $LOG llpr-result/simpleF/PET-SOL-S-nostress llpr-result/simpleF/PET-MAD-40nn llpr-result/simpleF/logs

# srcdir  rdf/mrt tag  llpr tag  llpr model
MODELS=(
  "PET-SOL-S-nostress PET-SOL-S-nostress PET-SOL-S-nostress /home/fasching/PET-SOL/llpr/pet-sol-s-best_nostress/pet_sol-s-best_nostress-llpr.pt"
  "PET-MAD-40nn/petmad PET-MAD-40nn-nostress PET-MAD-40nn /home/fasching/PET-SOL/llpr/pet-mad-1.5-s_40nn_nostress/pet-mad-1.5-s_40nn_nostress-llpr.pt"
)

chain_gpu() {
  mamba activate llpr-env
  local pids=()
  for spec in "${MODELS[@]}"; do
    set -- $spec; src=$1; llpr=$3; pt=$4
    for ion in $IONS; do
      SECONDS=0
      python /home/fasching/PET-SOL/uq-rdf.py $src/$ion/cleaned-trj.xyz $pt --ensemble --uncertainty --batch-size=20 \
        > $LOG/uq_${llpr}_$ion.log 2>&1
      echo "$(date) energies $src/$ion: exit $? after $((SECONDS/60)) min"
      # reweighting on the CPU while the GPU does the next trajectory
      $BASE -W ignore rdf_cov_reweight_F.py --dump $src/$ion/cleaned-trj.xyz --npz $src/$ion/cleaned-trj_energies.npz \
        --ion $ion --partner O --temperature 330 --nbins 200 --n-blocks 10 \
        --out llpr-result/simpleF/$llpr/$ion-reweight-rdf.npz > llpr-result/simpleF/logs/${llpr}_$ion.log 2>&1 &
      pids+=($!)
    done
  done
  wait "${pids[@]}"
  echo "$(date) chain A (energies + reweighting) finished"
}

chain_cpu() {
  for spec in "${MODELS[@]}"; do
    set -- $spec; src=$1; tag=$2
    (
      $HC scan.py $src --file cleaned-trj.xyz --results-dir result/$tag --nbins 200 --ions $IONS > $LOG/scan_$tag.log 2>&1
      echo "$(date) RDFs $tag: exit $?"
      $HC mrt-scan-inflection.py $src --traj-file cleaned-trj.xyz --results-dir result-mrt-2ps/$tag \
        --tstar-raw-frames 40 --rdf-cutoff-dir result/$tag --ions $IONS --workers 2 > $LOG/mrt_$tag.log 2>&1
      echo "$(date) MRT $tag: exit $?"
    ) &
  done
  wait
  echo "$(date) chain B (RDFs + MRT) finished"
}

echo "$(date) start"
chain_gpu > $LOG/chainA.log 2>&1 &
chain_cpu > $LOG/chainB.log 2>&1 &
wait
echo "$(date) ALL DONE"
