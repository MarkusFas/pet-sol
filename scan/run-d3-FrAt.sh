#!/bin/bash
# PET-SOL-S + D3: Fr and At added. Two chains, run in tmux:
#   CPU: clean the dumps (cleanup-trj.py) -> RDFs (scan.py, 200 bins) -> MRT (mrt-scan-inflection.py, first 5 ns)
#   GPU: LLPR energies + committee reweighting for all D3 ions (run-llpr-sol-d3.sh; Fr/At wait for their
#        cleaned trajectory). BATCH=10 by default: the GPU is shared with another user's job.
# Logs: logs-d3-FrAt/ ; done markers: logs-d3-FrAt/{cpu,gpu}.done
cd "$(dirname "$0")" || exit 1
HC=/home/fasching/miniforge3/envs/highconc-env/bin/python
D=/scratch/fasching/PET-SOL-S-D3-nostress
TAG=PET-SOL-S-D3-nostress
LOG=logs-d3-FrAt
mkdir -p $LOG
rm -f $LOG/cpu.done $LOG/gpu.done

chain_cpu() {
  for ion in Fr At; do
    $HC cleanup-trj.py $D/$ion/prod-correct/positions_nvt.lammpstrj $D/$ion/cleaned-trj.xyz --skip-existing \
      > $LOG/cleanup_$ion.log 2>&1 &
  done
  wait
  echo "$(date) cleanup done"
  touch $LOG/cleaned.ok
  $HC scan.py $D --file cleaned-trj.xyz --results-dir result/$TAG --nbins 200 --ions Fr At > $LOG/scan.log 2>&1
  echo "$(date) RDFs exit $?"
  $HC mrt-scan-inflection.py $D --traj-file cleaned-trj.xyz --results-dir result-mrt-5ns/$TAG --tstar-raw-frames 40 \
    --rdf-cutoff-dir result/$TAG --max-time-ps 5000 --blocks 5 --ions Fr At --workers 2 > $LOG/mrt.log 2>&1
  echo "$(date) MRT exit $?"
  touch $LOG/cpu.done
}

chain_gpu() {
  # all other D3 ions first (their trajectories are already clean), then Fr/At once cleaned
  IONS="Ba Be Br Ca Ce Cl Cs Dy Er Eu F Gd Ho I K La Li Lu Mg Na Nd Pm Pr Ra Rb Sm Sr Tb Tm Yb" \
    BATCH=${BATCH:-10} ./run-llpr-sol-d3.sh > $LOG/llpr_main.log 2>&1
  echo "$(date) LLPR (30 ions) exit $?"
  until [ -f $LOG/cleaned.ok ]; do sleep 60; done
  IONS="Fr At" BATCH=${BATCH:-10} ./run-llpr-sol-d3.sh > $LOG/llpr_FrAt.log 2>&1
  echo "$(date) LLPR (Fr, At) exit $?"
  touch $LOG/gpu.done
}

echo "$(date) start"
chain_cpu > $LOG/chain_cpu.log 2>&1 &
chain_gpu > $LOG/chain_gpu.log 2>&1 &
wait
echo "$(date) ALL DONE"
