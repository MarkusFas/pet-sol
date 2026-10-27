#!/bin/bash
# MRT rerun for all ions x 3 models on exactly the first 5 ns of every trajectory, with the log-spaced
# lag grid, tau at C(t)=1/e (Agnew et al. JPCB 2025) + integral, 5-block SEMs, raw occupancy saved as <Ion>_imm.npz.
# (the old result-mrt-2ps/ is left untouched). Run in tmux; logs in logs-mrt-5ns/.
#   ./run-mrt-5ns.sh                  all three models, one after the other, WORKERS jobs in parallel each
#   WORKERS=4 MODELS="pet-sol" ./run-mrt-5ns.sh
cd "$(dirname "$0")" || exit 1
HC=/home/fasching/miniforge3/envs/highconc-env/bin/python
WORKERS=${WORKERS:-6}
MODELS=${MODELS:-"pet-mad pet-sol pet-sol-d3"}
LOG=logs-mrt-5ns
mkdir -p $LOG

declare -A SRC=([pet-mad]=PET-MAD-40nn/petmad [pet-sol]=PET-SOL-S-nostress
                [pet-sol-d3]=/scratch/fasching/PET-SOL-S-D3-nostress)
declare -A TAG=([pet-mad]=PET-MAD-40nn-nostress [pet-sol]=PET-SOL-S-nostress
                [pet-sol-d3]=PET-SOL-S-D3-nostress)

for m in $MODELS; do
  echo "$(date) start $m"
  $HC mrt-scan-inflection.py "${SRC[$m]}" --traj-file cleaned-trj.xyz --results-dir result-mrt-5ns/${TAG[$m]} \
    --tstar-raw-frames 40 --rdf-cutoff-dir result/${TAG[$m]} --max-time-ps 5000 --blocks 5 \
    --workers "$WORKERS" > $LOG/${TAG[$m]}.log 2>&1
  echo "$(date) $m exit $?"
done
echo "$(date) ALL DONE"
