#!/bin/bash
# As run-mrt-5ns-cdf.sh, but on the raw RDF (no smoothing, --rdf-cutoff-smooth-sigma 0; the r^2 g
# minimum must reach the prominence threshold instead). As run-mrt-5ns.sh, but with the shell cutoff at the inflection of the running coordination number n(r)
# (first minimum of r^2 g(r), Savoj et al. 2024 / Agnew et al. 2025: --rdf-cutoff-method cdf_inflection --rdf-cutoff-smooth-sigma 0).
# Results in result-mrt-5ns-cdf-raw/ (result-mrt-5ns/ with the g(r)-inflection cutoff is left untouched).
# The three models run in parallel (WORKERS jobs each); a watchdog kills the run if free memory drops below
# MEM_MIN_GB. Logs in logs-mrt-5ns-cdf-raw/.
#   ./run-mrt-5ns-cdf.sh                  WORKERS=4 MODELS="pet-sol" ./run-mrt-5ns-cdf.sh
cd "$(dirname "$0")" || exit 1
HC=/home/fasching/miniforge3/envs/highconc-env/bin/python
WORKERS=${WORKERS:-4}
MODELS=${MODELS:-"pet-mad pet-sol pet-sol-d3"}
MEM_MIN_GB=${MEM_MIN_GB:-12}
LOG=logs-mrt-5ns-cdf-raw
mkdir -p $LOG

RUNS=${PETSOL_SCAN_RUNS:-/home/fasching/PET-SOL/scan}   # run dirs with the trajectories (outside the repo since 2026-11-30)
declare -A SRC=([pet-mad]=$RUNS/PET-MAD-40nn/petmad [pet-sol]=$RUNS/PET-SOL-S-nostress
                [pet-sol-d3]=/scratch/fasching/PET-SOL-S-D3-nostress)
declare -A TAG=([pet-mad]=PET-MAD-40nn-nostress [pet-sol]=PET-SOL-S-nostress
                [pet-sol-d3]=PET-SOL-S-D3-nostress)

pids=()
for m in $MODELS; do
  echo "$(date) start $m"
  $HC mrt-scan-inflection.py "${SRC[$m]}" --traj-file cleaned-trj.xyz --results-dir result-mrt-5ns-cdf-raw/${TAG[$m]} \
    --tstar-raw-frames 40 --rdf-cutoff-dir result/${TAG[$m]} --rdf-cutoff-method cdf_inflection --rdf-cutoff-smooth-sigma 0 \
    --max-time-ps 5000 --blocks 5 --workers "$WORKERS" > $LOG/${TAG[$m]}.log 2>&1 &
  pids+=($!)
done

( while kill -0 "${pids[@]}" 2>/dev/null; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt "$MEM_MIN_GB" ]; then
      echo "$(date) WATCHDOG: MemAvailable ${avail} GB < ${MEM_MIN_GB} GB, killing MRT run"
      pkill -f "mrt-scan-inflection.py .*result-mrt-5ns-cdf-raw"; break
    fi
    sleep 10
  done ) &

for i in "${!pids[@]}"; do wait "${pids[$i]}"; echo "$(date) job $i exit $?"; done
echo "$(date) ALL DONE"
