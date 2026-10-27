#!/bin/bash
# Reruns with the shell boundary at the FIRST RDF MINIMUM (whole first shell) instead of the first inflection
# (the MRT convention), on the v3 trajectories -> results-v3-shellmin/<model>/<salt>/{hbond,reorientation}/.
#   H-bond (intermittent): 0.1 ps stride (--step 2), 100 ps lags, no convergence diagnostic (pairs streamed
#   one at a time, ~1-4 GB per worker), one worker per system.
#   Reorientation: unchanged settings (0.1 ps stride, origin stride 10, 15 ps lags), one process per salt;
#   now also writes cation_shell / anion_shell next to shell (either ion) and bulk.
# results-v3 (RDFs for the cutoffs) is only read. Watchdog: kills the H-bond run if available memory < 8 GB
# (a first attempt with dense per-pair traces filled the 125 GB and the OOM killer took down tmux).
set -uo pipefail
cd "$(dirname "$0")"
OUT=results-v3-shellmin
LOG=logs-shellmin
mkdir -p $OUT $LOG
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
stamp() { echo "$(date '+%F %T') $*" | tee -a $LOG/driver.log; }

( while true; do
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "$(date '+%F %T') used $(free -g | awk '/Mem:/{print $3}') avail $avail" >> $LOG/mem.log
    if [ "$avail" -lt 8 ]; then stamp "WATCHDOG: avail ${avail} GB -> killing hbond-final"; pkill -f hbond-final.py; fi
    sleep 30
  done ) &
MEMPID=$!

stamp "START hbond"
( python ../hbond-final.py runs --results-dir $OUT --rdf-cutoff-dir results-v3 --file cleaned-trj.xyz \
    --acf-mode intermittent --shell-cutoff minimum --step 2 --max-lag 1000 --no-convergence --workers 9 \
    > $LOG/hbond.log 2>&1; stamp "END hbond exit $?" ) &
P1=$!
for s in NaCl1 CaCl2 CsCl1; do
  stamp "START reorientation $s"
  ( python water_reorientation.py runs --results-dir $OUT --rdf-cutoff-dir results-v3 --file cleaned-trj.xyz \
      --salts $s --molarities 1.0 --shell-cutoff minimum > $LOG/reorientation_$s.log 2>&1
    stamp "END reorientation $s exit $?" ) &
done
wait $P1
wait $(jobs -p | grep -v "^$MEMPID$") 2>/dev/null
kill $MEMPID
stamp "ALL DONE"
