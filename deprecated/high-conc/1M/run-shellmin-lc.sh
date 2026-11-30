#!/bin/bash
# H-bond rerun with the Luzar-Chandler criterion (O...O <= 3.5 A, H-O_d...O_a <= 30 deg) on the v3
# trajectories, otherwise as run-shellmin.sh: first-minimum shell cutoffs, intermittent, 0.1 ps stride
# (--step 2), 100 ps lags, no convergence diagnostic, one worker per system.
# -> results-v3-shellmin-lc/<model>/<salt>/hbond/. Reorientation does not use an H-bond criterion (see
# results-v3-shellmin). Watchdog kills the run if available memory < 8 GB.
set -uo pipefail
cd "$(dirname "$0")"
OUT=results-v3-shellmin-lc
LOG=logs-shellmin-lc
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

stamp "START hbond (luzar-chandler)"
python ../hbond-final.py runs --results-dir $OUT --rdf-cutoff-dir results-v3 --file cleaned-trj.xyz \
    --acf-mode intermittent --hb-criterion luzar-chandler --shell-cutoff minimum --step 2 --max-lag 1000 \
    --no-convergence --workers 9 > $LOG/hbond.log 2>&1
stamp "END hbond exit $?"
kill $MEMPID
stamp "ALL DONE"
