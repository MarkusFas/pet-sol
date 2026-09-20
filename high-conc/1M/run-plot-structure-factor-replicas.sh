#!/bin/bash
# Per-replica structure factor S(Q)/I(Q) plots (replica-to-replica spread
# check) from structure_factor-simple.py's structure_factor_per_replica.csv,
# for every (salt, molarity, model) group found under 3M/runs. Requires
# structure_factor-simple.py to have been (re)run since per-replica output
# was added -- see run-structure-factor-simple.sh.
set -euo pipefail
cd "$(dirname "$0")"

python ../plot_structure_factor_replicas.py runs
