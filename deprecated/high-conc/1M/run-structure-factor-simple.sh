#!/bin/bash
# Total structure factor S(Q) (neutron + X-ray weighted) from scan.py's
# partial RDFs, for every (salt, molarity, model) group found under
# 3M/results. Requires scan.py to have been (re)run with the HH/OH/OO
# water-water pairs included -- see scan.py's module docstring.
set -euo pipefail
cd "$(dirname "$0")"

python ../structure_factor-simple.py runs --step 100
