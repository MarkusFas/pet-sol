#!/bin/bash
# Water-water H-bond correlation function (ion-shell vs. bulk) for all
# (salt, molarity, model) groups found under 1M/runs. Shell cutoffs are
# derived from the RDFs under 1M/results (not results-hbond, which only
# holds this script's own output), via --rdf-cutoff-dir.
set -euo pipefail
cd "$(dirname "$0")"

python ../hbond-final.py runs --results-dir results-hbond --rdf-cutoff-dir results
