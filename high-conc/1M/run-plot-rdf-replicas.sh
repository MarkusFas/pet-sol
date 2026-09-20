#!/bin/bash
# Per-replica ion-O RDF plots (visual replica-agreement check) for every
# (salt, model, ion) group in the 1.0M results. Reads only scan.py's
# already-written per-block-per-replica CSVs -- no new RDF computation.
# Mirrors 3M/run-plot-rdf-replicas.sh, explicit --salts since 1.0M keys
# were added alongside the pre-existing 3.0M ones in the shared script.
set -euo pipefail
cd "$(dirname "$0")"

python ../plot_rdf_replicas.py resultsnew --salts NaCl1_1.0M CaCl2_1.0M CsCl1_1.0M --xlim 0 12.5
